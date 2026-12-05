import asyncio
from contextlib import asynccontextmanager
from dataclasses import FrozenInstanceError
from io import BytesIO
from itertools import product
import json
import logging
import os
from pathlib import Path
import stat
from tempfile import TemporaryDirectory
import traceback
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, call, patch
import zlib

import aiohttp
from miservice import MiAccount, MiIOService, MiNAService

from xiaoai_lan_bridge.errors import ConfigurationError, LoginRequired, XiaomiError
from xiaoai_lan_bridge.models import Speaker, VoiceEvent
from xiaoai_lan_bridge.xiaomi import XiaomiClient, _MAX_RECORDS, _MAX_REQUEST_ID, _MAX_RESPONSE_BYTES, _TokenStore, _events


# All identities, transcripts and tokens in this module are local test fixtures.
FIRST = Speaker('测试音箱甲', 'L05B', 'mina-fixture-a', '501')
SECOND = Speaker('测试音箱乙', 'LX04', 'mina-fixture-b', '502')
URL = 'https://userprofile.mina.mi.com/device_profile/v2/conversation'
TOKEN = {'userId': 'account-fixture', 'deviceId': 'PASSPORT-FIXTURE',
         'micoapi': ['AQID', 'mina-token-fixture'], 'xiaomiio': ['BAUG', 'miot-token-fixture']}
LEGACY = dict(TOKEN, passToken='pass-fixture', extra='unused-fixture')


@asynccontextmanager
async def reply(body=None, status=200, *, encoding='identity', chunk_size=64):
    await asyncio.sleep(0)  # Allow concurrent requests to overlap.
    if not isinstance(body, bytes):
        body = json.dumps(body).encode()
    stream = BytesIO(body)

    async def chunks(size):
        while chunk := stream.read(min(size, chunk_size)):
            yield chunk

    headers = {'Content-Encoding': encoding, 'Content-Length': str(len(body))}
    yield SimpleNamespace(status=status, headers=headers, content=SimpleNamespace(iter_chunked=chunks))


class ConversationProperties(unittest.TestCase):
    def test_identity_fields_must_agree_at_every_scope(self):
        fields = [
            ('hardware', FIRST.hardware.lower(), SECOND.hardware),
            ('deviceID', FIRST.mina_id, SECOND.mina_id),
            ('device_id', FIRST.mina_id, SECOND.mina_id),
            ('minaId', FIRST.mina_id, FIRST.miot_did),
            ('minaDID', FIRST.mina_id, FIRST.miot_did),
            ('minaDeviceId', FIRST.mina_id, SECOND.mina_id),
            ('speakerId', FIRST.mina_id, SECOND.mina_id),
            ('did', 501, 502),
            ('miotId', FIRST.miot_did, FIRST.mina_id),
            ('miot_DID', 501, SECOND.miot_did),
            ('miotDeviceID', FIRST.miot_did, FIRST.mina_id),
            ('ID', FIRST.mina_id, SECOND.mina_id),
            ('id', 501, 502),
        ]
        paths = [(), ('device',), ('deviceInfo',), ('device_info', 'Device')]
        for layer, path, (field, valid, foreign), encoded in product(range(3), paths, fields, (False, True)):
            for value in (valid, foreign, None, '', True, [], {}):
                with self.subTest(layer=layer, path=path, field=field, encoded=encoded, value=value):
                    record = {'deviceId': FIRST.mina_id, 'query': 'local-fixture', 'time': 123}
                    data = {'deviceId': FIRST.mina_id, 'records': [record]}
                    body = {'deviceId': FIRST.mina_id, 'data': data}
                    hint = {field: value}
                    for descriptor in reversed(path):
                        hint = {descriptor: hint}
                    (body, data, record)[layer].update(hint)
                    if encoded:
                        body['data'] = json.dumps(data)
                    if value in (valid, None, '') or (not path and field.lower() == 'id'):
                        self.assertEqual(_events(body, FIRST), [VoiceEvent(FIRST.mina_id, 'local-fixture', 123)])
                    else:
                        with self.assertRaises(XiaomiError):
                            _events(body, FIRST)

    def test_mixed_pages_only_emit_rows_with_their_own_matching_id(self):
        identities = {
            'mine': {'deviceInfo': {'id': 501}},
            'other': {'device': {'hardware': FIRST.hardware, 'id': 502}},
            'hardware-only': {'hardware': FIRST.hardware},
            'legacy': {'device': {'hardware': None, 'deviceId': ''}},
        }
        for size in range(4):
            for states in product(identities, repeat=size):
                with self.subTest(states=states):
                    records = [dict(identities[state], query=f'record-{i}', time=100 + i, requestId=f'id-{i}')
                               for i, state in enumerate(states)]
                    body = {'deviceId': FIRST.mina_id, 'data': {'records': records}}
                    mixed = 'other' in states
                    expected = [VoiceEvent(FIRST.mina_id, row['query'], row['time'], row['requestId'])
                                for state, row in zip(states, records, strict=True) if not mixed or state == 'mine']
                    if mixed and not expected:
                        with self.assertRaises(XiaomiError):
                            _events(body, FIRST)
                    else:
                        self.assertEqual(_events(body, FIRST), expected)

    def test_unavailable_miot_did_cannot_match_a_populated_did(self):
        speaker = Speaker('旧设备', FIRST.hardware, FIRST.mina_id, '')
        for value in (False, 0, [], {}, ' ', SECOND.miot_did):
            with self.subTest(value=value), self.assertRaises(XiaomiError):
                _events({'data': {'records': [], 'miotDID': value}}, speaker)


class XiaomiTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / 'token.json'
        # Any unmocked HTTP attempt fails locally, including native SDK logins.
        blocker = patch.object(aiohttp.ClientSession, '_request', new_callable=AsyncMock)
        network = blocker.start()
        network.side_effect = AssertionError('unexpected network request')
        self.addCleanup(blocker.stop)
        self.addCleanup(network.assert_not_awaited)

    def cache(self, token):
        self.path.write_text(json.dumps(token), encoding='utf-8')

    async def cached_client(self, *args, **kwargs):
        self.cache(LEGACY)
        client = XiaomiClient(self.path, *args, **kwargs)
        self.addAsyncCleanup(client.close)
        return await client.open()

    def test_models_are_frozen_and_repr_omits_private_values(self):
        event = VoiceEvent(FIRST.mina_id, 'private transcript', 1)
        self.assertEqual(event.request_id, '')
        with self.assertRaises(FrozenInstanceError):
            event.text = 'changed'
        with self.assertRaises(FrozenInstanceError):
            FIRST.name = 'changed'
        self.assertNotIn(FIRST.mina_id, repr(FIRST))
        self.assertNotIn(FIRST.miot_did, repr(FIRST))
        self.assertNotIn(event.text, repr(event))
        self.assertNotIn(FIRST.mina_id, repr(event))

    async def test_discovery_validates_ids_and_preserves_their_namespaces(self):
        client = await self.cached_client()
        valid = {'name': FIRST.name, 'hardware': 'L05B', 'deviceID': FIRST.mina_id, 'miotDID': FIRST.miot_did}
        devices = [None, valid, dict(valid, hardware='  '), dict(valid, deviceID=None),
                   dict(valid, deviceID=True), dict(valid, miotDID=[]), dict(valid, miotDID=False),
                   {'deviceID': 'unroutable', 'hardware': 'LX04'},
                   {'deviceID': SECOND.mina_id, 'hardware': 'LX04', 'miotDID': 502}]
        with patch.object(MiNAService, 'device_list', new_callable=AsyncMock, return_value=devices) as discover:
            self.assertEqual(await client.list_speakers(), [
                FIRST, Speaker('LX04', 'LX04', 'unroutable', ''),
                Speaker('LX04', 'LX04', SECOND.mina_id, '502'),
            ])
        discover.assert_awaited_once_with()

    async def test_legacy_conversation_uses_per_request_cookies_and_parses_json_records(self):
        client = await self.cached_client()

        def history(session, method, url, **kwargs):
            device = kwargs['cookies']['deviceId']
            self.assertIsInstance(session.cookie_jar, aiohttp.DummyCookieJar)
            session.cookie_jar.update_cookies({'deviceId': 'foreign-response-cookie'})
            self.assertEqual(len(session.cookie_jar), 0)
            records = [{'query': f'询问 {device}', 'time': '1700000000001', 'requestId': 'r1'},
                       {'query': '第二条', 'time': 1700000000000}, None,
                       {'query': 'invalid', 'time': True}, {'query': ' ', 'time': 10},
                       {'query': [], 'time': 20}, {'query': 'invalid', 'time': 'unknown'}]
            return reply({'code': 0, 'data': json.dumps({'records': records})})

        with (patch.object(aiohttp.ClientSession, 'request', autospec=True, side_effect=history) as http,
              patch('xiaoai_lan_bridge.xiaomi.time.time_ns', return_value=1700000000999123456)):
            result = await asyncio.gather(client.conversation(FIRST), client.conversation(SECOND))
        self.assertEqual(http.call_count, 2)
        actual_cookies = []
        for device, events, request in zip((FIRST, SECOND), result, http.call_args_list, strict=True):
            self.assertEqual(events, [VoiceEvent(device.mina_id, f'询问 {device.mina_id}', 1700000000001, 'r1'),
                                      VoiceEvent(device.mina_id, '第二条', 1700000000000)])
            self.assertEqual(request.args[1:], ('GET', URL))
            self.assertIs(request.kwargs['allow_redirects'], False)
            self.assertEqual(request.kwargs['params'], {'source': 'dialogu', 'hardware': device.hardware,
                                                       'timestamp': 1700000000999, 'limit': 2})
            cookies = request.kwargs['cookies']
            self.assertEqual(cookies, {'deviceId': device.mina_id, 'userId': TOKEN['userId'],
                                       'serviceToken': TOKEN['micoapi'][1]})
            actual_cookies.append(cookies)
        self.assertIsNot(actual_cookies[0], actual_cookies[1])

    async def test_stream_limits_bytes_after_decompression_and_accepts_fragmented_json(self):
        client = await self.cached_client()
        self.assertFalse(client._session.auto_decompress)
        self.assertEqual(client._session.headers['Accept-Encoding'], 'gzip, deflate')
        raw = json.dumps({'data': {'records': [{'time': 1, 'query': '你好 🌤'}]}}, ensure_ascii=False).encode()
        at_limit = raw.ljust(_MAX_RESPONSE_BYTES)
        for encoding, wbits in [('identity', None), ('gzip', 31), ('deflate', 15)]:
            with self.subTest(encoding=encoding):
                wire = [zlib.compress(body, wbits=wbits) if wbits else body for body in (at_limit, at_limit + b' ')]
                chunk_size = 17 if wbits else 8191
                responses = [reply(payload, encoding=encoding, chunk_size=chunk_size) for payload in wire]
                with patch.object(aiohttp.ClientSession, 'request', side_effect=responses):
                    self.assertEqual(await client.conversation(FIRST), [VoiceEvent(FIRST.mina_id, '你好 🌤', 1)])
                    with self.assertRaises(XiaomiError):
                        await client.conversation(FIRST)

    async def test_record_limit_rejects_the_page_and_normalizes_only_usable_events(self):
        client = await self.cached_client()
        entry = {'query': ' \n 问问\u3000天气\t🌦 ', 'time': 1, 'requestId': '  r1\t'}
        records = [dict(entry, query='坏\ud800'), dict(entry, query='\udc00坏'),
                   dict(entry, time='9' * 21), dict(entry, time=10**1000), entry]
        records.extend(dict(entry, requestId=rid) for rid in ('\udfff', '\u3000', 'x' * (_MAX_REQUEST_ID + 1)))
        records.extend([None] * (_MAX_RECORDS - len(records)))
        responses = [reply({'data': {'records': [None] * _MAX_RECORDS + [entry]}}),
                     reply({'data': json.dumps({'records': records})})]
        with patch.object(aiohttp.ClientSession, 'request', side_effect=responses):
            with self.assertRaises(XiaomiError):
                await client.conversation(FIRST)
            events = await client.conversation(FIRST)
        self.assertEqual(events, [VoiceEvent(FIRST.mina_id, '问问 天气 🌦', 1, rid) for rid in ('r1', '', '', '')])

    async def test_conflicting_pages_raise_sanitized_error_and_mixed_pages_keep_local_rows(self):
        client = await self.cached_client()
        entry = {'query': 'local-fixture', 'time': 123, 'requestId': 'local-request-fixture'}
        foreign = dict(entry, deviceID=SECOND.mina_id, query='foreign-transcript-fixture',
                       time=124, requestId='foreign-request-fixture')
        mixed = [foreign,
                 dict(entry, hardware=FIRST.hardware, query='hardware-only-fixture'),
                 dict(entry, device={}),
                 dict(entry, deviceId=FIRST.mina_id, miotDID=501)]
        conflicting = [
            {'deviceID': FIRST.mina_id, 'deviceInfo': {'hardware': 'foreign-hardware'}, 'data': {'records': [entry]}},
            {'hardware': FIRST.hardware, 'data': json.dumps({'miotDID': SECOND.miot_did, 'records': []})},
            {'data': {'hardware': FIRST.hardware, 'records': [foreign]}},
            {'data': {'device_id': FIRST.mina_id, 'records': [entry, foreign]}},
        ]
        payloads = conflicting + [{'data': {'records': mixed}}, {'data': json.dumps({'records': []})}]
        secrets = (FIRST.mina_id, SECOND.mina_id, SECOND.miot_did, TOKEN['micoapi'][1],
                   foreign['query'], foreign['requestId'], 'foreign-hardware')
        diagnostics = set()
        with (self.assertNoLogs(level='DEBUG'),
              patch.object(aiohttp.ClientSession, 'request', side_effect=[reply(p) for p in payloads])):
            for _ in conflicting:
                try:
                    await client.conversation(FIRST)
                except XiaomiError as failure:
                    diagnostics.add(str(failure))
                    diagnostic = traceback.format_exc()
                else:
                    self.fail('expected a sanitized device conflict')
                for secret in secrets:
                    self.assertNotIn(secret, diagnostic)
            expected = VoiceEvent(FIRST.mina_id, entry['query'], entry['time'], entry['requestId'])
            self.assertEqual(await client.conversation(FIRST), [expected])
            self.assertEqual(await client.conversation(FIRST), [])
        self.assertEqual(len(diagnostics), 1)

    async def test_service_and_json_failures_never_include_private_context(self):
        client = await self.cached_client()
        transcript = 'private-utterance-fixture'
        private = ' '.join((FIRST.mina_id, FIRST.miot_did, TOKEN['micoapi'][1], transcript, 'raw-server-fixture'))
        malformed = [reply({'data': private}), reply({'data': {'records': private}}),
                     reply({'code': 7, 'message': private}), reply(private, status=502),
                     reply(private.encode()), reply(b'\xff'), reply(b'[' * 2000),
                     reply(zlib.compress(b'{}', wbits=31)[:-1], encoding='gzip')]
        with (self.assertNoLogs(level='DEBUG'),
              patch.object(aiohttp.ClientSession, 'request', side_effect=malformed)):
            for _ in malformed:
                with self.assertRaises(XiaomiError) as failure:
                    await client.conversation(FIRST)
                self.assertNotIn(private, str(failure.exception))
        async def fail_speech(*args):
            logging.getLogger('miservice').error('raw reply %s', private)
            logging.getLogger('aiohttp.internal').warning('invalid cookie %s', private)
            raise RuntimeError(private)

        with self.assertNoLogs(level='DEBUG'), patch.object(MiNAService, 'text_to_speech', new=fail_speech):
            try:
                await client.speak(FIRST, transcript, 'mina')
            except XiaomiError:
                diagnostic = traceback.format_exc()
            else:
                self.fail('expected a sanitized SDK failure')
        for value in (FIRST.mina_id, FIRST.miot_did, TOKEN['micoapi'][1], transcript, 'raw-server-fixture'):
            self.assertNotIn(value, diagnostic)

    async def test_successful_mina_targets_only_requested_device(self):
        client = await self.cached_client()
        first_gen = Speaker('初代', 'S12A', 'mina-first-gen', '')
        with (patch.object(MiNAService, 'text_to_speech', new_callable=AsyncMock, return_value=True) as mina,
              patch.object(MiIOService, 'miot_action', new_callable=AsyncMock) as miot):
            await client.speak(first_gen, '第一条')
            await client.speak(SECOND, '第二条', 'mina')
        self.assertEqual(mina.await_args_list, [call(first_gen.mina_id, '第一条'), call(SECOND.mina_id, '第二条')])
        miot.assert_not_awaited()

    async def test_auto_selects_model_specific_miot_play_text(self):
        client = await self.cached_client()
        for model, action in [('L05B', (5, 3)), ('LX04', (5, 1))]:
            device = Speaker('音箱', model, 'mina-' + model, 'miot-' + model)
            with (self.subTest(model=model),
                  patch.object(MiNAService, 'text_to_speech', new_callable=AsyncMock) as mina,
                  patch.object(MiIOService, 'miot_action', new_callable=AsyncMock, return_value=0) as miot):
                await client.speak(device, '本机播报')
                mina.assert_not_awaited()
                miot.assert_awaited_once_with(device.miot_did, action, ['本机播报'])

    async def test_uncertain_mina_ack_does_not_issue_another_speech_action(self):
        client = await self.cached_client()
        first_gen = Speaker('初代', 'S12', FIRST.mina_id, FIRST.miot_did)
        with patch.object(aiohttp.ClientSession, 'request', return_value=reply({'code': 0, 'data': {'code': -1}})) as http:
            with self.assertRaises(XiaomiError):
                await client.speak(first_gen, '本机播报')
        http.assert_called_once()
        request = http.call_args
        self.assertEqual(request.kwargs['data']['deviceId'], first_gen.mina_id)
        self.assertEqual(json.loads(request.kwargs['data']['message']), {'text': '本机播报'})
        self.assertEqual(request.kwargs['cookies']['serviceToken'], TOKEN['micoapi'][1])

    async def test_miot_requires_did_and_sends_it_with_xiaomiio_token(self):
        client = await self.cached_client()
        speaker = Speaker('触屏', 'LX04', SECOND.mina_id, '502')
        missing = Speaker('无 DID', 'LX04', SECOND.mina_id, '')
        with patch.object(aiohttp.ClientSession, 'request', return_value=reply({'code': 0, 'result': {'code': 0}})) as http:
            with self.assertRaises(ConfigurationError):
                await client.speak(missing, '本机播报')
            await client.speak(speaker, '本机播报')
        http.assert_called_once()
        request = http.call_args
        self.assertEqual(request.kwargs['cookies']['serviceToken'], TOKEN['xiaomiio'][1])
        params = json.loads(request.kwargs['data']['data'])['params']
        self.assertEqual(params, {'did': '502', 'siid': 5, 'aiid': 1, 'in': ['本机播报']})

    async def test_explicit_modes_and_unsupported_hardware(self):
        client = await self.cached_client()
        unknown = Speaker('其他', 'UNKNOWN', FIRST.mina_id, FIRST.miot_did)
        with (patch.object(MiNAService, 'text_to_speech', new_callable=AsyncMock, return_value=False) as mina,
              patch.object(MiIOService, 'miot_action', new_callable=AsyncMock, return_value=0) as miot):
            with self.assertRaises(XiaomiError):
                await client.speak(FIRST, '说话', 'mina')
            with self.assertRaises(XiaomiError):
                await client.speak(unknown, '说话')
            with self.assertRaises(ConfigurationError):
                await client.speak(unknown, '说话', 'miot')
            with self.assertRaises(ConfigurationError):
                await client.speak(FIRST, '说话', 'unknown')
            miot.assert_not_awaited()
            await client.speak(FIRST, '说话', 'miot')
            miot.assert_awaited_once_with(FIRST.miot_did, (5, 3), ['说话'])
            self.assertEqual(mina.await_count, 2)

    async def test_miot_accepts_only_integer_zero(self):
        client = await self.cached_client()
        for code in (-1, 1, False, True, '0', None, {}):
            with (self.subTest(code=code),
                  patch.object(MiIOService, 'miot_action', new_callable=AsyncMock, return_value=code),
                  self.assertRaises(XiaomiError)):
                await client.speak(FIRST, '播报', 'miot')

    async def test_missing_credentials_or_login_permission_never_starts_sdk_login(self):
        with patch.object(MiAccount, 'login', new_callable=AsyncMock) as login:
            for args, allowed in [((), False), (('user', 'secret'), False), (('user', ''), True)]:
                with self.subTest(args=len(args), allowed=allowed), self.assertRaises(LoginRequired):
                    async with XiaomiClient(self.path, *args, allow_login=allowed):
                        self.fail('should require login')
            self.cache({'userId': TOKEN['userId'], 'micoapi': []})
            with self.assertRaises(LoginRequired):
                await XiaomiClient(self.path).open()
            login.assert_not_awaited()

    async def test_explicit_login_with_missing_credentials_never_uses_an_existing_cache(self):
        self.cache(LEGACY)
        self.path.chmod(0o644)
        previous = self.path.read_bytes()
        with patch.object(MiAccount, 'login', new_callable=AsyncMock) as login:
            for args in ((), ('login-user-fixture',), ('', 'login-secret-fixture')):
                with self.subTest(args=args), self.assertRaises(LoginRequired):
                    async with XiaomiClient(self.path, *args, allow_login=True):
                        self.fail('expected explicit login to require both credentials')
            login.assert_not_awaited()
        self.assertEqual(self.path.read_bytes(), previous)
        self.assertEqual(stat.S_IMODE(self.path.stat().st_mode), 0o644)

    async def test_unattended_expired_session_preserves_cache_and_rejects_subsequent_calls(self):
        expired = [reply(status=401), reply({'code': 401}), reply({'code': '401'}),
                   reply({'code': 3, 'message': 'serviceToken expired'})]
        with patch.object(MiAccount, 'login', new_callable=AsyncMock) as login:
            for response in expired:
                client = await self.cached_client('user', 'ignored')
                previous = self.path.read_bytes()
                with patch.object(aiohttp.ClientSession, 'request', return_value=response) as http:
                    for _ in range(2):
                        with self.assertRaises(LoginRequired):
                            await client.list_speakers()
                    http.assert_called_once()
                self.assertEqual(self.path.read_bytes(), previous)
            login.assert_not_awaited()

    async def test_device_denial_leaves_the_same_service_usable_for_other_speakers(self):
        client = await self.cached_client()
        private = 'private-device-denial-fixture'
        denied = [reply(status=403), reply({'code': 403, 'message': 'auth failed ' + private}),
                  reply({'code': '403', 'message': private}),
                  reply({'code': 17, 'message': 'device authorization denied ' + private}),
                  reply({'code': 18, 'message': 'auth failed for this device ' + private})]
        with patch.object(aiohttp.ClientSession, 'request', side_effect=[*denied, reply({'data': {'records': []}})]) as http:
            for _ in denied:
                with self.assertRaises(XiaomiError) as failure:
                    await client.conversation(FIRST)
                self.assertNotIn(private, str(failure.exception))
            self.assertEqual(await client.conversation(SECOND), [])
        self.assertEqual(http.call_count, len(denied) + 1)

    async def test_interactive_refresh_retries_once_and_propagates_repeated_auth_error(self):
        grants = []

        async def grant(account, sid):
            account.token = {key: LEGACY[key] for key in ('userId', 'deviceId', 'passToken', 'extra', sid)}
            if sid in grants:
                account.token[sid] = ['AQID', 'refreshed-fixture']
            grants.append(sid)
            return True

        replies = [reply(status=401), reply({'code': 3, 'message': 'auth failed, private raw error'})]
        with (patch.object(MiAccount, 'login', new=grant),
              patch.object(aiohttp.ClientSession, 'request', side_effect=replies) as http):
            client = await self.cached_client('user', 'synthetic-login-value', allow_login=True)
            for _ in range(2):
                with self.assertRaises(LoginRequired) as failed:
                    await client.conversation(FIRST)
                self.assertNotIn('private raw error', str(failed.exception))
        self.assertEqual(grants, ['micoapi', 'xiaomiio', 'micoapi'])
        self.assertEqual(json.loads(self.path.read_bytes()), dict(TOKEN, micoapi=['AQID', 'refreshed-fixture']))
        cookies = [request.kwargs['cookies'] for request in http.call_args_list]
        self.assertEqual([c['serviceToken'] for c in cookies], [TOKEN['micoapi'][1], 'refreshed-fixture'])
        self.assertEqual([c['deviceId'] for c in cookies], [FIRST.mina_id, FIRST.mina_id])

    async def test_first_login_can_prompt_for_otp_and_provisions_both_services(self):
        # Exercise the installed SDK login, replacing only its account transport and OTP exchange.
        grant = dict(code=0, userId=TOKEN['userId'], passToken=LEGACY['passToken'], nonce=1)
        challenge = dict(code=1, sid='micoapi', qs='fixture', _sign='fixture', callback='fixture')
        seeds = []

        async def service_login(account, uri, data=None):
            seeds.append(account.token.get('passToken'))
            if data is not None:
                self.assertEqual(data['sid'], 'micoapi')
                return {'code': 0, 'notificationUrl': '/fe/service/identity/authStart?context=fixture'}
            if len(seeds) == 1:
                return challenge
            self.assertEqual(uri, 'serviceLogin?sid=xiaomiio&_json=true')
            self.assertFalse(self.path.exists())
            return dict(grant, location='fixture', ssecurity=TOKEN['xiaomiio'][0])

        async def verify_otp(account, sid, location):
            self.assertNotIsInstance(account._session.cookie_jar, aiohttp.DummyCookieJar)
            self.assertEqual(await account.otp_callback('Phone'), 'fixture-otp')
            account.token['extra'] = LEGACY['extra']
            return dict(grant, location=location, ssecurity=TOKEN[sid][0])

        with (patch.object(MiAccount, '_serviceLogin', new=service_login),
              patch.object(MiAccount, '_verify_otp', new=verify_otp),
              patch.object(MiAccount, '_securityTokenService', side_effect=[TOKEN[s][1] for s in ('micoapi', 'xiaomiio')]),
              patch('miservice.miaccount.get_random', return_value=TOKEN['deviceId']),
              patch('xiaoai_lan_bridge.xiaomi.getpass', return_value=' fixture-otp ') as otp):
            async with XiaomiClient(self.path, 'user', 'synthetic-login-value', allow_login=True):
                pass
        self.assertEqual(seeds, [None, None, LEGACY['passToken']])
        otp.assert_called_once()
        self.assertEqual(json.loads(self.path.read_text()), TOKEN)
        self.assertEqual(stat.S_IMODE(self.path.stat().st_mode), 0o600)
        # Exercise the installed MiIOService signer and actual inner result shape.
        with patch.object(aiohttp.ClientSession, 'request', return_value=reply({'code': 0, 'result': {'code': 0}})) as http:
            async with XiaomiClient(self.path) as client:
                await client.speak(FIRST, '测试', 'miot')
        self.assertEqual(http.call_args.args, ('POST', 'https://api.io.mi.com/app/miotspec/action'))
        self.assertEqual(http.call_args.kwargs['cookies'], {'userId': TOKEN['userId'], 'serviceToken': TOKEN['xiaomiio'][1],
                                                            'PassportDeviceId': TOKEN['deviceId']})
        self.assertEqual(json.loads(http.call_args.kwargs['data']['data'])['params'],
                         {'did': FIRST.miot_did, 'siid': 5, 'aiid': 3, 'in': ['测试']})

    async def test_grant_failure_or_changed_account_preserves_existing_cache(self):
        self.cache(dict(LEGACY, userId='previous-user'))
        self.path.chmod(0o644)
        previous = self.path.read_bytes()

        async def grant(account, sid):
            if sid == 'micoapi':
                self.assertIsNone(account.token)
                account.token = {key: LEGACY[key] for key in ('deviceId', 'userId', 'passToken', sid)}
            else:
                self.assertEqual(account.token['passToken'], LEGACY['passToken'])
                account.token.update(userId='different-user', xiaomiio=TOKEN[sid])
                return second_granted
            return True

        with patch.object(MiAccount, 'login', new=grant):
            for second_granted in (False, True):
                with self.subTest(second_granted=second_granted), self.assertRaises(LoginRequired):
                    await XiaomiClient(self.path, 'new-user', 'new-secret', allow_login=True).open()
                self.assertEqual(self.path.read_bytes(), previous)
                self.assertEqual(stat.S_IMODE(self.path.stat().st_mode), 0o644)

    async def test_atomic_token_store_repairs_legacy_mode_and_preserves_old_file_on_error(self):
        store = _TokenStore(self.path)
        self.cache(LEGACY)
        self.path.chmod(0o644)
        self.assertEqual(await store.load_token(), TOKEN)
        self.assertEqual(stat.S_IMODE(self.path.stat().st_mode), 0o600)
        old = self.path.read_bytes()

        def fail_replace(src, dst, *, src_dir_fd, dst_dir_fd):
            self.assertEqual(src_dir_fd, dst_dir_fd)
            self.assertTrue(os.path.samestat(os.fstat(src_dir_fd), self.path.parent.stat()))
            self.assertEqual(dst, self.path.name)
            temporary = self.path.parent / src
            self.assertEqual(stat.S_IMODE(temporary.stat().st_mode), 0o600)
            self.assertEqual(json.loads(temporary.read_text()), TOKEN)
            self.assertEqual(self.path.read_bytes(), old)
            raise OSError('private filesystem fixture')

        with patch('xiaoai_lan_bridge.xiaomi.os.replace', side_effect=fail_replace):
            with self.assertRaises(ConfigurationError) as failed:
                await store.save_token(LEGACY)
        self.assertNotIn('private filesystem fixture', str(failed.exception))
        self.assertEqual(self.path.read_bytes(), old)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    async def test_token_store_rejects_linked_and_special_files_without_touching_them(self):
        target = self.path.with_name('private-fixture.json')
        target.write_text(json.dumps(TOKEN), encoding='utf-8')
        target.chmod(0o644)
        previous = target.read_bytes()
        symlink = self.path.with_name('symlink-fixture.json')
        hardlink = self.path.with_name('hardlink-fixture.json')
        fifo = self.path.with_name('fifo-fixture')
        symlink.symlink_to(target)
        hardlink.hardlink_to(target)
        os.mkfifo(fifo, mode=0o600)
        for path in (symlink, hardlink, fifo):
            store = _TokenStore(path)
            for operation in (store.load_token(), store.save_token(TOKEN), store.save_token()):
                with self.subTest(path=path.name), self.assertRaises(ConfigurationError) as failure:
                    await operation
                self.assertNotIn(str(path), str(failure.exception))
        self.assertEqual(target.read_bytes(), previous)
        self.assertEqual(stat.S_IMODE(target.stat().st_mode), 0o644)
        self.assertTrue(symlink.is_symlink())
        self.assertTrue(hardlink.samefile(target))
        self.assertTrue(fifo.is_fifo())

    async def test_token_store_rejects_unsafe_parent_and_creates_private_state(self):
        target = self.path.parent / 'state-fixture'
        store = _TokenStore(target / self.path.name)
        await store.save_token(TOKEN)
        self.assertEqual(stat.S_IMODE(target.stat().st_mode), 0o700)
        self.assertEqual(stat.S_IMODE(store.path.stat().st_mode), 0o600)
        previous = store.path.read_bytes()
        alias = self.path.parent / 'directory-link-fixture'
        alias.symlink_to(target, target_is_directory=True)
        target.chmod(0o755)
        self.assertEqual(await store.load_token(), TOKEN)
        for path, mode in ((alias / self.path.name, 0o755), (store.path, 0o775), (store.path, 0o777)):
            with self.subTest(path=path, mode=mode):
                target.chmod(mode)
                invalid = _TokenStore(path)
                with self.assertRaises(ConfigurationError):
                    await invalid.load_token()
                with self.assertRaises(ConfigurationError):
                    await invalid.save_token({'new': 'fixture'})
                self.assertEqual(store.path.read_bytes(), previous)
                self.assertEqual(stat.S_IMODE(target.stat().st_mode), mode)

    async def test_sdk_login_logs_and_exception_are_private_even_at_debug(self):
        # Exercise the real MiAccount.login error path, including its logger.exception.
        secrets = [FIRST.mina_id, 'private-account', 'private-login-secret', 'private-utterance', 'raw-remote-error']
        entered = asyncio.Event()
        release = asyncio.Event()

        async def fail_auth(*args, **kwargs):
            logging.getLogger('miservice').debug('OTP response %s', secrets)
            entered.set()
            await release.wait()
            raise RuntimeError(' '.join(secrets))

        async def unrelated_task():
            await entered.wait()
            logging.getLogger('miservice').info('unrelated operation')
            release.set()

        async def login():
            try:
                async with XiaomiClient(self.path, secrets[1], secrets[2], allow_login=True):
                    self.fail('login should fail')
            except LoginRequired:
                return traceback.format_exc()

        with patch.object(MiAccount, '_serviceLogin', new=fail_auth), self.assertLogs('miservice', level='DEBUG') as logs:
            diagnostic, _ = await asyncio.wait_for(asyncio.gather(login(), unrelated_task()), timeout=3)
        self.assertEqual(logs.output, ['INFO:miservice:unrelated operation'])
        for value in secrets:
            self.assertNotIn(value, diagnostic)
        self.assertFalse(self.path.exists())
