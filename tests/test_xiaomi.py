import asyncio
from contextlib import asynccontextmanager
from dataclasses import FrozenInstanceError
import json
import logging
from pathlib import Path
import stat
from tempfile import TemporaryDirectory
import traceback
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, call, patch

import aiohttp
from miservice import MiAccount, MiIOService, MiNAService

from xiaoai_lan_bridge.errors import ConfigurationError, LoginRequired, XiaomiError
from xiaoai_lan_bridge.models import Speaker, VoiceEvent
from xiaoai_lan_bridge.xiaomi import XiaomiClient, _TokenStore


# All identities, transcripts and tokens in this module are local test fixtures.
FIRST = Speaker('书房', 'L05B', 'mina-fixture-a', '501')
SECOND = Speaker('客厅', 'L05B', 'mina-fixture-b', '502')
URL = 'https://userprofile.mina.mi.com/device_profile/v2/conversation'
TOKEN = {'userId': 'account-fixture', 'deviceId': 'passport-fixture', 'passToken': 'pass-fixture',
         'micoapi': ['AQID', 'mina-token-fixture'], 'xiaomiio': ['BAUG', 'miot-token-fixture']}


@asynccontextmanager
async def reply(body=None, status=200):
    await asyncio.sleep(0)  # Allow concurrent requests to overlap.
    yield SimpleNamespace(status=status, json=AsyncMock(return_value=body))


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
        self.cache(TOKEN)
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

    async def test_conversation_separates_same_model_devices_and_parses_json_records(self):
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
            self.assertEqual(request.kwargs['params'], {'source': 'dialogu', 'hardware': device.hardware,
                                                       'timestamp': 1700000000999, 'limit': 2})
            cookies = request.kwargs['cookies']
            self.assertEqual(cookies, {'deviceId': device.mina_id, 'userId': TOKEN['userId'],
                                       'serviceToken': TOKEN['micoapi'][1]})
            actual_cookies.append(cookies)
        self.assertIsNot(actual_cookies[0], actual_cookies[1])

    async def test_foreign_ids_filter_envelope_data_and_individual_records(self):
        client = await self.cached_client()
        entry = {'query': 'local', 'time': 123, 'requestId': 'request-fixture'}
        one_record = json.dumps({'records': [entry]})
        mixed = [dict(entry, deviceID=FIRST.mina_id, miotDID=SECOND.miot_did),
                 dict(entry, deviceInfo={'device_id': SECOND.mina_id}),
                 dict(entry, device={'id': SECOND.miot_did}),
                 dict(entry, deviceId=SECOND.mina_id, query='foreign'),
                 dict(entry, deviceId=FIRST.mina_id, miotDID=501)]
        payloads = [{'deviceID': SECOND.mina_id, 'data': one_record},
                    {'data': json.dumps({'miotDID': SECOND.miot_did, 'records': [entry]})},
                    {'data': json.dumps({'deviceId': FIRST.mina_id, 'records': mixed})}]
        with patch.object(aiohttp.ClientSession, 'request', side_effect=[reply(p) for p in payloads]):
            self.assertEqual(await client.conversation(FIRST), [])
            self.assertEqual(await client.conversation(FIRST), [])
            self.assertEqual(await client.conversation(FIRST), [VoiceEvent(FIRST.mina_id, 'local', 123, 'request-fixture')])

    async def test_service_and_json_failures_never_include_private_context(self):
        client = await self.cached_client()
        transcript = 'private-utterance-fixture'
        private = ' '.join((FIRST.mina_id, FIRST.miot_did, TOKEN['micoapi'][1], transcript, 'raw-server-fixture'))
        malformed = [reply({'data': private}), reply({'data': {'records': private}}),
                     reply({'code': 7, 'message': private}), reply(private, status=502)]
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

    async def test_unattended_401_preserves_cache_and_rejects_subsequent_calls(self):
        client = await self.cached_client('user', 'ignored')
        previous = self.path.read_bytes()
        with (patch.object(MiAccount, 'login', new_callable=AsyncMock) as login,
              patch.object(aiohttp.ClientSession, 'request', return_value=reply(status=401)) as http):
            for _ in range(2):
                with self.assertRaises(LoginRequired):
                    await client.list_speakers()
            http.assert_called_once()
            login.assert_not_awaited()
        self.assertEqual(self.path.read_bytes(), previous)

    async def test_interactive_refresh_retries_once_and_propagates_repeated_auth_error(self):
        grants = []

        async def grant(account, sid):
            account.token = {key: TOKEN[key] for key in ('userId', 'deviceId', 'passToken', sid)}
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
        cookies = [request.kwargs['cookies'] for request in http.call_args_list]
        self.assertEqual([c['serviceToken'] for c in cookies], [TOKEN['micoapi'][1], 'refreshed-fixture'])
        self.assertEqual([c['deviceId'] for c in cookies], [FIRST.mina_id, FIRST.mina_id])

    async def test_first_login_can_prompt_for_otp_and_provisions_both_services(self):
        logins = []
        login_sessions = []

        async def grant(account, sid):
            logins.append(sid)
            login_sessions.append(account._session)
            self.assertNotIsInstance(account._session.cookie_jar, aiohttp.DummyCookieJar)
            if sid == 'micoapi':
                self.assertEqual(await account.otp_callback('Phone'), 'fixture-otp')
            else:
                self.assertEqual(account.token['passToken'], TOKEN['passToken'])
            account.token = {key: TOKEN[key] for key in ('userId', 'deviceId', 'passToken', sid)}
            return True

        with (patch.object(MiAccount, 'login', new=grant),
              patch('xiaoai_lan_bridge.xiaomi.getpass', return_value=' fixture-otp ') as otp):
            async with XiaomiClient(self.path, 'user', 'synthetic-login-value', allow_login=True):
                pass
        self.assertEqual(logins, ['micoapi', 'xiaomiio'])
        self.assertTrue(all(session.closed for session in login_sessions))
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

    async def test_explicit_login_preserves_existing_cache_when_second_grant_fails(self):
        self.cache(dict(TOKEN, userId='previous-user', passToken='previous-pass'))
        previous = self.path.read_bytes()
        seeds = []

        async def grant(account, sid):
            seeds.append((sid, account.token))
            if sid == 'xiaomiio':
                return False
            account.token = {key: TOKEN[key] for key in ('userId', 'deviceId', 'passToken', sid)}
            return True

        with patch.object(MiAccount, 'login', new=grant), self.assertRaises(LoginRequired):
            await XiaomiClient(self.path, 'new-user', 'new-secret', allow_login=True).open()
        self.assertEqual(seeds, [('micoapi', None), ('xiaomiio', {key: TOKEN[key] for key in ('deviceId', 'userId', 'passToken')})])
        self.assertEqual(self.path.read_bytes(), previous)

    async def test_atomic_token_store_repairs_legacy_mode_and_preserves_old_file_on_error(self):
        store = _TokenStore(self.path)
        self.cache(TOKEN)
        self.path.chmod(0o644)
        self.assertEqual(await store.load_token(), TOKEN)
        self.assertEqual(stat.S_IMODE(self.path.stat().st_mode), 0o600)
        old = self.path.read_bytes()

        def fail_replace(src, dst):
            self.assertEqual(Path(dst), self.path)
            self.assertEqual(Path(src).parent, self.path.parent)
            self.assertEqual(stat.S_IMODE(Path(src).stat().st_mode), 0o600)
            self.assertEqual(json.loads(Path(src).read_text()), {'new': 'fixture'})
            self.assertEqual(self.path.read_bytes(), old)
            raise OSError('private filesystem fixture')

        with patch('xiaoai_lan_bridge.xiaomi.os.replace', side_effect=fail_replace):
            with self.assertRaises(ConfigurationError) as failed:
                await store.save_token({'new': 'fixture'})
        self.assertNotIn('private filesystem fixture', str(failed.exception))
        self.assertEqual(self.path.read_bytes(), old)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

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
