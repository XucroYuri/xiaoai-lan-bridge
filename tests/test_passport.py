from contextlib import asynccontextmanager
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch
from urllib.parse import urlencode

from miservice import MiAccount
from yarl import URL

from xiaoai_lan_bridge.errors import LoginRequired
from xiaoai_lan_bridge.passport import InteractiveAccount, PassportFlow
from xiaoai_lan_bridge.xiaomi import XiaomiClient


class PassportTests(unittest.IsolatedAsyncioTestCase):
    async def test_interactive_failure_explains_auth_stage_without_logging_raw_response(self):
        initial = dict(code=1, qs='test', sid='micoapi', _sign='test', callback='test')
        for reply, label in [({'code': 70016}, '70016'), ({'code': 87001}, '图形验证'), ({'code': 70022}, '暂时限制')]:
            with self.subTest(label=label), tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / 'synthetic.json'
                with (patch.object(MiAccount, '_serviceLogin', side_effect=[initial, dict(reply, detail='synthetic-private')]),
                      self.assertRaises(LoginRequired) as issue):
                    async with XiaomiClient(path, 'synthetic-user', 'synthetic-secret', allow_login=True):
                        self.fail('no grant')
                message = str(issue.exception)
                self.assertIn('音箱服务', message)
                self.assertIn(label, message)
                self.assertNotIn('synthetic', message)
                self.assertNotIn('通过 CLI 登录', message)
                self.assertFalse(path.exists())

    async def test_only_supported_auth2_challenge_enters_verification(self):
        challenge = 'https://account.xiaomi.com/fe/service/identity/authStart?context=test'
        account = InteractiveAccount(None, 'test', 'test', token_store=None)
        account.flow = PassportFlow()
        account.requested_sid = 'micoapi'
        for code, target, allowed in [(81003, challenge, True), (70016, challenge, False),
                                      (81003, 'https://other.invalid/check', False)]:
            with self.subTest(code=code, target=target):
                response = {'code': code, 'notificationUrl': target}
                with (patch.object(MiAccount, '_serviceLogin', return_value=response),
                      patch.object(account, '_verify_otp', return_value={'code': 0}) as verify):
                    if target != challenge:
                        with self.assertRaises(LoginRequired):
                            await account._serviceLogin('serviceLoginAuth2', {'sid': 'micoapi'})
                    else:
                        result = await account._serviceLogin('serviceLoginAuth2', {'sid': 'micoapi'})
                        self.assertEqual(result['code'], 0 if allowed else code)
                    self.assertEqual(verify.await_count, int(allowed))

    async def test_confirm_phone_requires_local_choice_and_approved_destination(self):
        end = 'https://account.xiaomi.com/pass/serviceLoginAuth2/end?ticket=synthetic'
        for destination, answer, count in [(end, 'y', 1), (end, 'n', 0), ('https://other.invalid/verify', 'y', 0)]:
            with self.subTest(answer=answer, approved=destination == end):
                account = InteractiveAccount(None, 'test', 'test', token_store=None)
                account.token = {'deviceId': 'synthetic'}
                account.flow = flow = PassportFlow()
                account.requested_sid = 'micoapi'
                flow.verifying = True
                config = flow.trace()
                config.freeze()
                url = 'https://account.xiaomi.com/fe/service/verifyPhone?' + urlencode({'confirmUrl': destination})
                response = SimpleNamespace(url=url, status=200)
                event = SimpleNamespace(response=response, method='GET', url=URL(url))
                if destination != end:
                    with self.assertRaises(LoginRequired):
                        await config.on_request_end.send(None, SimpleNamespace(resume=True), event)
                    self.assertIsNone(flow.confirm_url)
                    continue
                for resume, status in [(False, 200), (True, 429), (True, 500)]:
                    response.status = status
                    with self.assertRaises(LoginRequired):
                        await config.on_request_end.send(None, SimpleNamespace(resume=resume), event)
                    self.assertIsNone(flow.confirm_url)
                response.status = 200
                await config.on_request_end.send(None, SimpleNamespace(resume=True), event)
                sent = []

                @asynccontextmanager
                async def request(url, **kwargs):
                    self.assertFalse(kwargs['allow_redirects'])
                    sent.append(url)
                    yield SimpleNamespace(status=302, read=AsyncMock(return_value=b''))

                with (patch.object(account, 'request', side_effect=request), patch('builtins.input', return_value=answer) as prompt,
                      patch.object(MiAccount, '_serviceLogin', return_value={'code': 0}) as resume):
                    if answer == 'n':
                        with self.assertRaises(LoginRequired):
                            await account._serviceLogin('serviceLogin?sid=micoapi')
                        resume.assert_not_awaited()
                    else:
                        self.assertEqual(await account._serviceLogin('serviceLogin?sid=micoapi'), {'code': 0})
                self.assertEqual(sent, [end] * count)
                self.assertEqual(prompt.call_count, int(destination == end))

    async def test_ticket_receipt_and_redirects_must_be_verified(self):
        flow = PassportFlow()
        flow.verifying = True
        trace = flow.trace()
        trace.freeze()
        origin = 'https://account.xiaomi.com'
        url = URL(origin + '/identity/auth/verifyPhone')
        for body, valid in [(b'{"code":1,"location":"/next"}', False),
                            (b'{"code":false,"location":"/next"}', False),
                            (b'{"code":0,"location":"/next"}', True)]:
            response = SimpleNamespace(url=url, status=200, read=AsyncMock(return_value=body))
            event = SimpleNamespace(response=response, method='POST', url=url)
            if valid:
                await trace.on_request_end.send(None, SimpleNamespace(), event)
                ctx = SimpleNamespace()
                await trace.on_request_start.send(None, ctx, SimpleNamespace(url=URL(origin + '/next')))
                self.assertTrue(ctx.resume)
                self.assertIsNone(flow.resume_location)
            else:
                with self.assertRaises(LoginRequired):
                    await trace.on_request_end.send(None, SimpleNamespace(), event)
                self.assertIsNone(flow.resume_location)
        with self.assertRaises(LoginRequired):
            await trace.on_request_redirect.send(None, SimpleNamespace(), SimpleNamespace(
                url=url, response=SimpleNamespace(headers={'Location': 'https://other.invalid/'})))
