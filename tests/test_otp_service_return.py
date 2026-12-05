"""Run the installed SDK against a synthetic account and a separate STS endpoint."""
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
import json
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

from yarl import URL

from xiaoai_lan_bridge.errors import LoginRequired
from xiaoai_lan_bridge.passport import InteractiveAccount
from xiaoai_lan_bridge.xiaomi import XiaomiClient


class ServiceReturnTests(unittest.IsolatedAsyncioTestCase):
    async def test_verified_return_requires_fresh_grant_and_separate_signed_exchange(self):
        for mode in ('redirect', 'direct', 'fragment', 'port', 'grant_fragment', 'wrong_service', 'wrong_sid', 'wrong_grant_sid',
                     'empty_query', 'rejected_ticket', 'no_grant'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                await self.run_flow(mode, Path(directory)/'synthetic.json')

    async def run_flow(self, mode, path):
        account_url = 'https://account.xiaomi.com'
        endpoints = {'micoapi': 'https://api2.mina.mi.com/sts', 'xiaomiio': 'https://sts.api.io.mi.com/sts'}
        resume = account_url + '/pass/serviceLoginAuth2/end?session=test'
        returned = endpoints['xiaomiio' if mode == 'wrong_service' else 'micoapi'] + '?ticket=test'
        if mode == 'port':
            returned = returned.replace('.com/', '.com:443/')
        requests = []
        verified = False

        @asynccontextmanager
        async def transport(account, addr, method='GET', **kwargs):
            nonlocal verified
            url = URL(addr)
            ctx = SimpleNamespace()
            evt = SimpleNamespace(url=url, method=method)
            trace, = account._session.trace_configs
            await trace.on_request_start.send(None, ctx, evt)
            requests.append((method, url.host, url.path, 'clientSign' in url.query))
            body = {}
            response = SimpleNamespace(status=200, url=url, headers={}, cookies={})
            evt.response = response
            if url.path == '/pass/serviceLogin':
                sid = url.query['sid']
                if not verified or mode == 'no_grant':
                    body = dict(code=1, sid='xiaomiio' if mode == 'wrong_sid' else sid, qs='fixture',
                                _sign='fixture', callback=endpoints[sid])
                else:
                    body = dict(code=0, userId='42', passToken='test', location=endpoints[sid]+'?a=1',
                                nonce=1, ssecurity='AQID')
                    if mode == 'wrong_grant_sid':
                        body['sid'] = 'xiaomiio'
                    if sid == 'micoapi' and mode == 'grant_fragment':
                        body['location'] += '#fixture'
                    if mode == 'empty_query':
                        body['location'] = endpoints[sid]
            elif url.path == '/pass/serviceLoginAuth2':
                body = dict(code=81003, notificationUrl='/fe/service/identity/authStart')
            elif url.path == '/identity/list':
                body = dict(flag=4)
            elif url.path == '/identity/auth/verifyPhone' and method == 'POST':
                verified = mode != 'rejected_ticket'
                body = dict(code=0 if verified else 1, location=returned if mode in ('direct', 'rejected_ticket')
                            else resume + ('#done' if mode == 'fragment' else ''))
            elif url.path == '/pass/serviceLoginAuth2/end':
                response.status = 302
                response.headers = {'Location': returned}
                await trace.on_request_redirect.send(None, ctx, evt)
                self.fail('provider callback should never be followed by OTP transport')
            elif url.path == '/sts':
                self.assertFalse(account.flow.verifying)
                self.assertIn('clientSign', url.query)
                self.assertNotIn('cookies', kwargs)
                response.cookies = {'serviceToken': SimpleNamespace(value='synthetic-grant')}
            else:
                self.assertIn(url.path, ('/identity/auth/verifyPhone', '/identity/auth/sendPhoneTicket',
                                         '/fe/service/identity/authStart'))
            response.read = AsyncMock(return_value=json.dumps(body).encode())
            await trace.on_request_end.send(None, ctx, evt)
            yield response

        with patch.object(InteractiveAccount, 'request', new=transport), patch('xiaoai_lan_bridge.xiaomi.getpass', return_value='synthetic') as otp:
            client = XiaomiClient(path, 'synthetic-user', 'synthetic-value', allow_login=True)
            if mode in ('redirect', 'direct', 'fragment', 'port', 'grant_fragment'):
                async with client:
                    pass
                self.assertEqual(set(json.loads(path.read_text())), {'userId', 'deviceId', 'micoapi', 'xiaomiio'})
                self.assertEqual(sum(r[3] for r in requests), 2)
            else:
                with self.assertRaises(LoginRequired):
                    async with client:
                        self.fail('unverified account')
                self.assertFalse(path.exists())
                self.assertFalse(any(r[3] for r in requests))
            self.assertEqual(otp.call_count, 0 if mode == 'wrong_sid' else 1)
