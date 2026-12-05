"""Interactive diagnostics and the confirmed-phone continuation for MiService 3.0.1."""
import asyncio
from urllib.parse import parse_qs, urljoin, urlsplit

import aiohttp
from miservice import MiAccount
from miservice.miaccount import UA_OTP

from .errors import LoginRequired


_ACCOUNT = 'https://account.xiaomi.com'


def _account_path(url: str, path: str) -> bool:
    try:
        parts = urlsplit(url)
        return (parts.scheme == 'https' and parts.netloc == 'account.xiaomi.com'
                and parts.path == path and not parts.fragment and not any(c in url for c in '\r\n\\'))
    except ValueError:
        return False


class PassportFlow:
    def __init__(self):
        self.stage = '连接小米账号服务'
        self.hint = ''
        self.confirm_url = None
        self.verifying = False

    def diagnostic(self, service):
        name = '音箱服务' if service == 'micoapi' else '米家设备服务'
        return LoginRequired(f'{name}授权未完成（{self.stage}）。{self.hint or "请在小米账号官网确认能否正常登录。"}')

    def trace(self):
        trace = aiohttp.TraceConfig()

        async def failed(session, context, event):
            if isinstance(event.exception, (aiohttp.ClientConnectionError, TimeoutError)):
                self.hint = '连接超时或中断，请检查本机到小米服务的网络连接。'

        async def finished(session, context, event):
            if event.response.status == 429:
                self.hint = '小米暂时限制登录次数，请稍后再试。'
            elif event.response.status >= 500:
                self.hint = '小米服务暂时不可用，请稍后再试。'
            if self.verifying:
                final = str(event.response.url)
                if _account_path(final, '/fe/service/verifyPhone'):
                    values = parse_qs(urlsplit(final).query).get('confirmUrl', [])
                    if len(values) == 1:
                        url = urljoin(_ACCOUNT, values[0])
                        if _account_path(url, '/pass/serviceLoginAuth2/end'):
                            self.confirm_url = url

        trace.on_request_exception.append(failed)
        trace.on_request_end.append(finished)
        return trace


class InteractiveAccount(MiAccount):
    """Use the SDK for authentication, OTP and service-token verification."""
    flow: PassportFlow

    async def _serviceLogin(self, uri, data=None):
        flow = self.flow
        if flow.verifying and flow.confirm_url and uri.startswith('serviceLogin?'):
            # The official post-OTP page waits for a click before issuing the grant.
            # Ask locally before using its validated same-origin continuation.
            url, flow.confirm_url = flow.confirm_url, None
            flow.stage = '确认手机号'
            flow.hint = '这一步需要本人确认。'
            answer = await asyncio.to_thread(input, '小米要求确认刚验证的手机号用于本次登录。确认请按 y 后回车，其他输入取消：')
            if answer.strip().lower() != 'y':
                raise LoginRequired(flow.hint)
            async with self.request(url, headers={'User-Agent': UA_OTP}, cookies={'deviceId': self.token['deviceId']},
                                    allow_redirects=False) as response:
                await response.read()
                if response.status not in (200, 204, 301, 302, 303, 307, 308):
                    raise LoginRequired(flow.hint)
            flow.hint = '验证码已验证，但小米尚未完成会话授权。'
        if data is not None:
            flow.stage = '校验账号和密码'
        result = await super()._serviceLogin(uri, data)
        if not isinstance(result, dict):
            return result
        code = result.get('code')
        if code == 70022:
            flow.hint = '小米暂时限制登录次数（70022），请稍后再试。'
            raise LoginRequired(flow.hint)
        if data is not None and (code == 87001 or result.get('captchaUrl') not in (None, '', 'null')):
            flow.hint = '小米要求图形验证。请先在 account.xiaomi.com 完成官方验证，勿连续尝试密码。'
            raise LoginRequired(flow.hint)
        if data is not None and code in (0, 81003) and result.get('notificationUrl'):
            target = urljoin(_ACCOUNT, str(result['notificationUrl']))
            if not _account_path(target, '/fe/service/identity/authStart') and not _account_path(target, '/identity/authStart'):
                flow.stage = '小米安全验证'
                flow.hint = '此验证方式需要在小米账号官网完成。'
                raise LoginRequired(flow.hint)
            if result.get('code') != 0:
                # Some challenges carry an error code. Only a completed, verified
                # grant is returned; do not reinterpret an error as a success.
                return await self._verify_otp(data['sid'], target)
        if data is not None and code == 70016:
            flow.hint = '小米未接受此次认证（70016）。请在小米账号官网核对账号和登录方式。'
        return result

    async def _verify_otp(self, sid, ntf):
        self.flow.stage = '短信或邮箱验证'
        self.flow.hint = '请检查验证码是否已送达、是否使用了本次验证码。'
        self.flow.verifying = True
        try:
            return await super()._verify_otp(sid, ntf)
        finally:
            self.flow.verifying = False
            self.flow.confirm_url = None

    async def _securityTokenService(self, location, nonce, ssecurity):
        self.flow.stage = '获取服务令牌'
        self.flow.hint = '账号认证已通过，但服务令牌尚未取得。请检查到小米服务的连接后再试。'
        return await super()._securityTokenService(location, nonce, ssecurity)
