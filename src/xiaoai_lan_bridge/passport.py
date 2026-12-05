"""Interactive diagnostics and the confirmed-phone continuation for MiService 3.0.1."""
import asyncio
from urllib.parse import parse_qs, urljoin, urlsplit

import aiohttp
from miservice import MiAccount
from miservice.miaccount import UA_OTP, parse_resp
from yarl import URL

from .errors import LoginRequired


_ACCOUNT = 'https://account.xiaomi.com'
_SERVICE_CALLBACKS = {'micoapi': 'https://api2.mina.mi.com/sts',
                      'xiaomiio': 'https://sts.api.io.mi.com/sts'}


class _ReadVerifiedGrant(Exception):
    """Stop the OTP transport before the service origin and resume on Passport."""


def _matches_callback(url: str, endpoint: str | None) -> bool:
    if not endpoint:
        return False
    try:
        candidate, expected = urlsplit(url), urlsplit(endpoint)
        return (not any(c in url for c in '\r\n\\') and candidate.scheme == 'https'
                and candidate.netloc.lower() in (expected.netloc, expected.netloc + ':443')
                and candidate.path == expected.path)
    except (TypeError, ValueError):
        return False


def _account_path(url: str, path: str | None = None) -> bool:
    try:
        parts = urlsplit(url)
        return (parts.scheme == 'https' and parts.netloc.lower() in ('account.xiaomi.com', 'account.xiaomi.com:443')
                and (path is None or parts.path == path) and not any(c in url for c in '\r\n\\'))
    except ValueError:
        return False


class InteractiveLoginError(LoginRequired):
    """A safe diagnostic generated during explicit account authentication."""


class PassportFlow:
    def __init__(self):
        self.stage = '连接小米账号服务'
        self.hint = ''
        self.confirm_url = None
        self.verifying = False
        self.resume_location = None
        self.callback = None

    def diagnostic(self, service):
        name = '音箱服务' if service == 'micoapi' else '米家设备服务'
        return InteractiveLoginError(f'{name}授权未完成（{self.stage}）。{self.hint or "请在小米账号官网确认能否正常登录。"}')

    def trace(self):
        trace = aiohttp.TraceConfig()

        def checked(url, step):
            if not _account_path(str(url)):
                self.hint = f'{step}的目标超出已核实范围，已停止连接。'
                raise LoginRequired(self.hint)

        async def started(session, context, event):
            if self.verifying:
                checked(event.url, '发起验证请求')
                context.resume = (self.resume_location is not None
                                  and event.url.with_fragment(None) == self.resume_location)
                self.resume_location = None

        async def redirected(session, context, event):
            if self.verifying:
                target = event.response.headers.get('Location') or event.response.headers.get('URI')
                if target:
                    destination = urljoin(str(event.url), target)
                    if getattr(context, 'resume', False) and event.method == 'GET' and _matches_callback(destination, self.callback):
                        # The account has finished its redirect. Do not forward the OTP
                        # request, headers or cookies to the service-token endpoint.
                        raise _ReadVerifiedGrant
                    checked(destination, '验证页面跳转')

        async def failed(session, context, event):
            if isinstance(event.exception, (aiohttp.ClientConnectionError, TimeoutError)):
                self.hint = '连接超时或中断，请检查本机到小米服务的网络连接。'

        async def finished(session, context, event):
            if event.response.status == 429:
                self.hint = '小米暂时限制登录次数，请稍后再试。'
            elif event.response.status >= 500:
                self.hint = '小米服务暂时不可用，请稍后再试。'
            if not self.verifying:
                return
            response = event.response
            final = str(response.url)
            if _account_path(final, '/fe/service/verifyPhone'):
                values = parse_qs(urlsplit(final).query).get('confirmUrl', [])
                url = urljoin(_ACCOUNT, values[0]) if len(values) == 1 else ''
                if not (getattr(context, 'resume', False) and response.status == 200
                        and _account_path(url, '/pass/serviceLoginAuth2/end')):
                    self.hint = '手机号确认页未能核对，请在小米账号官网完成安全验证。'
                    raise LoginRequired(self.hint)
                self.confirm_url = url
            elif event.method == 'POST' and urlsplit(str(event.url)).path in (
                    '/identity/auth/verifyPhone', '/identity/auth/verifyEmail'):
                body = parse_resp(await response.read())
                location = body.get('location') if isinstance(body, dict) else None
                code = body.get('code') if isinstance(body, dict) else None
                if response.status != 200 or type(code) is not int or code != 0 or not isinstance(location, str) or not location:
                    raise LoginRequired('验证码未验证成功。')
                self.stage = '验证码已通过，恢复小米会话'
                self.hint = '小米已接收验证码，等待账号服务返回授权。'
                location = urljoin(_ACCOUNT, location)
                if _matches_callback(location, self.callback):
                    raise _ReadVerifiedGrant
                checked(location, '验证码回执')
                self.resume_location = URL(location).with_fragment(None)

        trace.on_request_start.append(started)
        trace.on_request_redirect.append(redirected)
        trace.on_request_exception.append(failed)
        trace.on_request_end.append(finished)
        return trace


class InteractiveAccount(MiAccount):
    """Use the SDK for authentication, OTP and service-token verification."""
    flow: PassportFlow
    requested_sid: str

    async def login(self, sid):
        self.requested_sid = sid
        self.flow.callback = None
        return await super().login(sid)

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
            if data.get('sid') != self.requested_sid:
                flow.hint = '小米返回的服务标识与本次请求不符，已停止授权。'
                raise LoginRequired(flow.hint)
        result = await super()._serviceLogin(uri, data)
        if not isinstance(result, dict):
            return result
        if 'sid' in result and result['sid'] != self.requested_sid:
            flow.hint = '小米返回的服务标识与本次请求不符，已停止授权。'
            raise LoginRequired(flow.hint)
        code = result.get('code')
        if code == 70022:
            flow.hint = '小米暂时限制登录次数（70022），请稍后再试。'
            raise LoginRequired(flow.hint)
        if data is not None and (code == 87001 or result.get('captchaUrl') not in (None, '', 'null')):
            flow.hint = '小米要求图形验证。请先在 account.xiaomi.com 完成官方验证，勿连续尝试密码。'
            raise LoginRequired(flow.hint)
        if data is not None and code in (0, 81003) and result.get('notificationUrl'):
            expected = _SERVICE_CALLBACKS.get(self.requested_sid)
            flow.callback = expected if _matches_callback(data.get('callback', ''), expected) else None
            target = urljoin(_ACCOUNT, str(result['notificationUrl']))
            if not _account_path(target, '/fe/service/identity/authStart') and not _account_path(target, '/identity/authStart'):
                flow.stage = '小米安全验证'
                flow.hint = '此验证方式需要在小米账号官网完成。'
                raise LoginRequired(flow.hint)
            if result.get('code') != 0:
                # Some challenges carry an error code. Only a completed, verified
                # grant is returned; do not reinterpret an error as a success.
                return await self._verify_otp(self.requested_sid, target)
            result = dict(result, notificationUrl=target)
        if data is not None and code == 70016:
            flow.hint = '小米未接受此次认证（70016）。请在小米账号官网核对账号和登录方式。'
        return result

    async def _verify_otp(self, sid, ntf):
        self.flow.stage = '短信或邮箱验证'
        self.flow.hint = '请检查验证码是否已送达、是否使用了本次验证码。'
        self.flow.verifying = True
        try:
            return await super()._verify_otp(sid, ntf)
        except _ReadVerifiedGrant:
            self.flow.stage = '验证码通过后获取服务授权'
            self.flow.hint = '小米已接收验证码，但尚未返回此服务的有效授权。'
            grant = await self._serviceLogin(f'serviceLogin?sid={sid}&_json=true')
            code = grant.get('code') if isinstance(grant, dict) else None
            if (type(code) is not int or code != 0 or grant.get('notificationUrl')
                    or not _matches_callback(grant.get('location', ''), self.flow.callback)):
                raise LoginRequired(self.flow.hint) from None
            location = urlsplit(grant['location'])
            if not location.query:
                raise LoginRequired(self.flow.hint) from None
            return dict(grant, location=location._replace(fragment='').geturl())
        finally:
            self.flow.verifying = False
            self.flow.confirm_url = None
            self.flow.resume_location = None

    async def _securityTokenService(self, location, nonce, ssecurity):
        self.flow.stage = '获取服务令牌'
        self.flow.hint = '账号认证已通过，但服务令牌尚未取得。请检查到小米服务的连接后再试。'
        return await super()._securityTokenService(location, nonce, ssecurity)
