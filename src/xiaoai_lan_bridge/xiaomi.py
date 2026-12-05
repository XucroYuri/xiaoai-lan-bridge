"""Cloud access for stock Xiaomi speakers using MiService 3.0.1."""

import asyncio
from collections.abc import Awaitable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from getpass import getpass
import json
import logging
import os
from pathlib import Path
import stat
import tempfile
import time
from typing import Self, TypeVar

import aiohttp
from miservice import MiAccount, MiIOService, MiNAService

from .errors import BridgeError, ConfigurationError, LoginRequired, XiaomiError
from .models import Speaker, VoiceEvent


_CONVERSATION_URL = 'https://userprofile.mina.mi.com/device_profile/v2/conversation'
_TTS_ACTIONS = {'L05B': (5, 3), 'LX04': (5, 1), 'S12': (5, 1), 'S12A': (5, 1)}
_MIOT_PREFERRED = {'L05B', 'LX04'}
_LOGIN_REQUIRED = '小米会话无效或缺少服务令牌，请通过 CLI 登录。'
_REQUEST_FAILED = '小米云请求失败。'
_INVALID_RESPONSE = '小米云返回了无法识别的数据。'
_TIMEOUT = aiohttp.ClientTimeout(total=30)
_PRIVATE_REQUEST = ContextVar('xiaomi_private_request', default=False)
_T = TypeVar('_T')


class _TokenStore:
    """Persist MiService's native plaintext JSON using a private atomic replacement."""

    def __init__(self, path: Path):
        self.path = path

    async def load_token(self) -> dict | None:
        return await asyncio.to_thread(self._load)

    def _load(self) -> dict | None:
        try:
            fd = os.open(self.path, os.O_RDONLY | os.O_NONBLOCK)
            with os.fdopen(fd, encoding='utf-8') as stream:
                mode = os.fstat(fd).st_mode
                if not stat.S_ISREG(mode):
                    raise ConfigurationError('小米令牌路径须指向普通文件。')
                if stat.S_IMODE(mode) != 0o600:
                    os.fchmod(fd, 0o600)
                value = json.load(stream)
        except (FileNotFoundError, ValueError, RecursionError):
            return None
        except OSError:
            raise ConfigurationError('无法读取本地小米令牌文件。') from None
        return value if isinstance(value, dict) else None

    async def save_token(self, token: dict | None = None) -> None:
        await asyncio.to_thread(self._save, token)

    def _save(self, token: dict | None) -> None:
        try:
            if token is None:
                self.path.unlink(missing_ok=True)
                return
            self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            fd, temporary = tempfile.mkstemp(dir=self.path.parent, prefix='.xiaomi-token-')
            try:
                with os.fdopen(fd, 'w', encoding='utf-8') as stream:
                    os.fchmod(stream.fileno(), 0o600)
                    json.dump(token, stream, ensure_ascii=False)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temporary, self.path)
            except BaseException:
                Path(temporary).unlink(missing_ok=True)
                raise
        except (OSError, TypeError, ValueError):
            raise ConfigurationError('无法保存本地小米令牌文件。') from None


def _identifier(value: object) -> str:
    if isinstance(value, str) and value.isprintable() and not any(c.isspace() for c in value):
        return value
    return ''


def _decimal_or_identifier(value: object) -> str:
    # Xiaomi can serialize a numeric userId or MIoT DID as a JSON number.
    if type(value) is int and value > 0:
        return str(value)
    return _identifier(value)


def _has_service(token: dict | None, sid: str) -> bool:
    if not token or not _decimal_or_identifier(token.get('userId')):
        return False
    pair = token.get(sid)
    return (
        isinstance(pair, (list, tuple)) and len(pair) == 2
        and all(_identifier(part) for part in pair)
        and (sid != 'xiaomiio' or bool(_identifier(token.get('deviceId'))))
    )


@contextmanager
def _private_cloud_logs() -> Iterator[None]:
    # MiService logs raw account/OTP replies, and aiohttp can log malformed cookies.
    # Concurrent operations outside this call keep their normal logging behavior.
    loggers = [logging.getLogger(name) for name in ('miservice', 'aiohttp.client', 'aiohttp.internal')]
    marker = _PRIVATE_REQUEST.set(True)

    def visible(_record: logging.LogRecord) -> bool:
        return not _PRIVATE_REQUEST.get()

    for logger in loggers:
        logger.addFilter(visible)
    try:
        yield
    finally:
        for logger in loggers:
            logger.removeFilter(visible)
        _PRIVATE_REQUEST.reset(marker)


async def _read_otp(method: str) -> str:
    prompt = '小米邮箱验证码：' if method == 'Email' else '小米短信验证码：'
    return (await asyncio.to_thread(getpass, prompt)).strip()


async def _safe(operation: Awaitable[_T]) -> _T:
    """MiService can put entire response bodies into otherwise untyped exceptions."""
    try:
        with _private_cloud_logs():
            return await operation
    except BridgeError:
        raise
    except Exception:
        raise XiaomiError(_REQUEST_FAILED) from None


async def _response_json(response: aiohttp.ClientResponse, require_code: bool) -> dict:
    if response.status in (401, 403):
        raise LoginRequired(_LOGIN_REQUIRED)
    if response.status != 200:
        raise XiaomiError(_REQUEST_FAILED)
    body = await response.json(content_type=None)
    if not isinstance(body, dict):
        raise XiaomiError(_INVALID_RESPONSE)
    code = body.get('code', None if require_code else 0)
    if type(code) is int and code == 0:
        # Ubus can acknowledge cloud delivery but report a device-side failure.
        ack = body.get('data')
        if require_code and isinstance(ack, dict) and 'code' in ack:
            if type(ack['code']) is not int or ack['code'] != 0:
                raise XiaomiError(_REQUEST_FAILED)
        return body
    message = body.get('message')
    auth_error = isinstance(message, str) and any(
        word in message.lower() for word in ('auth', 'login', 'invalid token', 'token expired', 'servicetoken')
    )
    if code in (401, 403, '401', '403') or auth_error:
        raise LoginRequired(_LOGIN_REQUIRED)
    raise XiaomiError(_REQUEST_FAILED)


class _Account(MiAccount):
    """Keep the SDK service/signing APIs while retaining typed HTTP/auth failures."""

    def __init__(self, session, username, password, store, allow_login):
        self.can_login = bool(allow_login and username and password)
        super().__init__(session, username, password if self.can_login else '', token_store=store)
        self._login_lock = asyncio.Lock()
        self._rejected: set[str] = set()

    async def login(self, sid: str, *, persist: bool = True) -> bool:
        if not self.can_login:
            raise LoginRequired(_LOGIN_REQUIRED)
        previous = self.token or {}
        # OTP needs cookies across account.xiaomi.com requests. This short-lived
        # session is never used for any speaker or conversation request.
        try:
            with _private_cloud_logs():
                async with aiohttp.ClientSession(timeout=_TIMEOUT) as session:
                    auth = MiAccount(session, self.username, self.password, token_store=None, otp_callback=_read_otp)
                    if _identifier(previous.get('deviceId')):
                        auth.token = {'deviceId': previous['deviceId']}
                        if _decimal_or_identifier(previous.get('userId')) and _identifier(previous.get('passToken')):
                            auth.token.update(userId=previous['userId'], passToken=previous['passToken'])
                    success = await auth.login(sid)
        except Exception:
            raise LoginRequired(_LOGIN_REQUIRED) from None
        if not success or not _has_service(auth.token, sid):
            raise LoginRequired(_LOGIN_REQUIRED)
        token = auth.token
        if previous and _decimal_or_identifier(previous.get('userId')) != _decimal_or_identifier(token['userId']):
            raise LoginRequired('小米授权返回了不同的账号，请重新登录。')
        token = previous | token
        if persist:
            await self.token_store.save_token(token)
        self.token = token
        return True

    async def require_token(self, sid: str, rejected: str | None = None) -> dict:
        async with self._login_lock:
            if sid in self._rejected:
                raise LoginRequired(_LOGIN_REQUIRED)
            if _has_service(self.token, sid) and self.token[sid][1] != rejected:
                return self.token
            try:
                await self.login(sid)
            except LoginRequired:
                self._rejected.add(sid)
                raise
            return self.token

    async def mi_request(self, sid, url, data, headers, relogin=True, *, params=None, device_id=None) -> dict:
        # The native mi_request drops the HTTP status, logs raw responses and
        # deletes the cached token on 401. Preserve the status and bound retries.
        token = await self.require_token(sid)
        for attempt in range(2):
            cookies = {'userId': str(token['userId']), 'serviceToken': token[sid][1]}
            if device_id is not None:
                cookies['deviceId'] = device_id
            content = data(token, cookies) if callable(data) else data  # SDK signs MIoT here.
            method = 'GET' if data is None else 'POST'
            try:
                async with self.request(url, method, params=params, data=content, cookies=cookies,
                                        headers=headers, allow_redirects=False) as response:
                    return await _response_json(response, require_code=device_id is None)
            except LoginRequired:
                if attempt or not relogin or not self.can_login:
                    if self.token.get(sid) == token[sid]:
                        self._rejected.add(sid)
                    raise
            token = await self.require_token(sid, rejected=token[sid][1])
        raise LoginRequired(_LOGIN_REQUIRED)


def _matches_device(payload: dict, speaker: Speaker) -> bool:
    for scope in (payload, payload.get('device'), payload.get('deviceInfo')):
        if not isinstance(scope, dict):
            continue
        if scope is not payload and scope.get('id') not in (None, ''):
            if _decimal_or_identifier(scope['id']) not in (speaker.mina_id, speaker.miot_did):
                return False
        for key, value in scope.items():
            key = key.lower().replace('_', '')
            if key in ('deviceid', 'minaid', 'minadid', 'minadeviceid', 'speakerid'):
                expected = speaker.mina_id
            elif key in ('did', 'miotid', 'miotdid', 'miotdeviceid'):
                expected = speaker.miot_did
            else:
                continue
            if value is not None and value != '' and _decimal_or_identifier(value) != expected:
                return False
    return True


def _events(body: dict, speaker: Speaker) -> list[VoiceEvent]:
    if not _matches_device(body, speaker):
        return []
    data = body.get('data')
    if isinstance(data, str):
        try:
            data = json.loads(data)
        except (ValueError, RecursionError):
            raise XiaomiError(_INVALID_RESPONSE) from None
    if not isinstance(data, dict):
        raise XiaomiError(_INVALID_RESPONSE)
    if not _matches_device(data, speaker):
        return []
    records = data.get('records')
    if not isinstance(records, list):
        raise XiaomiError(_INVALID_RESPONSE)
    events = []
    for record in records:
        if not isinstance(record, dict) or not _matches_device(record, speaker):
            continue
        query = record.get('query')
        stamp = record.get('time')
        if isinstance(stamp, str) and stamp.isascii() and stamp.isdecimal():
            try:
                stamp = int(stamp)
            except ValueError:
                continue
        if not isinstance(query, str) or not query.strip() or type(stamp) is not int or stamp <= 0:
            continue
        request_id = record.get('requestId')
        events.append(VoiceEvent(speaker.mina_id, query, stamp, request_id if isinstance(request_id, str) else ''))
    return events


class XiaomiClient:
    def __init__(self, token_path: Path, username: str = '', password: str = '', *, allow_login: bool = False):
        self._store = _TokenStore(Path(token_path))
        self._username = username
        self._password = password if allow_login else ''
        self._allow_login = allow_login
        self._lifecycle = asyncio.Lock()
        self._session: aiohttp.ClientSession | None = None
        self._account: _Account | None = None

    async def __aenter__(self) -> Self:
        return await self.open()

    async def __aexit__(self, exc_type, exc_value, traceback) -> None:
        await self.close()

    async def open(self) -> Self:
        async with self._lifecycle:
            if self._session is not None:
                return self
            session = aiohttp.ClientSession(cookie_jar=aiohttp.DummyCookieJar(), timeout=_TIMEOUT)
            try:
                account = _Account(session, self._username, self._password, self._store, self._allow_login)
                if account.can_login:
                    # An explicit login uses the supplied account. Commit both grants
                    # together, even if an old cache happens to contain both SIDs.
                    await account.login('micoapi', persist=False)
                    await account.login('xiaomiio')
                else:
                    account.token = await self._store.load_token()
                    await account.require_token('micoapi')
                self._account = account
                self._session = session
            except BaseException:
                await session.close()
                raise
            return self

    async def close(self) -> None:
        async with self._lifecycle:
            if self._session is not None:
                await self._session.close()
                self._session = None
                self._account = None

    def _opened_account(self) -> _Account:
        if self._account is None:
            raise XiaomiError('请先打开小米云会话。')
        return self._account

    async def list_speakers(self) -> list[Speaker]:
        devices = await _safe(MiNAService(self._opened_account()).device_list())
        if not isinstance(devices, list):
            raise XiaomiError(_INVALID_RESPONSE)
        speakers = []
        for device in devices:
            if not isinstance(device, dict):
                continue
            hardware = _identifier(device.get('hardware'))
            mina_id = _identifier(device.get('deviceID'))
            raw_did = device.get('miotDID')
            miot_did = _decimal_or_identifier(raw_did)
            if hardware and mina_id and (miot_did or raw_did in (None, '')):
                name = device.get('name')
                speakers.append(Speaker(name.strip() if isinstance(name, str) and name.strip() else hardware,
                                        hardware, mina_id, miot_did))
        return speakers

    async def conversation(self, speaker: Speaker) -> list[VoiceEvent]:
        """Read the requested speaker's history and discard conflicting device IDs.

        If Xiaomi omits the device fields, only the request cookie associates the
        result with this speaker. Its origin cannot be independently confirmed.
        """
        params = {'source': 'dialogu', 'hardware': speaker.hardware,
                  'timestamp': time.time_ns() // 1_000_000, 'limit': 2}
        body = await _safe(self._opened_account().mi_request(
            'micoapi', _CONVERSATION_URL, None, {}, params=params, device_id=speaker.mina_id,
        ))
        return _events(body, speaker)

    async def speak(self, speaker: Speaker, text: str, tts_mode: str = 'auto') -> None:
        if tts_mode not in ('auto', 'mina', 'miot'):
            raise ConfigurationError('播报方式须为 auto、mina 或 miot。')
        if not isinstance(text, str) or not text.strip():
            raise ConfigurationError('播报文本不能为空。')
        account = self._opened_account()
        hardware = speaker.hardware.upper()
        action = _TTS_ACTIONS.get(hardware)
        mode = ('miot' if hardware in _MIOT_PREFERRED else 'mina') if tts_mode == 'auto' else tts_mode
        if mode == 'mina':
            accepted = await _safe(MiNAService(account).text_to_speech(speaker.mina_id, text))
            if accepted is not True:
                raise XiaomiError('MiNA 未接受播报请求。')
            return
        if action is None:
            raise ConfigurationError('该音箱型号缺少已知的 MIoT 播报动作。')
        if not speaker.miot_did:
            raise ConfigurationError('该音箱未提供 MIoT DID，无法进行 MIoT 播报。')
        code = await _safe(MiIOService(account).miot_action(speaker.miot_did, action, [text]))
        if type(code) is not int or code != 0:
            raise XiaomiError('MIoT 播报失败。')
