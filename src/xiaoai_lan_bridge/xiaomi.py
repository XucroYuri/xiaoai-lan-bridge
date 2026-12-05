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
import re
import secrets
import stat
import time
from typing import Self, TypeVar
import zlib

import aiohttp
from miservice import MiAccount, MiIOService, MiNAService

from .errors import BridgeError, ConfigurationError, LoginRequired, XiaomiError
from .models import Speaker, VoiceEvent
from .passport import InteractiveAccount, PassportFlow


_CONVERSATION_URL = 'https://userprofile.mina.mi.com/device_profile/v2/conversation'
_TTS_ACTIONS = {'L05B': (5, 3), 'LX04': (5, 1), 'S12': (5, 1), 'S12A': (5, 1)}
_MIOT_PREFERRED = {'L05B', 'LX04'}
_LOGIN_REQUIRED = '小米会话无效或缺少服务令牌，请通过 CLI 登录。'
_REQUEST_FAILED = '小米云请求失败。'
_INVALID_RESPONSE = '小米云返回了无法识别的数据。'
_DEVICE_CONFLICT = '小米云会话的设备信息与请求不符。'
_TIMEOUT = aiohttp.ClientTimeout(total=30)
_MAX_RESPONSE_BYTES = 1024 * 1024
_MAX_RECORDS = 64
_MAX_REQUEST_ID = 256
_SURROGATE = re.compile(r'[\ud800-\udfff]')
_AUTH_MESSAGE = re.compile(
    r'auth(?:entication)? failed(?=$|[,.:])|(?:login required|not logged in|session expired|'
    r'(?:invalid|expired) (?:service ?)?token|(?:service ?)?token (?:invalid|expired))\b', re.I,
)
_SERVICES = ('micoapi', 'xiaomiio')
_PRIVATE_REQUEST = ContextVar('xiaomi_private_request', default=False)
_T = TypeVar('_T')


def _service_cache(token: dict) -> dict:
    return {key: token[key] for key in ('userId', 'deviceId', *_SERVICES) if key in token}


class _TokenStore:
    """Store plaintext JSON under trusted ancestors, with the final directory pinned for I/O."""

    def __init__(self, path: Path):
        self.path = path

    @contextmanager
    def _directory(self) -> Iterator[int]:
        fd = os.open(self.path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            info = os.fstat(fd)
            if info.st_uid not in (0, os.geteuid()) or info.st_mode & 0o022:
                raise ConfigurationError('小米令牌目录须由本用户或系统拥有，且仅所有者可写。')
            yield fd
        finally:
            os.close(fd)

    @staticmethod
    def _check_file(info: os.stat_result) -> None:
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid() or info.st_nlink != 1:
            raise ConfigurationError('小米令牌须为本用户拥有的单链接普通文件。')

    async def load_token(self) -> dict | None:
        return await asyncio.to_thread(self._load)

    def _load(self) -> dict | None:
        try:
            with self._directory() as directory:
                fd = os.open(self.path.name, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW, dir_fd=directory)
                with os.fdopen(fd, encoding='utf-8') as stream:
                    info = os.fstat(fd)
                    self._check_file(info)
                    if stat.S_IMODE(info.st_mode) != 0o600:
                        os.fchmod(fd, 0o600)
                    value = json.load(stream)
        except (FileNotFoundError, ValueError, RecursionError):
            return None
        except OSError:
            raise ConfigurationError('无法读取本地小米令牌文件。') from None
        return _service_cache(value) if isinstance(value, dict) else None

    async def save_token(self, token: dict | None = None) -> None:
        await asyncio.to_thread(self._save, token)

    def _save(self, token: dict | None) -> None:
        name = self.path.name
        try:
            if token is not None:
                self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            with self._directory() as directory:
                try:
                    existing = os.stat(name, dir_fd=directory, follow_symlinks=False)
                except FileNotFoundError:
                    pass
                else:
                    self._check_file(existing)
                if token is None:
                    os.unlink(name, dir_fd=directory)
                    return
                temporary = '.xiaomi-token-' + secrets.token_hex(16)
                fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=directory)
                try:
                    with os.fdopen(fd, 'w', encoding='utf-8') as stream:
                        os.fchmod(fd, 0o600)
                        json.dump(_service_cache(token), stream, ensure_ascii=False)
                        stream.flush()
                        os.fsync(fd)
                    os.replace(temporary, name, src_dir_fd=directory, dst_dir_fd=directory)
                except BaseException:
                    os.unlink(temporary, dir_fd=directory)
                    raise
        except (OSError, TypeError, ValueError) as exc:
            if token is None and isinstance(exc, FileNotFoundError):
                return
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


async def _read_json_body(response: aiohttp.ClientResponse) -> object:
    encoding = response.headers.get('Content-Encoding', 'identity').strip().lower()
    if encoding not in ('identity', 'gzip', 'deflate'):
        raise XiaomiError(_INVALID_RESPONSE)
    # Bound the decoder's output itself, including on older supported aiohttp releases.
    wbits = zlib.MAX_WBITS + (16 if encoding == 'gzip' else 0)
    decoder = zlib.decompressobj(wbits) if encoding != 'identity' else None
    raw = bytearray()
    received = 0
    try:
        async for chunk in response.content.iter_chunked(16 * 1024):
            received += len(chunk)
            if received > 2 * _MAX_RESPONSE_BYTES:
                raise XiaomiError(_INVALID_RESPONSE)
            if decoder:
                chunk = decoder.decompress(chunk, _MAX_RESPONSE_BYTES + 1 - len(raw))
            if len(raw) + len(chunk) > _MAX_RESPONSE_BYTES:
                raise XiaomiError(_INVALID_RESPONSE)
            raw.extend(chunk)
        if decoder and (not decoder.eof or decoder.unused_data):
            raise XiaomiError(_INVALID_RESPONSE)
        return json.loads(raw)
    except (ValueError, RecursionError, zlib.error):
        raise XiaomiError(_INVALID_RESPONSE) from None


async def _response_json(response: aiohttp.ClientResponse, require_code: bool) -> dict:
    if response.status == 401:
        raise LoginRequired(_LOGIN_REQUIRED)
    if response.status != 200:
        raise XiaomiError(_REQUEST_FAILED)
    body = await _read_json_body(response)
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
    if code in (401, '401'):
        raise LoginRequired(_LOGIN_REQUIRED)
    message = body.get('message')
    if code not in (403, '403') and isinstance(message, str) and _AUTH_MESSAGE.match(message.strip()):
        raise LoginRequired(_LOGIN_REQUIRED)
    raise XiaomiError(_REQUEST_FAILED)


class _Account(MiAccount):
    """Keep the SDK service/signing APIs while retaining typed HTTP/auth failures."""

    def __init__(self, session, username, password, store, allow_login):
        self.can_login = bool(allow_login and username and password)
        super().__init__(session, username, password if self.can_login else '', token_store=store)
        self._login_lock = asyncio.Lock()
        self._rejected: set[str] = set()

    async def login(self, sid: str, *other_sids: str) -> bool:
        if not self.can_login:
            raise LoginRequired(_LOGIN_REQUIRED)
        token = (self.token or {}).copy()
        # Both grants share the SDK's in-memory passToken and OTP cookies.
        with _private_cloud_logs():
            flow = PassportFlow()
            async with aiohttp.ClientSession(timeout=_TIMEOUT, trace_configs=[flow.trace()]) as session:
                auth = InteractiveAccount(session, self.username, self.password, token_store=None, otp_callback=_read_otp)
                auth.flow = flow
                if 'deviceId' in token:
                    auth.token = {'deviceId': token['deviceId']}
                for service in (sid, *other_sids):
                    flow.stage, flow.hint = '连接小米账号服务', ''
                    try:
                        granted = await auth.login(service)
                    except Exception:
                        raise flow.diagnostic(service) from None
                    if not granted or not _has_service(auth.token, service):
                        raise flow.diagnostic(service)
                    device_id = _identifier(auth.token.get('deviceId'))
                    if not device_id:
                        raise flow.diagnostic(service)
                    user = auth.token['userId']
                    if 'userId' in token and _decimal_or_identifier(token['userId']) != _decimal_or_identifier(user):
                        raise LoginRequired('小米授权返回了不同的账号，请重新登录。')
                    token.update(userId=user, deviceId=device_id)
                    token[service] = auth.token[service]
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


def _matches_device(payload: dict, speaker: Speaker, *, require_id: bool = False) -> bool:
    """Check every populated identity field in this object and its device descriptors."""
    matched_id = False
    scopes = [payload]
    while scopes:
        scope = scopes.pop()
        for key, value in scope.items():
            key = key.lower().replace('_', '')
            if key in ('device', 'deviceinfo') and isinstance(value, dict):
                scopes.append(value)
                continue
            if value is None or value == '':
                continue
            if key == 'hardware':
                actual = _identifier(value)
                if not actual or actual.upper() != speaker.hardware.upper():
                    return False
                continue
            if key in ('deviceid', 'minaid', 'minadid', 'minadeviceid', 'speakerid'):
                expected = (speaker.mina_id,)
            elif key in ('did', 'miotid', 'miotdid', 'miotdeviceid'):
                expected = (speaker.miot_did,)
            elif key == 'id' and scope is not payload:
                # A bare id belongs to the device only inside a device descriptor.
                expected = (speaker.mina_id, speaker.miot_did)
            else:
                continue
            actual = _decimal_or_identifier(value)
            if not actual or actual not in expected:
                return False
            matched_id = True
    return matched_id or not require_id


def _events(body: dict, speaker: Speaker) -> list[VoiceEvent]:
    if not _matches_device(body, speaker):
        raise XiaomiError(_DEVICE_CONFLICT)
    data = body.get('data')
    if isinstance(data, str):
        try:
            data = json.loads(data)
        except (ValueError, RecursionError):
            raise XiaomiError(_INVALID_RESPONSE) from None
    if not isinstance(data, dict):
        raise XiaomiError(_INVALID_RESPONSE)
    if not _matches_device(data, speaker):
        raise XiaomiError(_DEVICE_CONFLICT)
    records = data.get('records')
    if not isinstance(records, list) or len(records) > _MAX_RECORDS:
        raise XiaomiError(_INVALID_RESPONSE)
    # A mixed page needs a matching device ID on each usable row.
    rows = [record for record in records if isinstance(record, dict)]
    has_conflict = any(not _matches_device(row, speaker) for row in rows)
    events = []
    for row in rows:
        if has_conflict and not _matches_device(row, speaker, require_id=True):
            continue
        event = _voice_event(row, speaker)
        if event is not None:
            events.append(event)
    if has_conflict and not events:
        raise XiaomiError(_DEVICE_CONFLICT)
    return events


def _voice_event(record: dict, speaker: Speaker) -> VoiceEvent | None:
    query = record.get('query')
    stamp = record.get('time')
    if isinstance(stamp, str) and len(stamp) <= 20 and stamp.isascii() and stamp.isdecimal():
        stamp = int(stamp)
    if type(stamp) is not int or not 0 < stamp < (1 << 63) or not isinstance(query, str):
        return None
    query = ' '.join(query.split())
    if not query or _SURROGATE.search(query):
        return None
    request_id = record.get('requestId')
    request_id = request_id.strip() if isinstance(request_id, str) else ''
    request_id = _identifier(request_id) if len(request_id) <= _MAX_REQUEST_ID else ''
    return VoiceEvent(speaker.mina_id, query, stamp, request_id)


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
            session = aiohttp.ClientSession(cookie_jar=aiohttp.DummyCookieJar(), timeout=_TIMEOUT,
                                            auto_decompress=False, headers={'Accept-Encoding': 'gzip, deflate'})
            try:
                account = _Account(session, self._username, self._password, self._store, self._allow_login)
                if self._allow_login:
                    await account.login(*_SERVICES)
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
        """Read history for a speaker selected with unique hardware in the account.

        Older responses omit device fields. For these the caller relies on complete
        discovery and Xiaomi honoring this request's hardware and deviceId cookie.
        This cannot independently establish the origin of an unmarked record. A
        page with conflicts requires a matching device ID on each usable record.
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
