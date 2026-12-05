"""Loopback-only management of the household speaker bridge."""
from __future__ import annotations

import asyncio
import json
import secrets
import stat
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import ExitStack
from dataclasses import dataclass, field
from importlib.resources import files
from ipaddress import ip_address
from pathlib import Path

from aiohttp import web

from .config import BridgeConfig, SpeakerConfig, load_config, suggested_speakers
from .errors import ConfigurationError, LoginRequired
from .gateway import ChatGateway
from .models import Speaker
from .runtime import BridgeRuntime, SelectedSpeaker, select_speakers
from .xiaomi import XiaomiClient


_DEFAULT_TRIGGER = "问问人工智能"
_TEST_TEXT = "这是一条家庭助手试播。听到后，请在管理页确认。"
_TEST_INTERVAL = 10.0
_BODY_LIMIT = 1024
_LOGIN_MESSAGE = "请在本机终端运行 xiaoai-lan login，登录后刷新设备。"
_CONFIG_MESSAGE = "请在本机终端用 xiaoai-lan init 准备配置，核对后刷新设备。"
_CHECK_MESSAGE = "请刷新设备，并在想启用的音箱旁试播一次。"
_BINDING_MESSAGE = "未能唯一匹配所选音箱，请核对本机配置和账号内的设备，再刷新。"
_RUNTIME_MESSAGE = "语音助手已停止。请检查本机网关和小米连接，再刷新重试。"
_FORBIDDEN = "请求未通过本机安全校验，请从本机管理页重试。"
_DEMO_SPEAKERS = (("客厅音箱", "S12"), ("书房音箱", "L05B"), ("卧室音箱", "LX04"))
_ASSETS = {
    "/": ("index.html", "text/html"),
    "/app.js": ("app.js", "text/javascript"),
    "/style.css": ("style.css", "text/css"),
}
_HEADERS = {
    "Cache-Control": "no-store",
    "Content-Security-Policy": "default-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Cross-Origin-Resource-Policy": "same-origin",
}


class _ActionError(Exception):
    """A panel-authored, safe explanation for the person who clicked."""

    def __init__(self, text: str, status: int = 409):
        super().__init__(text)
        self.status = status


@dataclass
class _Device:
    selected: SelectedSpeaker
    id: str = field(default_factory=lambda: secrets.token_urlsafe(16))
    tested: bool = False
    verified: bool = False
    quiet: bool = False


def _binding(item: SelectedSpeaker) -> tuple[SpeakerConfig, str, str, str]:
    speaker = item.speaker
    return item.config, speaker.hardware, speaker.mina_id, speaker.miot_did


def _session_revision(path: Path) -> tuple[int, ...]:
    # MiService replaces grants atomically. Include ctime for in-place changes,
    # even when a replacement has the same length and modification timestamp.
    try:
        info = path.stat(follow_symlinks=False)
    except FileNotFoundError:
        raise LoginRequired from None
    except OSError:
        raise ConfigurationError from None
    if not stat.S_ISREG(info.st_mode):
        raise ConfigurationError
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


class _Panel:
    def __init__(self, config_path: Path, demo: bool):
        self.path = config_path
        self.demo = demo
        self.csrf = secrets.token_urlsafe(32)
        self.lock = asyncio.Lock()
        self.config: BridgeConfig | None = None
        self.client: XiaomiClient | None = None
        self.revision: tuple[int, ...] | None = None
        self.devices: dict[str, _Device] = {}
        self.recent_tests: dict[tuple[str, str], float] = {}
        self.private_values: set[str] = set()
        self.task: asyncio.Task[None] | None = None
        self.runtime: BridgeRuntime | None = None
        self.phase = "ready" if demo else "needs_config"
        self.message = ""
        if demo:
            for name, hardware in _DEMO_SPEAKERS:
                speaker = Speaker(name, hardware, f"demo-{hardware}", "")
                device = _Device(SelectedSpeaker(speaker, SpeakerConfig(name, hardware)))
                self.devices[device.id] = device

    def _label(self, value: str, fallback: str) -> str:
        if not value.isprintable() or len(value) > 100 or any(v in value for v in self.private_values):
            return fallback
        return value

    def _state(self) -> dict:
        devices = []
        for index, device in enumerate(self.devices.values(), 1):
            item = device.selected
            devices.append({
                "id": device.id, "name": self._label(item.config.name, f"音箱 {index}"),
                "hardware": self._label(item.speaker.hardware, ""),
                "tested": device.tested, "verified": device.verified, "quiet": device.quiet,
            })
        state = {"mode": "demo" if self.demo else "live", "phase": self.phase, "devices": devices,
                 "trigger": self._label(self.config.trigger, "") if self.config else _DEFAULT_TRIGGER}
        if self.message:
            state["message"] = self.message
        return state

    async def _stop_task(self) -> None:
        task, self.task = self.task, None
        self.runtime = None
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def _disconnect(self) -> None:
        await self._stop_task()
        self.devices.clear()
        self.revision = None
        if self.client is not None:
            client, self.client = self.client, None
            await client.close()

    async def _reap_task(self) -> None:
        if self.task is None or not self.task.done():
            return
        task, self.task = self.task, None
        failure = None if task.cancelled() else task.exception()
        await self._disconnect()
        if isinstance(failure, LoginRequired):
            self.phase, self.message = "needs_login", _LOGIN_MESSAGE
        else:
            self.phase, self.message = "error", _RUNTIME_MESSAGE

    async def _fail(self, error: Exception) -> int:
        await self._disconnect()
        if isinstance(error, LoginRequired):
            self.phase, self.message = "needs_login", _LOGIN_MESSAGE
            return 409
        if isinstance(error, ConfigurationError):
            self.phase, self.message = "needs_config", _CONFIG_MESSAGE
            return 409
        self.phase, self.message = "error", "无法完成连接，请核对设备和网络后刷新。"
        return 503

    async def state(self) -> dict:
        async with self.lock:
            await self._reap_task()
            if self.client is not None:
                try:
                    await self._sync_local()
                except Exception as exc:
                    await self._fail(exc)
            return self._state()

    async def close(self) -> None:
        async with self.lock:
            await self._disconnect()

    async def _sync_local(self) -> None:
        config = await asyncio.to_thread(load_config, self.path, require_speakers=False, require_gateway=False)
        changed = config != self.config
        self.config = config
        if changed:
            self.private_values = {value for item in config.speakers for value in (item.mina_id, item.miot_did) if value}
            if config.gateway_api_key:
                self.private_values.add(config.gateway_api_key)
        revision = _session_revision(config.token_path)
        if self.client is not None and self.revision == revision and not changed:
            return
        await self._disconnect()
        # open() checks the local service grant, with interactive login disabled.
        # A first open can tighten an existing token's mode. Reopen if the file
        # changed while opening, so the retained session matches the revision.
        for _ in range(2):
            client = XiaomiClient(config.token_path)
            await client.open()
            try:
                current = _session_revision(config.token_path)
                if revision == current:
                    self.client, self.revision = client, current
                    self.phase, self.message = "needs_check", _CHECK_MESSAGE
                    return
                revision = current
            finally:
                if self.client is not client:
                    await client.close()
        raise LoginRequired

    async def _check_local(self) -> None:
        """Revalidate settings after cloud I/O before using its result."""
        previous = (self.config, self.revision)
        await self._sync_local()
        if previous != (self.config, self.revision):
            raise _ActionError("本机设置或会话已更新，请刷新并重新试播。")

    async def _discover(self) -> None:
        assert self.config is not None and self.client is not None
        discovered = await self.client.list_speakers()
        await self._check_local()
        self.private_values.update(v for d in discovered for v in (d.mina_id, d.miot_did) if v)
        configured = self.config.speakers or suggested_speakers(d.hardware for d in discovered)
        try:
            selected = select_speakers(configured, discovered)
        except ConfigurationError:
            selected = []
        if not selected:
            await self._stop_task()
            self.devices.clear()
            self.phase, self.message = "needs_check", _BINDING_MESSAGE
            raise _ActionError(self.message)
        previous = {_binding(d.selected): d for d in self.devices.values()}
        if self.task is not None and previous.keys() != {_binding(item) for item in selected}:
            await self._stop_task()
            self.phase = "paused"
        devices = [previous.get(_binding(item)) or _Device(item) for item in selected]
        self.devices = {d.id: d for d in devices}
        if self.phase not in {"running", "paused"}:
            self.phase = "ready"
        self.message = ""

    def _device(self, device_id: str | None) -> _Device:
        if device_id not in self.devices:
            raise _ActionError("设备选择已失效，请刷新并重新选择音箱。")
        return self.devices[device_id]

    async def _test(self, device: _Device, requested_at: float) -> str:
        if not self.demo:
            await self._check_local()
            if self.devices.get(device.id) is not device:
                raise _ActionError("音箱已变更，请重新检查连接。")
        item = device.selected
        target = (item.speaker.mina_id, item.speaker.miot_did)
        if requested_at - self.recent_tests.get(target, float("-inf")) < _TEST_INTERVAL:
            if device.tested:
                return "刚刚已试播这台音箱，请核对听到的位置。"
            raise _ActionError("刚刚已尝试试播，请稍候再试。", 429)
        if not self.demo and any(requested_at - stamp < _TEST_INTERVAL for stamp in self.recent_tests.values()):
            raise _ActionError("请等上一台音箱试播结束，十秒后再试。", 429)
        # Only the latest outstanding test can be acknowledged. Keep rooms
        # the owner already confirmed, unless this is a new test of that room.
        for other in self.devices.values():
            if not other.verified:
                other.tested = False
        device.verified = device.tested = False
        try:
            if not self.demo:
                assert self.client is not None
                await self.client.speak(item.speaker, _TEST_TEXT, item.config.tts_mode)
        except LoginRequired:
            raise
        except Exception:
            raise _ActionError("本次试播未获确认，请核对设备后稍候重试。", 502) from None
        finally:
            # A lost acknowledgement or a fresh UI ID must not replay the TTS.
            now = time.monotonic()
            self.recent_tests = {key: stamp for key, stamp in self.recent_tests.items() if now - stamp < _TEST_INTERVAL}
            self.recent_tests[target] = now
        if not self.demo:
            await self._check_local()
        device.tested = True
        if self.demo:
            return "已模拟这台音箱试播，可以点击确认体验下一步。"
        return "已发送试播，请只在听到选中的音箱播报后确认。"

    async def _start(self) -> str:
        selected = [d.selected for d in self.devices.values() if d.verified]
        if not selected:
            raise _ActionError("请先在至少一台音箱上试播并确认。")
        if not self.demo:
            await self._launch(selected)
        self.phase, self.message = "running", ""
        return "已为确认过的音箱启动语音助手。"

    async def _launch(self, selected: list[SelectedSpeaker]) -> None:
        from .instance import exclusive_voice
        from .routing import resolve_voice_gateway

        assert self.config is not None and self.client is not None
        config = self.config
        with ExitStack() as resources:
            try:
                resources.enter_context(exclusive_voice(config.token_path))
            except (ConfigurationError, OSError):
                self.phase, self.message = "error", "无法独占语音任务。请先暂停已有任务，并检查本机授权目录。"
                raise _ActionError(self.message) from None
            try:
                model = await resolve_voice_gateway(config)
                gateway = ChatGateway(
                    config.gateway_base_url, model, api_key=config.gateway_api_key,
                    timeout_seconds=config.gateway_timeout, system_prompt=config.system_prompt,
                    max_reply_chars=config.max_reply_chars, history_turns=config.history_turns,
                )
            except Exception:
                self.phase, self.message = "error", "语音网关尚未就绪，请核对本机网关设置后重试。"
                raise _ActionError(self.message, 503) from None
            await self._check_local()
            runtime = BridgeRuntime(config, selected, self.client, gateway)
            for device in self.devices.values():
                if device.verified and device.quiet:
                    runtime.set_quiet(device.selected.speaker.mina_id, True)
            self.runtime = runtime

            async def run() -> None:
                async with gateway:
                    await runtime.run()

            self.task = asyncio.create_task(run(), name="home-panel-bridge")
            # A cancellation can arrive before run() ever enters its body.
            lease = resources.pop_all()
            self.task.add_done_callback(lambda _: lease.close())

    async def _act(self, action: str, device_id: str | None, requested_at: float) -> str:
        if action == "pause":
            if self.phase == "running":
                await self._stop_task()
                self.phase, self.message = "paused", ""
            return "语音助手已暂停。" if self.phase == "paused" else "语音助手尚未运行。"
        if not self.demo:
            await self._sync_local()
        if action == "setup":
            return ""
        if action in {"quiet", "resume_room"}:
            device = self._device(device_id)
            if self.phase != "running" or not device.verified:
                raise _ActionError("请先确认音箱并开启问答。")
            quiet = action == "quiet"
            if self.runtime is not None:
                self.runtime.set_quiet(device.selected.speaker.mina_id, quiet)
            device.quiet = quiet
            return "这台音箱已暂停问答。" if quiet else "这台音箱已恢复，只接收新问题。"
        if action == "reject":
            device = self._device(device_id)
            if self.phase == "running":
                raise _ActionError("请先暂停问答，再重新核对音箱。")
            device.verified = device.tested = device.quiet = False
            return "这台音箱已排除。请核对房间后重新试播。"
        if action == "refresh":
            if not self.demo:
                await self._discover()
            return "已刷新设备。"
        if action == "start" and self.phase == "running":
            return "语音助手已在运行。"
        if action in {"test", "confirm"}:
            device = self._device(device_id)  # Reject unknown IDs before contacting Xiaomi.
            if action == "confirm" and device.verified:
                return "已确认这台音箱。"
        elif not any(d.verified for d in self.devices.values()):
            raise _ActionError("请先在至少一台音箱上试播并确认。")
        if self.phase == "running":
            raise _ActionError("请先暂停语音助手，再核对音箱。")
        if not self.demo:
            await self._discover()  # Recheck the exact account binding before TTS or starting a runtime.
        if action == "start":
            return await self._start()
        device = self._device(device_id)
        if action == "test":
            return await self._test(device, requested_at)
        if not device.tested:
            raise _ActionError("请先试播这台音箱，听到后再确认。")
        device.verified = True
        self.phase, self.message = "ready", ""
        return "已确认这台音箱。"

    async def act(self, action: str, device_id: str | None = None) -> tuple[dict, int]:
        requested_at = time.monotonic()
        async with self.lock:
            await self._reap_task()
            status = 200
            try:
                text = await self._act(action, device_id, requested_at)
            except _ActionError as exc:
                text, status = str(exc), exc.status
            except Exception as exc:
                status = await self._fail(exc)
                text = self.message
            await self._reap_task()
            return {"state": self._state(), "status": text}, status


_PANEL = web.AppKey("home_panel", _Panel)


def _origin(request: web.Request) -> str | None:
    if any(key.lower() == "forwarded" or key.lower().startswith("x-forwarded") for key in request.headers):
        return None
    local = request.get_extra_info("sockname")
    peer = request.get_extra_info("peername")
    if not local or local[0] != "127.0.0.1" or not peer or not ip_address(peer[0]).is_loopback:
        return None
    hosts = request.headers.getall("Host", [])
    if len(hosts) != 1:
        return None
    scheme = "https" if request.get_extra_info("ssl_object") is not None else "http"
    port = local[1]
    default_port = 443 if scheme == "https" else 80
    host = hosts[0].lower()
    for name in ("127.0.0.1", "localhost"):
        if host == f"{name}:{port}" or (port == default_port and host == name):
            return f"{scheme}://{name}" if port == default_port else f"{scheme}://{name}:{port}"
    return None


@web.middleware
async def _local_only(request: web.Request, handler: Callable[[web.Request], Awaitable[web.Response]]) -> web.Response:
    origin = _origin(request)
    allowed = origin is not None
    if allowed and request.method == "POST":
        tokens = request.headers.getall("X-Home-Action", [])
        allowed = (request.headers.getall("Origin", []) == [origin] and len(tokens) == 1
                   and tokens[0].isascii() and secrets.compare_digest(tokens[0], request.app[_PANEL].csrf))
    if not allowed:
        response = web.json_response({"status": _FORBIDDEN}, status=403)
    else:
        try:
            response = await handler(request)
        except web.HTTPException as exc:
            response = web.json_response({"status": "请求的路径或方法不可用。"}, status=exc.status)
        except Exception:
            response = web.json_response({"status": "本机管理页暂时不可用。"}, status=500)
    response.headers.update(_HEADERS)
    return response


async def _asset(request: web.Request) -> web.Response:
    name, content_type = _ASSETS[request.path]
    resource = files("xiaoai_lan_bridge").joinpath("web", name)
    text = resource.read_text(encoding="utf-8")
    if name == "index.html":
        if text.count("{{CSRF_TOKEN}}") != 1:
            raise ValueError("invalid panel template")
        text = text.replace("{{CSRF_TOKEN}}", request.app[_PANEL].csrf)
    return web.Response(text=text, content_type=content_type)


async def _get_state(request: web.Request) -> web.Response:
    return web.json_response(await request.app[_PANEL].state())


async def _action(request: web.Request) -> web.Response:
    panel = request.app[_PANEL]
    try:
        if request.content_type != "application/json" or request.headers.get("Content-Encoding", "identity") != "identity":
            raise _ActionError("请使用 JSON 提交操作。", 415)
        if request.content_length is not None and request.content_length > _BODY_LIMIT:
            raise _ActionError("请求内容过长。", 413)
        try:
            data = json.loads((await request.read()).decode("utf-8"))
        except web.HTTPRequestEntityTooLarge:
            raise _ActionError("请求内容过长。", 413) from None
        except (ValueError, RecursionError):
            raise _ActionError("请求内容无法识别。", 400) from None
        if not isinstance(data, dict) or data.keys() - {"action", "device"}:
            raise _ActionError("请求字段无效。", 400)
        action = data.get("action")
        if not isinstance(action, str) or action not in {"refresh", "test", "confirm", "start", "pause", "quiet", "resume_room", "reject"}:
            raise _ActionError("未知的管理操作。", 400)
        device = data.get("device")
        if ("device" in data or action in {"test", "confirm"}) and (not isinstance(device, str) or not device):
            raise _ActionError("请选择一台音箱。", 400)
    except _ActionError as exc:
        return web.json_response({"state": await panel.state(), "status": str(exc)}, status=exc.status)
    result, status = await panel.act(action, device)
    return web.json_response(result, status=status)


def create_app(config_path: Path, *, demo: bool = False) -> web.Application:
    """Create an application synchronously. Startup only examines local settings and the cached grant."""
    app = web.Application(middlewares=[_local_only], client_max_size=_BODY_LIMIT,
                          handler_args={"auto_decompress": False})
    panel = _Panel(config_path, demo)
    app[_PANEL] = panel

    async def lifecycle(_app: web.Application) -> AsyncIterator[None]:
        try:
            await panel.act("setup")
            yield
        finally:
            await panel.close()

    app.cleanup_ctx.append(lifecycle)
    for path in _ASSETS:
        app.router.add_get(path, _asset)
    app.router.add_get("/api/state", _get_state)
    app.router.add_post("/api/action", _action)
    return app


async def serve_panel(config_path: Path, *, port: int, demo: bool) -> None:
    """Serve until cancelled by the CLI, closing the bridge and its clients on exit."""
    runner = web.AppRunner(create_app(config_path, demo=demo), access_log=None)
    try:
        await runner.setup()
        await web.TCPSite(runner, "127.0.0.1", port).start()
        await asyncio.Event().wait()
    finally:
        await runner.cleanup()
