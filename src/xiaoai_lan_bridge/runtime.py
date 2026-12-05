"""Fail-closed event routing for multiple original-firmware speakers."""
from __future__ import annotations

import asyncio
import hashlib
import logging
import time
import unicodedata
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable

from .config import BridgeConfig, SpeakerConfig
from .errors import BridgeError, ConfigurationError, LoginRequired
from .models import Speaker, VoiceEvent

_LOG = logging.getLogger(__name__)
_SEPARATORS = " \t,。!?:、"
_CANCEL_PHRASES = {"取消回答", "不用回答了"}


def _identity(event: VoiceEvent) -> bytes:
    if event.request_id:
        key = f"request\0{event.request_id}"
    else:
        key = f"utterance\0{event.timestamp_ms}\0{event.text}"
    return hashlib.sha256(key.encode("utf-8", "surrogatepass")).digest()


@dataclass
class _DeviceState:
    timestamp_ms: int
    generation: int = 0
    quiet: bool = False
    # None at the watermark means distinct records tied and neither may speak.
    identity: bytes | None = None
    # Cloud IDs can recur with revised text or timestamps. Keep only their digests.
    seen_ids: OrderedDict[bytes, float] = field(default_factory=OrderedDict, repr=False)
    pending: tuple[VoiceEvent, str] | None = field(default=None, repr=False)
    active: asyncio.Task[None] | None = field(default=None, repr=False)


@dataclass(frozen=True)
class SelectedSpeaker:
    speaker: Speaker
    config: SpeakerConfig


def select_speakers(configured: tuple[SpeakerConfig, ...], discovered: list[Speaker]) -> list[SelectedSpeaker]:
    """Match account devices and reject ambiguous cloud conversation routes."""
    ids = [device.mina_id for device in discovered]
    if len(set(ids)) != len(ids):
        raise ConfigurationError("小米设备列表包含重复 deviceID，无法安全选择音箱。")
    selected = []
    bound_ids: set[str] = set()
    for item in configured:
        hardware = item.hardware.upper()
        candidates = {hardware}
        if hardware == "MDZ-25-DA":
            candidates.update({"S12", "S12A"})
        matches = [
            device for device in discovered
            if device.hardware.upper() in candidates
            and (not item.mina_id or device.mina_id == item.mina_id)
            and (not item.miot_did or device.miot_did == item.miot_did)
        ]
        if len(matches) != 1:
            raise ConfigurationError(f"未能唯一匹配音箱「{item.name}」，请用 devices 核对型号和 ID。")
        device = matches[0]
        if sum(d.hardware.upper() == device.hardware.upper() for d in discovered) != 1:
            raise ConfigurationError(f"音箱「{item.name}」存在同型号设备，对话来源无法可靠区分。")
        if device.miot_did and sum(d.miot_did == device.miot_did for d in discovered) != 1:
            raise ConfigurationError(f"音箱「{item.name}」的 MIoT DID 与其他设备重复。")
        if device.mina_id in bound_ids:
            raise ConfigurationError(f"音箱「{item.name}」与其他配置指向同一台设备。")
        bound_ids.add(device.mina_id)
        selected.append(SelectedSpeaker(device, item))
    return selected


class BridgeRuntime:
    def __init__(
        self,
        config: BridgeConfig,
        selected: list[SelectedSpeaker],
        xiaomi: Any,
        gateway: Any,
        *,
        dry_run: bool = False,
        clock: Callable[[], float] = time.time,
    ):
        self.config = config
        self.selected = selected
        self.xiaomi = xiaomi
        self.gateway = gateway
        self.dry_run = dry_run
        self.clock = clock
        self.started_ms = int(clock() * 1000)
        self._devices = {s.speaker.mina_id: _DeviceState(self.started_ms) for s in selected}
        self._healthy: dict[str, bool] = {s.speaker.mina_id: False for s in selected}
        self._poll_failures: dict[str, int] = {}
        self._retry_at: dict[str, float] = {}
        self._queues: dict[str, asyncio.Queue[tuple[VoiceEvent, str]]] = {
            s.speaker.mina_id: asyncio.Queue(maxsize=1) for s in selected
        }
        self._device_locks = {item.speaker.mina_id: asyncio.Lock() for item in selected}
        self._gateway_lock = asyncio.Lock()

    def _invalidate(self, device_id: str) -> bool:
        """Advance the generation and withdraw queued or running work in this room."""
        state = self._devices[device_id]
        state.generation += 1
        active = state.active
        had_work = state.pending is not None or (active is not None and not active.done())
        state.pending = None
        state.active = None
        queue = self._queues[device_id]
        if not queue.empty():
            queue.get_nowait()
            queue.task_done()
        # A pre-TTS refresh can discover its own replacement. It will check the
        # generation before sending, without cancelling itself or its worker.
        if active is not None and not active.done() and active is not asyncio.current_task():
            active.cancel()
        return had_work

    def set_quiet(self, device_id: str, quiet: bool) -> None:
        state = self._devices[device_id]
        if state.quiet != quiet:
            self._invalidate(device_id)
            state.quiet = quiet
            state.timestamp_ms = max(state.timestamp_ms, int(self.clock() * 1000))
            state.identity = None
            self._healthy[device_id] = False

    def accept(self, selected: SelectedSpeaker, event: VoiceEvent) -> bool:
        """Return whether a question was taken or an explicit cancel withdrew one."""
        device_id = selected.speaker.mina_id
        if event.speaker_id != device_id or not isinstance(event.timestamp_ms, int) or not isinstance(event.text, str):
            return False
        now_ms = int(self.clock() * 1000)
        if event.timestamp_ms <= self.started_ms or event.timestamp_ms > now_ms + 10_000:
            return False
        if now_ms - event.timestamp_ms > self.config.event_max_age * 1000:
            return False
        state = self._devices[device_id]
        if state.quiet:
            return False
        identity = _identity(event)
        if event.request_id:
            # Keep hashes only through the freshness window, including clock skew.
            now = time.monotonic()
            while state.seen_ids and next(iter(state.seen_ids.values())) <= now:
                state.seen_ids.popitem(last=False)
            if identity in state.seen_ids:
                return False
            if len(state.seen_ids) >= 4096:
                self._invalidate(device_id)
                return False
            state.seen_ids[identity] = now + self.config.event_max_age + 10
        if event.timestamp_ms < state.timestamp_ms:
            return False
        if event.timestamp_ms == state.timestamp_ms:
            if state.identity is not None and state.identity != identity:
                state.identity = None
                self._invalidate(device_id)
            return False

        had_work = self._invalidate(device_id)
        state.timestamp_ms = event.timestamp_ms
        state.identity = identity
        text = unicodedata.normalize("NFKC", event.text).strip()
        if text.startswith("小爱同学"):
            text = text.removeprefix("小爱同学").lstrip(_SEPARATORS)
        trigger = unicodedata.normalize("NFKC", self.config.trigger)
        tail = text[len(trigger):]
        triggered = text[:len(trigger)].casefold() == trigger.casefold()
        if trigger[-1].isascii() and trigger[-1].isalnum() and tail[:1].isascii() and tail[:1].isalnum():
            triggered = False
        question = tail.lstrip(_SEPARATORS).strip() if triggered else text
        if (
            text.rstrip(_SEPARATORS + ".") in _CANCEL_PHRASES
            or question.rstrip(_SEPARATORS + ".") in _CANCEL_PHRASES
        ):
            if had_work:
                _LOG.info("已取消该音箱待处理的 AI 回答。")
            return had_work
        if not triggered or not question or len(question) > self.config.max_question_chars:
            return False
        if self.dry_run:
            _LOG.info("「%s」检测到 AI 前缀。", selected.config.name)
            return True
        state.pending = (event, question)
        self._queues[device_id].put_nowait(state.pending)
        return True

    async def _read_events(self, selected: SelectedSpeaker) -> None:
        records = await self.xiaomi.conversation(selected.speaker)
        for event in sorted(records, key=lambda record: record.timestamp_ms):
            self.accept(selected, event)

    async def poll_once(self, selected: SelectedSpeaker) -> None:
        device_id = selected.speaker.mina_id
        if self._devices[device_id].quiet or self.clock() < self._retry_at.get(device_id, 0):
            return
        try:
            async with self._device_locks[device_id]:
                await self._read_events(selected)
                self._healthy[device_id] = True
                self._poll_failures.pop(device_id, None)
                self._retry_at.pop(device_id, None)
        except LoginRequired:
            self._healthy[device_id] = False
            self._invalidate(device_id)
            raise
        except (BridgeError, TimeoutError):
            self._healthy[device_id] = False
            self._invalidate(device_id)
            failures = self._poll_failures.get(device_id, 0) + 1
            self._poll_failures[device_id] = failures
            delay = min(300, max(self.config.poll_interval, 5) * (2 ** min(failures - 1, 6)))
            self._retry_at[device_id] = self.clock() + delay
            _LOG.warning("「%s」读取对话失败，%.0f 秒后重试。", selected.config.name, delay)

    async def _poll_loop(self, selected: SelectedSpeaker, offset: float) -> None:
        if offset:
            await asyncio.sleep(offset)
        device_id = selected.speaker.mina_id
        while True:
            await self.poll_once(selected)
            delay = self._retry_at.get(device_id, 0) - self.clock()
            await asyncio.sleep(max(self.config.poll_interval, delay))

    def _current(self, event: VoiceEvent, generation: int) -> bool:
        return (
            self._devices[event.speaker_id].generation == generation
            and self._healthy[event.speaker_id]
            and not asyncio.current_task().cancelling()
            and int(self.clock() * 1000) - event.timestamp_ms <= self.config.event_max_age * 1000
        )

    async def process_queued(self, selected: SelectedSpeaker, event: VoiceEvent, question: str) -> None:
        state = self._devices[selected.speaker.mina_id]
        if state.pending != (event, question):
            return
        state.pending = None
        generation = state.generation
        if not self._current(event, generation):
            return

        # Cancel this child, including its lock or HTTP await, without killing
        # the long-lived worker which must pick up the next question.
        worker = asyncio.current_task()
        task = asyncio.create_task(self._deliver(selected, event, question, generation))
        state.active = task
        remaining = self.config.event_max_age + event.timestamp_ms / 1000 - self.clock()
        try:
            async with asyncio.timeout(remaining):
                await task
                if worker.cancelling():
                    raise asyncio.CancelledError
        except asyncio.CancelledError:
            if worker.cancelling() or state.generation == generation:
                raise
        except TimeoutError:
            _LOG.info("AI 回答已过期。")
        finally:
            if state.active is task:
                state.active = None

    async def _deliver(self, selected: SelectedSpeaker, event: VoiceEvent, question: str, generation: int) -> None:
        device_id = selected.speaker.mina_id
        async with self._gateway_lock:
            if not self._current(event, generation):
                return
            try:
                reply = await self.gateway.answer(device_id, question)
            except BridgeError:
                _LOG.warning("AI 网关请求失败，已跳过本次播报。")
                return
            except Exception:
                _LOG.error("AI 网关发生异常，已跳过本次播报。")
                return
        if not isinstance(reply, str) or not reply.strip():
            return

        async with self._device_locks[device_id]:
            if not self._current(event, generation):
                return
            try:
                await self._read_events(selected)
            except LoginRequired:
                raise
            except (BridgeError, TimeoutError):
                self._healthy[device_id] = False
                self._invalidate(device_id)
                _LOG.warning("播报前无法确认音箱的最新对话，已跳过回答。")
                return

        # The read lock ends before TTS: polling can invalidate a delivery
        # even if Xiaomi has received it and its acknowledgement is delayed.
        if not self._current(event, generation):
            return
        try:
            await self.xiaomi.speak(selected.speaker, reply, selected.config.tts_mode)
        except LoginRequired:
            raise
        except (BridgeError, TimeoutError):
            _LOG.warning("小米播报未确认，已跳过自动重试。")
            return
        if self._current(event, generation):
            if self.config.history_turns:
                self.gateway.commit_turn(device_id, question, reply)
            _LOG.info("「%s」的播报请求已受理。", selected.config.name)

    async def _worker(self, selected: SelectedSpeaker) -> None:
        queue = self._queues[selected.speaker.mina_id]
        while True:
            event, question = await queue.get()
            try:
                await self.process_queued(selected, event, question)
            except LoginRequired:
                _LOG.error("小米会话已过期，请停止服务并重新执行 login。")
                raise
            finally:
                queue.task_done()

    async def run(self) -> None:
        spacing = min(1, self.config.poll_interval / len(self.selected))
        tasks = [
            asyncio.create_task(self._poll_loop(item, index * spacing))
            for index, item in enumerate(self.selected)
        ]
        if not self.dry_run:
            tasks.extend(asyncio.create_task(self._worker(item)) for item in self.selected)
        try:
            await asyncio.gather(*tasks)
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
