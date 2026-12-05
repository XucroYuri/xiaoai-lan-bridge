"""Fail-closed event routing for multiple original-firmware speakers."""
from __future__ import annotations

import asyncio
import hashlib
import logging
import time
import unicodedata
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable

from .config import BridgeConfig, SpeakerConfig
from .errors import BridgeError, ConfigurationError, LoginRequired
from .models import Speaker, VoiceEvent

_LOG = logging.getLogger(__name__)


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
        self._seen: dict[str, set[str]] = {s.speaker.mina_id: set() for s in selected}
        self._seen_order: dict[str, deque[str]] = {s.speaker.mina_id: deque() for s in selected}
        self._latest: dict[str, int] = {s.speaker.mina_id: self.started_ms for s in selected}
        self._healthy: dict[str, bool] = {s.speaker.mina_id: False for s in selected}
        self._poll_failures: dict[str, int] = {}
        self._retry_at: dict[str, float] = {}
        self._queues: dict[str, asyncio.Queue[tuple[VoiceEvent, str]]] = {
            s.speaker.mina_id: asyncio.Queue(maxsize=1) for s in selected
        }
        self._device_locks = {item.speaker.mina_id: asyncio.Lock() for item in selected}
        self._gateway_lock = asyncio.Lock()

    def _remember(self, event: VoiceEvent) -> bool:
        # Hash content, and never persist or log it. Request IDs may be absent.
        if event.request_id:
            key = f"request\0{event.request_id}"
        else:
            key = f"utterance\0{event.timestamp_ms}\0{event.text}"
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
        cache = self._seen[event.speaker_id]
        if digest in cache:
            return False
        order = self._seen_order[event.speaker_id]
        if len(order) >= 256:
            cache.remove(order.popleft())
        order.append(digest)
        cache.add(digest)
        return True

    def accept(self, selected: SelectedSpeaker, event: VoiceEvent) -> bool:
        """Ingest one fresh event, recording unrelated commands for suppression."""
        device_id = selected.speaker.mina_id
        if event.speaker_id != device_id or not isinstance(event.timestamp_ms, int) or not isinstance(event.text, str):
            return False
        now_ms = int(self.clock() * 1000)
        if event.timestamp_ms <= self.started_ms or event.timestamp_ms > now_ms + 10_000:
            return False
        if now_ms - event.timestamp_ms > self.config.event_max_age * 1000:
            return False
        if not self._remember(event):
            return False
        if event.timestamp_ms < self._latest[device_id]:
            return False
        self._latest[device_id] = event.timestamp_ms
        text = unicodedata.normalize("NFKC", event.text).strip()
        separators = " \t,。!?:、"
        if text.startswith("小爱同学"):
            text = text.removeprefix("小爱同学").lstrip(separators)
        trigger = unicodedata.normalize("NFKC", self.config.trigger)
        if text[:len(trigger)].casefold() != trigger.casefold():
            return False
        question = text[len(trigger):].lstrip(separators).strip()
        if not question or len(question) > self.config.max_question_chars:
            return False
        if self.dry_run:
            _LOG.info("「%s」检测到 AI 前缀。", selected.config.name)
            return True
        queue = self._queues[device_id]
        if queue.full():
            queue.get_nowait()
            queue.task_done()
        queue.put_nowait((event, question))
        return True

    async def poll_once(self, selected: SelectedSpeaker) -> None:
        device_id = selected.speaker.mina_id
        if self.clock() < self._retry_at.get(device_id, 0):
            return
        try:
            async with self._device_locks[device_id]:
                records = await self.xiaomi.conversation(selected.speaker)
                self._healthy[device_id] = True
                self._poll_failures.pop(device_id, None)
                self._retry_at.pop(device_id, None)
                for event in sorted(records, key=lambda record: record.timestamp_ms):
                    self.accept(selected, event)
        except LoginRequired:
            self._healthy[device_id] = False
            raise
        except BridgeError:
            self._healthy[device_id] = False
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

    async def process_queued(self, selected: SelectedSpeaker, event: VoiceEvent, question: str) -> None:
        device_id = selected.speaker.mina_id
        async with self._gateway_lock:
            if not self._healthy[device_id] or self._latest[device_id] > event.timestamp_ms:
                _LOG.info("音箱出现新指令或无法读取，跳过过期回答。")
                return
            if int(self.clock() * 1000) - event.timestamp_ms > self.config.event_max_age * 1000:
                _LOG.info("AI 请求已过期，跳过。")
                return
            try:
                reply = await self.gateway.answer(device_id, question)
            except BridgeError:
                _LOG.warning("AI 网关请求失败，已跳过本次播报。")
                return
            except Exception:
                _LOG.error("AI 网关发生异常，已跳过本次播报。")
                return
            async with self._device_locks[device_id]:
                # Recheck just before TTS. The service can publish newer native
                # requests while the gateway is generating an answer.
                if not self._healthy[device_id] or self._latest[device_id] > event.timestamp_ms:
                    return
                try:
                    records = await self.xiaomi.conversation(selected.speaker)
                except LoginRequired:
                    raise
                except BridgeError:
                    self._healthy[device_id] = False
                    _LOG.warning("播报前无法确认音箱的最新对话，已跳过回答。")
                    return
                for record in sorted(records, key=lambda record: record.timestamp_ms):
                    self.accept(selected, record)
                if self._latest[device_id] > event.timestamp_ms:
                    _LOG.info("「%s」已有新指令，跳过旧回答。", selected.config.name)
                    return
                if int(self.clock() * 1000) - event.timestamp_ms > self.config.event_max_age * 1000:
                    _LOG.info("AI 回答已过期，跳过播报。")
                    return
                try:
                    await self.xiaomi.speak(selected.speaker, reply, selected.config.tts_mode)
                    _LOG.info("「%s」的播报请求已受理。", selected.config.name)
                except LoginRequired:
                    raise
                except BridgeError:
                    _LOG.warning("小米播报未确认，已跳过自动重试。")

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
