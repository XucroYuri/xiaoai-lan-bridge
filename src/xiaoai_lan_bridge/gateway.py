"""Asynchronous OpenAI-compatible chat client for the speaker bridge."""

import asyncio
import json
import math
import re
from collections import OrderedDict
from types import TracebackType
from typing import Any
from urllib.parse import urlsplit
from weakref import WeakValueDictionary

import aiohttp

from .errors import GatewayError


_MAX_DEVICE_HISTORIES = 128
_THOUGHT_TAG = re.compile(r"<(/?)(think|thinking|analysis|reasoning)\b[^>]*>", re.I)


def _completion_url(base_url: str) -> str:
    try:
        parts = urlsplit(base_url)
        # Accessing port also checks its syntax and range.
        _ = parts.port
        valid = (
            parts.scheme in {"http", "https"}
            and bool(parts.hostname)
            and parts.username is None
            and not any(mark in base_url for mark in "?#\\")
            and not any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in base_url)
            and parts.path.rstrip("/").endswith("/v1")
        )
    except (ValueError, TypeError, AttributeError):
        valid = False
    if not valid:
        raise GatewayError("网关基础地址无效。")
    if parts.scheme == 'http' and parts.hostname == 'localhost':
        netloc = '127.0.0.1' if parts.port is None else f'127.0.0.1:{parts.port}'
        base_url = parts._replace(netloc=netloc).geturl()
    return base_url.rstrip("/") + "/chat/completions"


def _without_reasoning(text: str) -> str:
    """Some gateways put private reasoning directly in the content string."""
    visible = []
    stack: list[str] = []
    start = 0
    for tag in _THOUGHT_TAG.finditer(text):
        name = tag.group(2).lower()
        if tag.group(1):
            if stack:
                if stack.pop() != name:
                    raise GatewayError("网关回复的推理标记不完整，已跳过播报。")
            else:
                visible.clear()
        else:
            if not stack:
                visible.append(text[start:tag.start()])
            stack.append(name)
        start = tag.end()
    if not stack:
        visible.append(text[start:])
    return "".join(visible)


def _spoken_reply(payload: Any, limit: int) -> str:
    try:
        content = payload["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        raise GatewayError("网关返回的对话格式无效。") from None

    if isinstance(content, list):
        content = "".join(
            part["text"]
            for part in content
            if isinstance(part, dict)
            and part.get("type") == "text"
            and isinstance(part.get("text"), str)
        )
    if not isinstance(content, str):
        raise GatewayError("网关回复缺少文本。")

    text = _without_reasoning(content)
    if len(text) > 8192 or any(0xD800 <= ord(char) <= 0xDFFF for char in text):
        raise GatewayError("网关回复不适合直接播报。")
    text = re.sub(r"(?m)^[ \t]*(?:>[ \t]*)+", "", text)
    text = re.sub(r"(?m)^[ \t]*(?:`{3,}|~{3,})[ \t]*(?:[\w.+#-]+[ \t]*)?$", "", text)
    text = re.sub(r"(?m)^[ \t]*(?:[-*_][ \t]*){3,}$", "", text)
    text = re.sub(r"(?m)^[ \t]*(?:#{1,6}|[-+*]|\d{1,9}[.)])[ \t]+", "", text)
    text = re.sub(r"!?\[([^\]\n]*)\]\((?:[^()\n]|\([^()\n]*\))*\)", r"\1", text)
    text = re.sub(r"(`+)(.+?)\1", r"\2", text)
    text = re.sub(r"(\*{1,3}|~~)(?=\S)(.+?)(?<=\S)\1", r"\2", text)
    # Underscores inside identifiers are ordinary English text.
    text = re.sub(r"(?<!\w)(_{1,3})(?=\S)(.+?)(?<=\S)\1(?!\w)", r"\2", text)
    text = " ".join(text.split())[:limit].rstrip()
    # Check the delivered slice. Punctuation, invisible formatting and
    # reasoning-only responses cannot supply a spoken turn to remember.
    if not any(char.isalnum() for char in text):
        raise GatewayError("网关回复中没有可朗读的文本。")
    return text


class ChatGateway:
    """Use as an async context manager, or pair open() with close()."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "",
        timeout_seconds: float = 60,
        system_prompt: str = "",
        max_reply_chars: int = 200,
        history_turns: int = 0,
    ) -> None:
        self._url = _completion_url(base_url)
        if not model.strip():
            raise GatewayError("请指定网关模型。")
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise GatewayError("网关超时须为有限正数。")
        if not isinstance(max_reply_chars, int) or max_reply_chars <= 0:
            raise GatewayError("回复长度须为正整数。")
        if not isinstance(history_turns, int) or history_turns < 0:
            raise GatewayError("历史轮数须为非负整数。")
        self._model = model
        self._headers = {"Accept": "application/json"}
        if api_key:
            self._headers["Authorization"] = f"Bearer {api_key}"
        self._timeout = aiohttp.ClientTimeout(total=timeout_seconds)
        self._system_prompt = system_prompt
        self._max_reply_chars = max_reply_chars
        self._history_turns = history_turns
        self._session: aiohttp.ClientSession | None = None
        self._history: OrderedDict[str, tuple[tuple[str, str], ...]] = OrderedDict()
        # Only in-flight and queued requests need to share a device lock.
        self._locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()

    async def open(self) -> None:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(
                timeout=self._timeout,
                headers=self._headers,
                trust_env=False,
                cookie_jar=aiohttp.DummyCookieJar(),
            )

    async def close(self) -> None:
        if self._session is not None:
            session, self._session = self._session, None
            await session.close()

    async def __aenter__(self) -> "ChatGateway":
        await self.open()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        await self.close()

    async def _request(self, messages: list[dict[str, str]]) -> str:
        session = self._session
        if session is None or session.closed:
            raise GatewayError("网关客户端尚未打开。")
        body = {"model": self._model, "messages": messages, "stream": False}
        try:
            async with session.post(self._url, json=body, allow_redirects=False) as response:
                if not 200 <= response.status < 300:
                    raise GatewayError(f"网关返回 HTTP {response.status}。")
                if response.content_type != "application/json" and not response.content_type.endswith("+json"):
                    raise GatewayError("网关返回的 JSON 无效。")
                buffer = bytearray()
                async for chunk in response.content.iter_chunked(8192):
                    if len(buffer) + len(chunk) > 64 * 1024:
                        raise GatewayError("网关回复过长，已跳过本次播报。")
                    buffer.extend(chunk)
                try:
                    payload = json.loads(buffer)
                except (ValueError, RecursionError):
                    raise GatewayError("网关返回的 JSON 无效。") from None
        except TimeoutError:
            raise GatewayError("网关请求超时。") from None
        except (aiohttp.ClientError, OSError, ValueError):
            raise GatewayError("网关请求失败。") from None
        return _spoken_reply(payload, self._max_reply_chars)

    async def answer(self, device_id: str, question: str) -> str:
        """Generate from confirmed turns. The caller commits after TTS acceptance."""
        lock = self._locks.setdefault(device_id, asyncio.Lock())
        async with lock:
            messages = []
            if self._system_prompt:
                messages.append({"role": "system", "content": self._system_prompt})
            history = self._history.get(device_id, ())
            for previous_question, previous_reply in history:
                messages.append({"role": "user", "content": previous_question})
                messages.append({"role": "assistant", "content": previous_reply})
            messages.append({"role": "user", "content": question})

            return await self._request(messages)

    def commit_turn(self, device_id: str, question: str, reply: str) -> None:
        """Remember a turn whose target speaker acknowledged the TTS command."""
        if not self._history_turns:
            return
        turns = (*self._history.get(device_id, ()), (question, reply))
        self._history[device_id] = turns[-self._history_turns:]
        self._history.move_to_end(device_id)
        if len(self._history) > _MAX_DEVICE_HISTORIES:
            self._history.popitem(last=False)
