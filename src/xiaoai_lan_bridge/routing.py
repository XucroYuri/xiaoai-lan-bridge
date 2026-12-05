"""Resolve the configured voice route without silently changing privacy boundaries."""
from __future__ import annotations

import asyncio
from ipaddress import IPv4Address, ip_address
from urllib.parse import urlsplit

import aiohttp

from .config import BridgeConfig
from .errors import ConfigurationError, GatewayError


def _ollama_origin(base_url: str) -> str | None:
    try:
        url = urlsplit(base_url)
        port = url.port
    except ValueError:
        return None
    if (url.scheme != "http" or url.hostname not in {"localhost", "127.0.0.1", "::1"}
            or port != 11434 or url.path.rstrip("/") != "/v1" or url.username is not None
            or any(char in base_url for char in "?#\\")):
        return None
    # Pin localhost to loopback rather than trusting the host's resolver.
    host = "[::1]" if url.hostname == "::1" else "127.0.0.1"
    return f"http://{host}:11434"


def _installed_models(data: object) -> list[tuple[int, str]]:
    entries = data.get("models") if isinstance(data, dict) else None
    if not isinstance(entries, list):
        return []
    models = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        name, size = entry.get("name"), entry.get("size")
        if (isinstance(name, str) and name and not name.lower().endswith((":cloud", "-cloud"))
                and type(size) is int and size > 0
                and not entry.get("remote_model") and not entry.get("remote_host")):
            models.append((size, name))
    return sorted(models)


async def _ollama_json(session: aiohttp.ClientSession, url: str, data: dict | None = None) -> object:
    try:
        async with session.request(
            "GET" if data is None else "POST", url, json=data, allow_redirects=False,
        ) as response:
            if response.status != 200:
                raise GatewayError("本机 Ollama 暂时无法检查模型。")
            return await response.json()
    except (aiohttp.ClientError, TimeoutError, ValueError):
        raise GatewayError("本机 Ollama 暂时无法检查模型。") from None


async def resolve_voice_gateway(config: BridgeConfig) -> str:
    """Resolve one model. No network fallback is used for household utterances."""
    origin = _ollama_origin(config.gateway_base_url)
    model = config.gateway_model.strip()
    if config.allow_external_voice and model and model != "auto":
        try:
            url = urlsplit(config.gateway_base_url)
        except ValueError:
            raise ConfigurationError("语音网关地址无效。") from None
        if url.scheme == "https" or url.hostname == "localhost":
            return model
        try:
            address = ip_address(url.hostname or "")
        except ValueError:
            address = None
        if address and address.is_loopback:
            return model
        if not (url.scheme == "http" and not config.gateway_api_key and isinstance(address, IPv4Address)
                and address.is_private and not (address.is_unspecified or address.is_link_local)):
            raise ConfigurationError("跨主机发送语音文本时请选择 HTTPS，或明确指定可信局域网内无鉴权的 IP 网关。")
        return model
    if not origin:
        raise ConfigurationError("语音问答默认只使用本机 Ollama。要使用其他网关，请先确认它的处理范围，再开启 allow_external_voice。")

    timeout = aiohttp.ClientTimeout(total=3)
    async with aiohttp.ClientSession(timeout=timeout, trust_env=False, cookie_jar=aiohttp.DummyCookieJar()) as session:
        models = _installed_models(await _ollama_json(session, origin + "/api/tags"))
        if model and model != "auto":
            if not any(name == model or name == model + ":latest" for _, name in models):
                raise ConfigurationError("配置的模型不在本机 Ollama 模型库中。")
            candidates = [model]
        else:
            candidates = [name for _, name in models if not any(
                hint in name.lower() for hint in ("uncensored", "abliterated", "heretic")
            )][:12]
        details = await asyncio.gather(*(
            _ollama_json(session, origin + "/api/show", {"model": candidate}) for candidate in candidates
        ), return_exceptions=True)
        for candidate, detail in zip(candidates, details):
            if (isinstance(detail, dict) and not detail.get("remote_model") and not detail.get("remote_host")
                    and isinstance(detail.get("capabilities"), list) and "completion" in detail["capabilities"]):
                return candidate
        if details and all(isinstance(item, GatewayError) for item in details):
            raise GatewayError("本机 Ollama 暂时无法检查模型。")
    raise ConfigurationError("本机 Ollama 暂无已安装的对话模型。")
