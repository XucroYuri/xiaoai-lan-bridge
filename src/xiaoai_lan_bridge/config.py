"""Load a small, explicit configuration without storing credentials in it."""
from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from .errors import ConfigurationError


@dataclass(frozen=True)
class SpeakerConfig:
    name: str
    hardware: str
    mina_id: str = ""
    miot_did: str = ""
    tts_mode: str = "auto"


@dataclass(frozen=True)
class BridgeConfig:
    token_path: Path
    speakers: tuple[SpeakerConfig, ...]
    trigger: str
    poll_interval: float
    event_max_age: int
    max_question_chars: int
    gateway_base_url: str
    gateway_model: str
    gateway_api_key: str = field(repr=False)
    gateway_timeout: float
    system_prompt: str
    max_reply_chars: int
    history_turns: int
    allow_external_voice: bool = False


def suggested_speakers(hardware: Iterable[str]) -> tuple[SpeakerConfig, ...]:
    available = {model.upper() for model in hardware}
    return tuple(
        SpeakerConfig(name, physical_model)
        for name, physical_model, aliases in (
            ("初代", "MDZ-25-DA", {"S12", "S12A", "MDZ-25-DA"}),
            ("Play", "L05B", {"L05B"}),
            ("触屏", "LX04", {"LX04"}),
        )
        if available & aliases
    )


def initialize_config(path: Path) -> bool:
    """Make a minimal private settings file, preserving an existing file."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write('[gateway]\nmodel = "auto"\n')
    except FileExistsError:
        return False
    except OSError:
        raise ConfigurationError("无法保存本机设置。请检查目录的写入权限。") from None
    return True


def _table(root: dict[str, Any], key: str) -> dict[str, Any]:
    value = root.get(key, {})
    if not isinstance(value, dict):
        raise ConfigurationError(f"配置 {key} 必须是表。")
    return value


def _string(table: dict[str, Any], key: str, default: str = "") -> str:
    value = table.get(key, default)
    if not isinstance(value, str) or not value.strip():
        raise ConfigurationError(f"配置 {key} 必须是非空字符串。")
    return value.strip()


def _optional_string(table: dict[str, Any], key: str) -> str:
    if key not in table:
        return ""
    return _string(table, key)


def _number(table: dict[str, Any], key: str, default: float, low: float, high: float) -> float:
    value = table.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
        raise ConfigurationError(f"配置 {key} 必须在 {low} 到 {high} 之间。")
    return float(value)


def _integer(table: dict[str, Any], key: str, default: int, low: int, high: int) -> int:
    value = table.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise ConfigurationError(f"配置 {key} 必须是 {low} 到 {high} 之间的整数。")
    return value


def load_config(
    path: Path, *, require_speakers: bool = True, require_gateway: bool = True
) -> BridgeConfig:
    try:
        with path.open("rb") as stream:
            root = tomllib.load(stream)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ConfigurationError("无法读取配置文件，请检查路径和 TOML 格式。") from exc

    bridge = _table(root, "bridge")
    gateway = _table(root, "gateway")
    raw_speakers = root.get("speakers", [])
    if not isinstance(raw_speakers, list) or (require_speakers and not raw_speakers):
        raise ConfigurationError("至少配置一台音箱，使用 [[speakers]] 表。")
    speakers = []
    for item in raw_speakers:
        if not isinstance(item, dict):
            raise ConfigurationError("每个 speakers 项必须是表。")
        mode = _string(item, "tts_mode", "auto")
        if mode not in {"auto", "mina", "miot"}:
            raise ConfigurationError("tts_mode 只能是 auto、mina 或 miot。")
        speakers.append(SpeakerConfig(
            name=_string(item, "name"),
            hardware=_string(item, "hardware").upper(),
            mina_id=_optional_string(item, "mina_id"),
            miot_did=_optional_string(item, "miot_did"),
            tts_mode=mode,
        ))
    if len({item.name for item in speakers}) != len(speakers):
        raise ConfigurationError("每台音箱必须使用不同的配置名称。")
    for field_name in ("mina_id", "miot_did"):
        configured_ids = [getattr(item, field_name) for item in speakers if getattr(item, field_name)]
        if len(set(configured_ids)) != len(configured_ids):
            raise ConfigurationError(f"不能重复配置同一个 {field_name}。")

    token_value = _string(bridge, "token_path", "data/mi-token.json")
    token_path = Path(token_value).expanduser()
    if not token_path.is_absolute():
        token_path = path.resolve().parent / token_path
    key_name = gateway.get("api_key_env", "XIAOAI_AI_API_KEY")
    if not isinstance(key_name, str) or not key_name.isidentifier() or not key_name.isascii():
        raise ConfigurationError("api_key_env 必须是环境变量名称。")
    if "api_key" in gateway:
        raise ConfigurationError("请通过 api_key_env 指定密钥环境变量，避免把密钥写入 TOML。")
    model = _optional_string(gateway, "model") or "auto"
    allow_external_voice = gateway.get("allow_external_voice", False)
    if not isinstance(allow_external_voice, bool):
        raise ConfigurationError("allow_external_voice 必须是 true 或 false。")
    if require_gateway and allow_external_voice and model == "auto":
        raise ConfigurationError("使用可转发到外部的网关时，请填写明确的 gateway.model。")
    return BridgeConfig(
        token_path=token_path,
        speakers=tuple(speakers),
        trigger=_string(bridge, "trigger", "问问人工智能"),
        poll_interval=_number(bridge, "poll_interval_seconds", 4, 2, 60),
        event_max_age=_integer(bridge, "event_max_age_seconds", 60, 5, 300),
        max_question_chars=_integer(bridge, "max_question_chars", 1000, 1, 10000),
        gateway_base_url=_string(gateway, "base_url", "http://127.0.0.1:11434/v1"),
        gateway_model=model,
        gateway_api_key=os.environ.get(key_name, ""),
        gateway_timeout=_number(gateway, "timeout_seconds", 90, 1, 600),
        system_prompt=_string(
            gateway, "system_prompt",
            "请用适合全家收听的简短中文口语回答。不要索取账号、住址、号码等私人信息。",
        ),
        max_reply_chars=_integer(gateway, "max_reply_chars", 200, 10, 2000),
        history_turns=_integer(gateway, "history_turns", 0, 0, 20),
        allow_external_voice=allow_external_voice,
    )
