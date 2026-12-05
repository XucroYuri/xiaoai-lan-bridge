"""Shared types for speaker discovery and conversation polling."""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Speaker:
    name: str = field(repr=False)
    hardware: str
    mina_id: str = field(repr=False)
    miot_did: str = field(repr=False)


@dataclass(frozen=True)
class VoiceEvent:
    speaker_id: str = field(repr=False)
    text: str = field(repr=False)
    timestamp_ms: int
    request_id: str = field(default='', repr=False)
