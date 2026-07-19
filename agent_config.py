# SPDX-FileCopyrightText: 2026 St John Rutherford
# SPDX-License-Identifier: Apache-2.0

"""Validated runtime configuration for the local agent pipeline."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

APP_DIR = Path(__file__).resolve().parent


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be one of: true/false, yes/no, 1/0")


def _env_int(name: str, default: int, minimum: int = 1) -> int:
    raw = os.getenv(name)
    value = default if raw is None else int(raw)
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return value


def _env_float(name: str, default: float, minimum: float = 0.0) -> float:
    raw = os.getenv(name)
    value = default if raw is None else float(raw)
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return value


def _env_choice(name: str, default: str, choices: set[str]) -> str:
    value = os.getenv(name, default).strip().casefold()
    if value not in choices:
        expected = ", ".join(sorted(choices))
        raise ValueError(f"{name} must be one of: {expected}")
    return value


@dataclass(frozen=True)
class AgentConfig:
    """Runtime settings shared by Windows and Termux."""

    api_url: str = "http://127.0.0.1:8081/completion"
    memory_dir: Path = APP_DIR / "ai_memory"
    embedding_model: str = "all-MiniLM-L6-v2"
    vector_memory: bool = True
    request_timeout: float = 120.0
    temperature: float = 0.7
    max_tokens: int = 256
    context_window_tokens: int = 16_384
    prompt_safety_tokens: int = 512
    max_context_messages: int = 10
    max_history_messages: int = 100
    max_memory_items: int = 100
    similarity_threshold: float = 0.4
    save_every_turns: int = 10
    trace_tool_calls: bool = True
    raw_chat_archive: bool = True
    model_path: str = ""
    model_profile: str = "auto"
    agent_role: str = "assistant"
    tools_mode: str = "auto"
    discover_server: bool = True
    reflection_pulse_enabled: bool = False
    reflection_pulse_min_turns: int = 4
    reflection_pulse_max_turns: int = 10
    reflection_pulse_idle_seconds: float = 60.0
    reflection_pulse_poll_seconds: float = 5.0
    reflection_pulse_cooldown_seconds: float = 300.0
    reflection_context_turns: int = 3
    reflection_ttl_turns: int = 5
    reflection_max_tokens: int = 64
    reflection_max_words: int = 45
    reflection_temperature: float = 0.7
    somatic_monitor_enabled: bool = True
    somatic_sample_seconds: float = 60.0
    somatic_stale_seconds: float = 180.0
    seed_enabled: bool = True
    seed_file: Path = APP_DIR / "seeds" / "emberfinch.txt"
    seed_max_bytes: int = 16_384

    def __post_init__(self) -> None:
        parsed = urlparse(self.api_url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError("AGENT_API_URL must be a valid http:// or https:// URL")
        if not 0.0 <= self.temperature <= 2.0:
            raise ValueError("AGENT_TEMPERATURE must be between 0 and 2")
        if not 0.0 <= self.similarity_threshold <= 1.0:
            raise ValueError("AGENT_SIMILARITY_THRESHOLD must be between 0 and 1")
        if self.max_tokens + self.prompt_safety_tokens >= self.context_window_tokens:
            raise ValueError(
                "AGENT_CONTEXT_TOKENS must exceed AGENT_MAX_TOKENS plus "
                "AGENT_PROMPT_SAFETY_TOKENS"
            )
        if self.context_window_tokens - self.max_tokens - self.prompt_safety_tokens < 256:
            raise ValueError("At least 256 tokens must remain available for the prompt")
        if self.agent_role not in {"assistant", "builder"}:
            raise ValueError("AGENT_ROLE must be assistant or builder")
        if self.tools_mode not in {"auto", "on", "off"}:
            raise ValueError("AGENT_TOOLS must be auto, on, or off")
        if self.reflection_pulse_max_turns < self.reflection_pulse_min_turns:
            raise ValueError(
                "AGENT_REFLECTION_MAX_TURNS must be at least "
                "AGENT_REFLECTION_MIN_TURNS"
            )
        if self.reflection_pulse_min_turns < 1:
            raise ValueError("AGENT_REFLECTION_MIN_TURNS must be at least 1")
        if self.reflection_pulse_idle_seconds <= 0:
            raise ValueError("AGENT_REFLECTION_IDLE_SECONDS must be positive")
        if self.reflection_pulse_poll_seconds <= 0:
            raise ValueError("AGENT_REFLECTION_POLL_SECONDS must be positive")
        if self.reflection_pulse_cooldown_seconds <= 0:
            raise ValueError("AGENT_REFLECTION_COOLDOWN_SECONDS must be positive")
        if self.reflection_context_turns < 1 or self.reflection_ttl_turns < 1:
            raise ValueError("Reflection context and TTL turns must be at least 1")
        if self.reflection_max_tokens < 8 or self.reflection_max_words < 5:
            raise ValueError("Reflection token/word bounds are too small")
        if not 0.0 <= self.reflection_temperature <= 2.0:
            raise ValueError("AGENT_REFLECTION_TEMPERATURE must be between 0 and 2")
        if self.somatic_sample_seconds <= 0:
            raise ValueError("AGENT_SOMATIC_SAMPLE_SECONDS must be positive")
        if self.somatic_stale_seconds <= 0:
            raise ValueError("AGENT_SOMATIC_STALE_SECONDS must be positive")
        if self.seed_max_bytes < 256:
            raise ValueError("AGENT_SEED_MAX_BYTES must be at least 256")
        from model_profiles import resolve_model_profile

        resolve_model_profile(self.model_profile, self.model_path)

    @classmethod
    def from_env(cls) -> "AgentConfig":
        memory_value = os.getenv("AGENT_MEMORY_DIR")
        memory_dir = (
            Path(memory_value).expanduser().resolve()
            if memory_value
            else APP_DIR / "ai_memory"
        )
        seed_value = os.getenv("AGENT_SEED_FILE")
        seed_file = (
            Path(seed_value).expanduser().resolve()
            if seed_value
            else APP_DIR / "seeds" / "emberfinch.txt"
        )
        return cls(
            api_url=os.getenv("AGENT_API_URL", cls.api_url).strip(),
            memory_dir=memory_dir,
            embedding_model=os.getenv("AGENT_EMBEDDING_MODEL", cls.embedding_model).strip(),
            vector_memory=_env_bool("AGENT_VECTOR_MEMORY", cls.vector_memory),
            request_timeout=_env_float("AGENT_REQUEST_TIMEOUT", cls.request_timeout, 0.1),
            temperature=_env_float("AGENT_TEMPERATURE", cls.temperature),
            max_tokens=_env_int("AGENT_MAX_TOKENS", cls.max_tokens),
            context_window_tokens=_env_int(
                "AGENT_CONTEXT_TOKENS", cls.context_window_tokens, 512
            ),
            prompt_safety_tokens=_env_int(
                "AGENT_PROMPT_SAFETY_TOKENS", cls.prompt_safety_tokens, 0
            ),
            max_context_messages=_env_int(
                "AGENT_MAX_CONTEXT_MESSAGES", cls.max_context_messages, 2
            ),
            max_history_messages=_env_int(
                "AGENT_MAX_HISTORY_MESSAGES", cls.max_history_messages, 2
            ),
            max_memory_items=_env_int("AGENT_MAX_MEMORY_ITEMS", cls.max_memory_items),
            similarity_threshold=_env_float(
                "AGENT_SIMILARITY_THRESHOLD", cls.similarity_threshold
            ),
            save_every_turns=_env_int("AGENT_SAVE_EVERY_TURNS", cls.save_every_turns),
            trace_tool_calls=_env_bool("AGENT_TRACE_TOOL_CALLS", cls.trace_tool_calls),
            raw_chat_archive=_env_bool(
                "AGENT_RAW_CHAT_ARCHIVE", cls.raw_chat_archive
            ),
            model_path=os.getenv("AGENT_MODEL_PATH", cls.model_path).strip(),
            model_profile=os.getenv("AGENT_MODEL_PROFILE", cls.model_profile).strip().casefold(),
            agent_role=_env_choice(
                "AGENT_ROLE", cls.agent_role, {"assistant", "builder"}
            ),
            tools_mode=_env_choice(
                "AGENT_TOOLS", cls.tools_mode, {"auto", "on", "off"}
            ),
            discover_server=_env_bool("AGENT_DISCOVER_SERVER", cls.discover_server),
            reflection_pulse_enabled=_env_bool(
                "AGENT_REFLECTION_PULSE", cls.reflection_pulse_enabled
            ),
            reflection_pulse_min_turns=_env_int(
                "AGENT_REFLECTION_MIN_TURNS", cls.reflection_pulse_min_turns
            ),
            reflection_pulse_max_turns=_env_int(
                "AGENT_REFLECTION_MAX_TURNS", cls.reflection_pulse_max_turns
            ),
            reflection_pulse_idle_seconds=_env_float(
                "AGENT_REFLECTION_IDLE_SECONDS",
                cls.reflection_pulse_idle_seconds,
                0.1,
            ),
            reflection_pulse_poll_seconds=_env_float(
                "AGENT_REFLECTION_POLL_SECONDS",
                cls.reflection_pulse_poll_seconds,
                0.1,
            ),
            reflection_pulse_cooldown_seconds=_env_float(
                "AGENT_REFLECTION_COOLDOWN_SECONDS",
                cls.reflection_pulse_cooldown_seconds,
                1.0,
            ),
            reflection_context_turns=_env_int(
                "AGENT_REFLECTION_CONTEXT_TURNS", cls.reflection_context_turns
            ),
            reflection_ttl_turns=_env_int(
                "AGENT_REFLECTION_TTL_TURNS", cls.reflection_ttl_turns
            ),
            reflection_max_tokens=_env_int(
                "AGENT_REFLECTION_MAX_TOKENS", cls.reflection_max_tokens, 8
            ),
            reflection_max_words=_env_int(
                "AGENT_REFLECTION_MAX_WORDS", cls.reflection_max_words, 5
            ),
            reflection_temperature=_env_float(
                "AGENT_REFLECTION_TEMPERATURE", cls.reflection_temperature
            ),
            somatic_monitor_enabled=_env_bool(
                "AGENT_SOMATIC_MONITOR", cls.somatic_monitor_enabled
            ),
            somatic_sample_seconds=_env_float(
                "AGENT_SOMATIC_SAMPLE_SECONDS", cls.somatic_sample_seconds, 0.1
            ),
            somatic_stale_seconds=_env_float(
                "AGENT_SOMATIC_STALE_SECONDS", cls.somatic_stale_seconds, 0.1
            ),
            seed_enabled=_env_bool("AGENT_SEED_ENABLED", cls.seed_enabled),
            seed_file=seed_file,
            seed_max_bytes=_env_int(
                "AGENT_SEED_MAX_BYTES", cls.seed_max_bytes, 256
            ),
        )

    @property
    def persistence_file(self) -> Path:
        return self.memory_dir / "conversation_memory.json"

    @property
    def faiss_index_file(self) -> Path:
        return self.memory_dir / "faiss_index.faiss"

    @property
    def faiss_meta_file(self) -> Path:
        return self.memory_dir / "faiss_metadata.json"

    @property
    def tool_trace_file(self) -> Path:
        return self.memory_dir / "tool_trace.jsonl"

    @property
    def reflection_journal_file(self) -> Path:
        return self.memory_dir / "reflection_journal.jsonl"

    @property
    def raw_chat_archive_file(self) -> Path:
        return self.memory_dir / "raw_chat_archive.jsonl"

    @property
    def somatic_journal_file(self) -> Path:
        return self.memory_dir / "somatic_journal.jsonl"
