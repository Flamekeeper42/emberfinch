# SPDX-FileCopyrightText: 2026 St John Rutherford
# SPDX-License-Identifier: Apache-2.0

"""llama.cpp completion transport with model-capability discovery."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any, Optional, Tuple
from urllib.parse import urlsplit, urlunsplit

import requests

from agent_config import AgentConfig
from model_profiles import ModelProfile, resolve_model_profile

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModelRuntime:
    profile: ModelProfile
    model_path: str
    context_tokens: int
    discovered: bool


def _props_url(api_url: str) -> str:
    parts = urlsplit(api_url)
    path = parts.path.rstrip("/")
    if path.endswith("/completion"):
        path = path[: -len("/completion")] + "/props"
    else:
        path = "/props"
    return urlunsplit((parts.scheme, parts.netloc, path, "", ""))


class LlamaCppClient:
    """Normalize model discovery, prompt envelopes, and completion responses."""

    def __init__(self, config: AgentConfig):
        self.config = config
        self.runtime = self._resolve_runtime()

    def _read_server_properties(self) -> Optional[dict[str, Any]]:
        if not self.config.discover_server:
            return None
        try:
            response = requests.get(
                _props_url(self.config.api_url),
                timeout=min(2.0, self.config.request_timeout),
            )
            response.raise_for_status()
            data = response.json()
            return data if isinstance(data, dict) else None
        except (requests.RequestException, ValueError, TypeError, json.JSONDecodeError):
            logger.debug("llama.cpp /props discovery was unavailable", exc_info=True)
            return None

    def _resolve_runtime(self) -> ModelRuntime:
        props = self._read_server_properties()
        discovered_path = ""
        chat_template = ""
        server_context: Optional[int] = None
        if props:
            discovered_path = str(props.get("model_path") or "")
            chat_template = str(props.get("chat_template") or "")
            settings = props.get("default_generation_settings")
            if isinstance(settings, dict):
                try:
                    candidate = int(settings.get("n_ctx", 0))
                    server_context = candidate if candidate > 0 else None
                except (TypeError, ValueError):
                    pass

        configured_path = self.config.model_path
        model_path = discovered_path or configured_path
        if configured_path and discovered_path:
            configured_name = configured_path.replace("\\", "/").rsplit("/", 1)[-1]
            discovered_name = discovered_path.replace("\\", "/").rsplit("/", 1)[-1]
            if configured_name.casefold() != discovered_name.casefold():
                logger.warning(
                    "Configured model %s differs from active server model %s; "
                    "using the active model profile",
                    configured_name,
                    discovered_name,
                )

        profile = resolve_model_profile(
            self.config.model_profile, model_path, chat_template
        )
        contexts = [self.config.context_window_tokens]
        if server_context:
            contexts.append(server_context)
        if profile.context_limit:
            contexts.append(profile.context_limit)
        effective_context = min(contexts)
        minimum = self.config.max_tokens + self.config.prompt_safety_tokens + 256
        if effective_context < minimum:
            raise ValueError(
                f"Model profile {profile.key} leaves too little prompt space at "
                f"{effective_context} context tokens; reduce output/safety tokens"
            )
        if effective_context != self.config.context_window_tokens:
            logger.info(
                "Capped prompt context from %d to %d for model profile %s",
                self.config.context_window_tokens,
                effective_context,
                profile.key,
            )
        return ModelRuntime(
            profile=profile,
            model_path=model_path,
            context_tokens=effective_context,
            discovered=bool(props),
        )

    def complete(
        self,
        prompt: str,
        *,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        stop: Optional[list[str]] = None,
        system_prompt: str = "",
        sampler_seed: Optional[int] = None,
        cache_prompt: bool = True,
    ) -> Tuple[str, bool]:
        profile = self.runtime.profile
        stops = [
            "User:",
            "Assistant:",
            "<recent_history>",
            *profile.stop_sequences,
            *(stop or []),
        ]
        # Preserve order while removing duplicates.
        stops = list(dict.fromkeys(stops))
        payload: dict[str, Any] = {
            "prompt": profile.format_prompt(prompt, system_prompt),
            "temperature": (
                self.config.temperature if temperature is None else temperature
            ),
            "n_predict": self.config.max_tokens if max_tokens is None else max_tokens,
            "stop": stops,
            "cache_prompt": cache_prompt,
        }
        if sampler_seed is not None:
            if sampler_seed < 0:
                raise ValueError("sampler_seed must be non-negative when supplied")
            payload["seed"] = sampler_seed
        try:
            response = requests.post(
                self.config.api_url,
                json=payload,
                timeout=self.config.request_timeout,
            )
            response.raise_for_status()
            output = str(response.json().get("content", "")).strip()
            if not output:
                raise ValueError("Empty model response")
            return output, True
        except (requests.RequestException, ValueError, TypeError, json.JSONDecodeError) as exc:
            logger.error("API request failed: %s", exc)
            return "Sorry, I'm having trouble processing that request.", False
