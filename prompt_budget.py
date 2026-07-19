# SPDX-FileCopyrightText: 2026 St John Rutherford
# SPDX-License-Identifier: Apache-2.0

"""Route-aware prompt sizing without requiring a platform-specific tokenizer."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

from agent_config import AgentConfig
from policies import Policy

logger = logging.getLogger(__name__)

# History/memory shares after the current request and atomic tool catalogue.
ROUTE_SHARES: Dict[str, Tuple[float, float]] = {
    "General Discussion": (0.60, 0.40),
    "Reflection": (0.45, 0.55),
    "Planning": (0.70, 0.30),
    "Playful": (0.75, 0.25),
    "Builder": (0.80, 0.20),
}


def estimate_tokens(text: str) -> int:
    """Conservative tokenizer-free estimate suitable for English and UTF-8 text."""
    if not text:
        return 0
    return max(1, math.ceil(len(text.encode("utf-8")) / 3))


@dataclass(frozen=True)
class BudgetedPrompt:
    prompt: str
    estimated_tokens: int
    max_prompt_tokens: int
    user_input: str
    history: List[Tuple[str, str]]
    memory_context: str
    tool_instructions: str
    ambient_reflection: str
    somatic_state: str
    seed_tokens: int


class PromptBudgeter:
    """Fit prompt sections to a context window using route-specific priorities."""

    def __init__(
        self,
        config: AgentConfig,
        context_window_tokens: int | None = None,
        seed_text: str = "",
    ):
        self.config = config
        self.max_prompt_tokens = (
            (context_window_tokens or config.context_window_tokens)
            - config.max_tokens
            - config.prompt_safety_tokens
        )
        # Include a small envelope allowance around the fixed system message.
        self.seed_tokens = estimate_tokens(seed_text) + (16 if seed_text else 0)
        self.max_body_tokens = self.max_prompt_tokens - self.seed_tokens
        if self.max_body_tokens < 256:
            raise ValueError(
                "Archetype seed leaves fewer than 256 tokens for the request prompt"
            )

    @staticmethod
    def _truncate_prefix(text: str, max_tokens: int) -> str:
        if estimate_tokens(text) <= max_tokens:
            return text
        marker = "\n...[truncated]"
        marker_tokens = estimate_tokens(marker)
        if max_tokens <= marker_tokens:
            return ""
        low, high = 0, len(text)
        while low < high:
            middle = (low + high + 1) // 2
            if estimate_tokens(text[:middle]) <= max_tokens - marker_tokens:
                low = middle
            else:
                high = middle - 1
        return text[:low] + marker

    @classmethod
    def _truncate_middle(cls, text: str, max_tokens: int) -> str:
        if estimate_tokens(text) <= max_tokens:
            return text
        marker = "\n...[middle truncated]...\n"
        marker_tokens = estimate_tokens(marker)
        if max_tokens <= marker_tokens:
            return cls._truncate_prefix(text, max_tokens)
        content_budget = max_tokens - marker_tokens
        prefix_budget = int(content_budget * 0.7)
        suffix_budget = content_budget - prefix_budget
        prefix = cls._truncate_prefix(text, prefix_budget)
        if prefix.endswith("\n...[truncated]"):
            prefix = prefix.removesuffix("\n...[truncated]")

        low, high = 0, len(text)
        while low < high:
            middle = (low + high + 1) // 2
            if estimate_tokens(text[-middle:]) <= suffix_budget:
                low = middle
            else:
                high = middle - 1
        return prefix + marker + (text[-low:] if low else "")

    @classmethod
    def _trim_history(
        cls, history: List[Tuple[str, str]], max_tokens: int
    ) -> List[Tuple[str, str]]:
        if max_tokens <= 0:
            return []
        selected: List[Tuple[str, str]] = []
        remaining = max_tokens
        for role, content in reversed(history):
            cost = estimate_tokens(f"{role}: {content}\n")
            if cost <= remaining:
                selected.append((role, content))
                remaining -= cost
                continue
            role_cost = estimate_tokens(f"{role}: \n")
            partial = cls._truncate_prefix(content, remaining - role_cost)
            if partial:
                selected.append((role, partial))
            break
        selected.reverse()
        return selected

    def build(
        self,
        policy: Policy,
        history: List[Tuple[str, str]],
        user_input: str,
        memory_context: str,
        tool_instructions: str,
        ambient_reflection: str = "",
        somatic_state: str = "",
    ) -> BudgetedPrompt:
        max_tokens = self.max_body_tokens

        # Tool schemas are either retained whole or removed; partial JSON is harmful.
        tools = tool_instructions
        ambient = self._truncate_prefix(ambient_reflection, min(256, max_tokens // 8))
        somatic = self._truncate_prefix(somatic_state, min(128, max_tokens // 12))
        empty_with_tools = policy.generate_prompt(
            [], "", "", tools, ambient_reflection=ambient, somatic_state=somatic
        )
        if estimate_tokens(empty_with_tools) > int(max_tokens * 0.60):
            logger.warning("Tool catalogue omitted because it exceeds the atomic budget")
            tools = ""

        fixed_without_user = estimate_tokens(
            policy.generate_prompt(
                [], "", "", tools, ambient_reflection=ambient, somatic_state=somatic
            )
        )
        user_budget = max(64, max_tokens - fixed_without_user)
        fitted_user = self._truncate_middle(user_input, user_budget)
        base_prompt = policy.generate_prompt(
            [], fitted_user, "", tools,
            ambient_reflection=ambient,
            somatic_state=somatic,
        )

        if estimate_tokens(base_prompt) > max_tokens and tools:
            tools = ""
            fixed_without_user = estimate_tokens(
                policy.generate_prompt(
                    [], "", "", "", ambient_reflection=ambient, somatic_state=somatic
                )
            )
            fitted_user = self._truncate_middle(
                user_input, max(64, max_tokens - fixed_without_user)
            )
            base_prompt = policy.generate_prompt(
                [], fitted_user, "", "",
                ambient_reflection=ambient,
                somatic_state=somatic,
            )

        remaining = max(0, max_tokens - estimate_tokens(base_prompt))
        history_share, memory_share = ROUTE_SHARES.get(
            policy.name, ROUTE_SHARES["General Discussion"]
        )
        total_share = history_share + memory_share
        history_budget = int(remaining * history_share / total_share)
        memory_budget = remaining - history_budget
        fitted_history = self._trim_history(history, history_budget)
        fitted_memory = self._truncate_prefix(memory_context, memory_budget)

        prompt = policy.generate_prompt(
            fitted_history,
            fitted_user,
            fitted_memory,
            tools,
            ambient_reflection=ambient,
            somatic_state=somatic,
        )
        body_estimated = estimate_tokens(prompt)

        # Resolve estimator/formatting overhead while respecting route priority.
        for _ in range(4):
            if body_estimated <= max_tokens:
                break
            overflow = body_estimated - max_tokens + 8
            if policy.name == "Reflection" and fitted_history:
                current = estimate_tokens(
                    "\n".join(f"{role}: {content}" for role, content in fitted_history)
                )
                fitted_history = self._trim_history(
                    fitted_history, max(0, current - overflow)
                )
            elif fitted_memory:
                fitted_memory = self._truncate_prefix(
                    fitted_memory, max(0, estimate_tokens(fitted_memory) - overflow)
                )
            elif fitted_history:
                current = estimate_tokens(
                    "\n".join(f"{role}: {content}" for role, content in fitted_history)
                )
                fitted_history = self._trim_history(
                    fitted_history, max(0, current - overflow)
                )
            elif tools:
                tools = ""
            else:
                fitted_user = self._truncate_middle(
                    fitted_user, max(64, estimate_tokens(fitted_user) - overflow)
                )
            prompt = policy.generate_prompt(
                fitted_history,
                fitted_user,
                fitted_memory,
                tools,
                ambient_reflection=ambient,
                somatic_state=somatic,
            )
            body_estimated = estimate_tokens(prompt)

        estimated = body_estimated + self.seed_tokens

        logger.info(
            "Prompt budget route=%s estimated=%d/%d history=%d memory=%d tools=%s",
            policy.name,
            estimated,
            self.max_prompt_tokens,
            estimate_tokens(str(fitted_history)),
            estimate_tokens(fitted_memory),
            bool(tools),
        )
        return BudgetedPrompt(
            prompt=prompt,
            estimated_tokens=estimated,
            max_prompt_tokens=self.max_prompt_tokens,
            user_input=fitted_user,
            history=fitted_history,
            memory_context=fitted_memory,
            tool_instructions=tools,
            ambient_reflection=ambient,
            somatic_state=somatic,
            seed_tokens=self.seed_tokens,
        )
