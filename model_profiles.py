# SPDX-FileCopyrightText: 2026 St John Rutherford
# SPDX-License-Identifier: Apache-2.0

"""Model-family compatibility profiles for raw llama.cpp completions."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Optional


@dataclass(frozen=True)
class ModelProfile:
    """Prompt syntax and conservative defaults for a model family."""

    key: str
    display_name: str
    prompt_style: str
    context_limit: Optional[int]
    recommended_context: int
    default_tools: bool = True

    def format_prompt(self, prompt: str, system_prompt: str = "") -> str:
        """Apply the instruction envelope expected by the model family."""
        body = prompt.strip()
        system = system_prompt.strip()
        if body.endswith("Assistant:"):
            body = body[: -len("Assistant:")].rstrip()

        if self.prompt_style == "chatml":
            system_message = (
                f"<|im_start|>system\n{system}<|im_end|>\n" if system else ""
            )
            return (
                system_message
                + "<|im_start|>user\n"
                f"{body}<|im_end|>\n"
                "<|im_start|>assistant\n"
            )
        if self.prompt_style == "mistral-inst":
            instruction = f"{system}\n\n{body}" if system else body
            return f"<s>[INST] {instruction} [/INST]"
        if self.prompt_style == "phi2":
            instruction = f"{system}\n\n{body}" if system else body
            return f"Instruct: {instruction}\nOutput:"
        if self.prompt_style == "wizardcoder":
            instruction = f"{system}\n\n{body}" if system else body
            return (
                "Below is an instruction that describes a task. Write a response "
                "that appropriately completes the request.\n\n"
                f"### Instruction:\n{instruction}\n\n### Response:\n"
            )
        return f"{system}\n\n{prompt}" if system else prompt

    @property
    def stop_sequences(self) -> tuple[str, ...]:
        """Family-specific stops in addition to the wrapper's generic stops."""
        if self.prompt_style == "chatml":
            return ("<|im_end|>", "<|im_start|>")
        if self.prompt_style == "mistral-inst":
            return ("</s>", "[INST]")
        if self.prompt_style == "phi2":
            return ("\nInstruct:",)
        if self.prompt_style == "wizardcoder":
            return ("\n### Instruction:",)
        return ()


PROFILES: Dict[str, ModelProfile] = {
    "generic": ModelProfile(
        "generic", "Generic completion model", "raw", None, 4_096
    ),
    "qwen2.5": ModelProfile(
        "qwen2.5", "Qwen 2.5 Instruct/Coder", "chatml", 32_768, 16_384
    ),
    "nous-hermes": ModelProfile(
        "nous-hermes", "Nous Hermes ChatML", "chatml", 32_768, 16_384
    ),
    "openhermes": ModelProfile(
        "openhermes", "OpenHermes ChatML", "chatml", 32_768, 16_384
    ),
    "mistral-instruct": ModelProfile(
        "mistral-instruct", "Mistral Instruct", "mistral-inst", 32_768, 16_384
    ),
    "phi2": ModelProfile(
        "phi2", "Phi-2", "phi2", 2_048, 2_048, default_tools=False
    ),
    "wizardcoder": ModelProfile(
        "wizardcoder", "WizardCoder", "wizardcoder", 16_384, 16_384
    ),
    "chatml": ModelProfile(
        "chatml", "Generic ChatML", "chatml", None, 8_192
    ),
}


def profile_keys() -> Iterable[str]:
    return PROFILES.keys()


def infer_profile_key(model_path: str = "", chat_template: str = "") -> str:
    """Infer a profile from a GGUF filename and optional server template."""
    name = Path(model_path).name.casefold()
    if "qwen" in name:
        return "qwen2.5"
    if "wizardcoder" in name:
        return "wizardcoder"
    if "nous-hermes" in name or "nous_hermes" in name:
        return "nous-hermes"
    if "openhermes" in name or "open-hermes" in name:
        return "openhermes"
    if "phi-2" in name or "phi2" in name:
        return "phi2"
    if "mistral" in name and "instruct" in name:
        return "mistral-instruct"

    template = chat_template.casefold()
    if "<|im_start|>" in template:
        return "chatml"
    if "[inst]" in template:
        return "mistral-instruct"
    return "generic"


def resolve_model_profile(
    requested: str = "auto", model_path: str = "", chat_template: str = ""
) -> ModelProfile:
    """Resolve an explicit profile or infer one when ``requested`` is auto."""
    key = requested.strip().casefold() or "auto"
    if key == "auto":
        key = infer_profile_key(model_path, chat_template)
    try:
        return PROFILES[key]
    except KeyError as exc:
        choices = ", ".join(["auto", *PROFILES])
        raise ValueError(f"Unknown model profile {requested!r}; choose one of: {choices}") from exc


def _main() -> int:
    parser = argparse.ArgumentParser(description="Inspect a local-agent model profile")
    parser.add_argument("--model", default="", help="GGUF path or filename")
    parser.add_argument("--profile", default="auto", help="explicit profile override")
    parser.add_argument(
        "--field",
        choices=("key", "name", "prompt_style", "recommended_context", "context_limit", "default_tools"),
        help="print only one machine-readable field",
    )
    args = parser.parse_args()
    profile = resolve_model_profile(args.profile, args.model)
    fields = {
        "key": profile.key,
        "name": profile.display_name,
        "prompt_style": profile.prompt_style,
        "recommended_context": profile.recommended_context,
        "context_limit": profile.context_limit or "unknown",
        "default_tools": str(profile.default_tools).lower(),
    }
    if args.field:
        print(fields[args.field])
    else:
        for key, value in fields.items():
            print(f"{key}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
