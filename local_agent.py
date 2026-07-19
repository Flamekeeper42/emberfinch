# SPDX-FileCopyrightText: 2026 St John Rutherford
# SPDX-License-Identifier: Apache-2.0

"""CLI entry point and backward-compatible public API for the local agent."""

from __future__ import annotations

import argparse
import logging
import os
import signal
from dataclasses import replace
from pathlib import Path
from typing import Any

from agent_config import AgentConfig
from agent_core import LLaMAAgent, TOOL_CATALOGUE, call_tool
from agent_http import serve_http
from agent_memory import VectorMemoryManager
from agent_seed import ArchetypeSeed
from policies import (
    EnhancedSemanticRouter,
    BuilderPolicy,
    GeneralPolicy,
    PlanningPolicy,
    PlayfulPolicy,
    Policy,
    ReflectionPolicy,
)
from reflection_pulse import AmbientReflection, ReflectionPulseEngine
from somatic_state import (
    DeviceSnapshot,
    SomaticMonitor,
    SomaticState,
    classify_snapshot,
    collect_device_snapshot,
    format_raw_snapshot,
)

__all__ = [
    "AgentConfig",
    "ArchetypeSeed",
    "AmbientReflection",
    "BuilderPolicy",
    "EnhancedSemanticRouter",
    "GeneralPolicy",
    "LLaMAAgent",
    "PlanningPolicy",
    "PlayfulPolicy",
    "Policy",
    "ReflectionPolicy",
    "ReflectionPulseEngine",
    "DeviceSnapshot",
    "SomaticMonitor",
    "SomaticState",
    "TOOL_CATALOGUE",
    "VectorMemoryManager",
    "call_tool",
    "main",
    "serve_http",
]

logger = logging.getLogger(__name__)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Cross-platform local llama.cpp agent")
    parser.add_argument("--api-url", help="llama.cpp completion endpoint")
    parser.add_argument("--model-path", help="active GGUF path, used for profile detection")
    parser.add_argument(
        "--model-profile",
        help="model compatibility profile (default: infer from model filename)",
    )
    parser.add_argument(
        "--role", choices=("assistant", "builder"), help="agent behavior profile"
    )
    parser.add_argument(
        "--tools", choices=("auto", "on", "off"), help="tool availability override"
    )
    parser.add_argument(
        "--reflection-pulse",
        action="store_true",
        help="enable idle ambient reflections for this run",
    )
    parser.add_argument(
        "--reflect-once",
        action="store_true",
        help="generate one ambient reflection from persisted recent turns and exit",
    )
    parser.add_argument(
        "--no-somatic-monitor",
        action="store_true",
        help="disable periodic symbolic device-state updates for this run",
    )
    parser.add_argument(
        "--somatic-once",
        action="store_true",
        help="print one raw and symbolic device-state sample without calling the model",
    )
    parser.add_argument("--memory-dir", type=Path, help="persistent-memory directory")
    parser.add_argument("--seed-file", type=Path, help="archetype seed text file")
    parser.add_argument(
        "--no-seed",
        action="store_true",
        help="disable the archetype seed for this run",
    )
    parser.add_argument("--context-tokens", type=int, help="llama-server context size")
    parser.add_argument("--prompt-safety-tokens", type=int, help="extra reserved context")
    parser.add_argument(
        "--no-vector-memory",
        action="store_true",
        help="avoid Torch/FAISS and use lexical retrieval",
    )
    parser.add_argument("--serve", action="store_true", help="serve POST /chat")
    parser.add_argument("--host", default=os.getenv("AGENT_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.getenv("AGENT_PORT", "8082")))
    parser.add_argument("--log-level", default=os.getenv("AGENT_LOG_LEVEL", "INFO"))
    return parser.parse_args()


def _load_config(args: argparse.Namespace) -> AgentConfig:
    config = AgentConfig.from_env()
    overrides = {}
    if args.api_url:
        overrides["api_url"] = args.api_url.strip()
    if args.model_path:
        overrides["model_path"] = args.model_path.strip()
    if args.model_profile:
        overrides["model_profile"] = args.model_profile.strip().casefold()
    if args.role:
        overrides["agent_role"] = args.role
    if args.tools:
        overrides["tools_mode"] = args.tools
    if args.reflection_pulse:
        overrides["reflection_pulse_enabled"] = True
    if args.no_somatic_monitor:
        overrides["somatic_monitor_enabled"] = False
    if args.memory_dir:
        overrides["memory_dir"] = args.memory_dir.expanduser().resolve()
    if args.seed_file:
        overrides["seed_file"] = args.seed_file.expanduser().resolve()
    if args.no_seed:
        overrides["seed_enabled"] = False
    if args.context_tokens is not None:
        overrides["context_window_tokens"] = args.context_tokens
    if args.prompt_safety_tokens is not None:
        overrides["prompt_safety_tokens"] = args.prompt_safety_tokens
    if args.no_vector_memory:
        overrides["vector_memory"] = False
    return replace(config, **overrides) if overrides else config


def _run_cli(agent: LLaMAAgent) -> int:
    shutting_down = False

    def save_and_stop(*_: Any) -> None:
        nonlocal shutting_down
        shutting_down = True

    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, save_and_stop)

    print("Agent Ready. Type 'quit' to exit.")
    while not shutting_down:
        try:
            user = input("\nYou: ")
            if user.strip().lower() in {"quit", "exit"}:
                break
            print(f"Bot: {agent.chat(user)}")
        except (EOFError, KeyboardInterrupt):
            break
        except Exception:
            logger.exception("Unexpected chat failure")
            print(f"Error: check that llama.cpp is running at {agent.config.api_url}")

    print("Saving memory and exiting...")
    saved = agent.memory_manager.save_persistent_memory()
    print("Goodbye!" if saved else "Goodbye! Warning: memory could not be saved.")
    return 0 if saved else 1


def main() -> int:
    args = _parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        config = _load_config(args)
    except (OSError, TypeError, ValueError) as exc:
        logger.error("Could not load configuration: %s", exc)
        return 2

    if args.somatic_once:
        snapshot = collect_device_snapshot()
        state = classify_snapshot(snapshot)
        print("Raw device telemetry:")
        print(format_raw_snapshot(snapshot))
        print("\nSymbolic somatic state:")
        print(state.prompt_text())
        return 0

    try:
        agent = LLaMAAgent(config)
    except (OSError, TypeError, ValueError) as exc:
        logger.error("Could not initialize agent: %s", exc)
        return 2

    print(f"API endpoint: {config.api_url}")
    print(f"Memory directory: {config.memory_dir}")
    print(
        "Model profile: "
        f"{agent.model_client.runtime.profile.key} "
        f"({agent.model_client.runtime.context_tokens} context tokens, "
        f"tools {'on' if agent.tools_enabled else 'off'})"
    )
    print(f"Agent role: {config.agent_role}")
    print(
        "Archetype seed: "
        + (
            f"{agent.seed.name} ({agent.seed.sha256[:12]})"
            if agent.seed.sha256
            else "disabled"
        )
    )
    print(
        "Ambient reflection pulse: "
        + ("enabled" if config.reflection_pulse_enabled else "disabled")
    )
    print(
        "Somatic monitor: "
        + ("enabled" if config.somatic_monitor_enabled else "disabled")
    )
    if args.reflect_once:
        if config.somatic_monitor_enabled:
            agent.somatic_monitor.sample()
        record = agent.reflection_engine.trigger(trigger="manual")
        if record is None:
            print("No reflection generated; at least one complete recent turn is required.")
            return 1
        print(f"Ambient reflection: {record.text}")
        return 0

    agent.somatic_monitor.start()
    agent.reflection_engine.start()
    try:
        if not args.serve:
            return _run_cli(agent)
        serve_http(agent, args.host, args.port)
    except (OSError, ValueError) as exc:
        logger.error("Could not start HTTP server: %s", exc)
        return 2
    finally:
        agent.reflection_engine.stop()
        agent.somatic_monitor.stop()
        agent.memory_manager.save_persistent_memory()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
