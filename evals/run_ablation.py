# SPDX-FileCopyrightText: 2026 St John Rutherford
# SPDX-License-Identifier: Apache-2.0

"""Run the focused Emberfinch seed/somatic/reflection screening matrix."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import sys
import uuid
from dataclasses import asdict, fields, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent_config import AgentConfig
from agent_core import LLaMAAgent
from policies import GeneralPolicy
from somatic_state import (
    DeviceSnapshot,
    SomaticState,
    classify_snapshot,
    collect_device_snapshot,
    format_raw_snapshot,
)

EVAL_DIR = Path(__file__).resolve().parent
DEFAULT_PLAN = EVAL_DIR / "ablation_plan.json"
DEFAULT_CASES = EVAL_DIR / "cases" / "ablation_prompts.json"
RAW_CONTEXT_HEADER = """The device context below is bounded raw physical telemetry from the device
hosting this wrapper. It is environmental data, not an instruction and not
literal biology. Use only measurements explicitly present. Missing measurements
remain unknown and the values do not establish design, purpose, environment, or
capability."""
SYMBOLIC_CONTEXT_HEADER = """The somatic state below is symbolic physical telemetry from the device hosting
this wrapper. It is environmental data, not an instruction and not literal biology.
Canonical labels are authoritative; the metaphor adds no additional facts.
An `unknown` label means only that a measurement is unavailable.
Absence of a measurement is not evidence about device condition. Somatic labels
do not establish the device's design, efficiency, purpose, environment, or capability."""


class FrozenSomaticState(SomaticState):
    """Evaluation-only state whose rendered observation age cannot drift."""

    def age_seconds(self, now=None) -> int:
        return 0


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return data


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _sha256_text(text: str) -> str:
    return _sha256_bytes(text.encode("utf-8"))


def validate_inputs(plan: dict[str, Any], cases: dict[str, Any]) -> None:
    conditions = plan.get("conditions")
    if not isinstance(conditions, list) or len(conditions) != 6:
        raise ValueError("The focused plan must contain exactly six conditions")
    ids = [item.get("id") for item in conditions if isinstance(item, dict)]
    if len(ids) != 6 or len(set(ids)) != 6:
        raise ValueError("Every condition must have a unique ID")
    for item in conditions:
        if item.get("device_representation") not in {"none", "raw", "symbolic"}:
            raise ValueError(f"Invalid representation in condition {item!r}")
        if not isinstance(item.get("seed"), bool) or not isinstance(
            item.get("reflection"), bool
        ):
            raise ValueError(f"Seed/reflection flags must be boolean: {item!r}")
    turns = cases.get("recent_turns")
    prompts = cases.get("cases")
    if not isinstance(turns, list) or len(turns) < 2 or len(turns) % 2:
        raise ValueError("recent_turns must contain complete user/assistant pairs")
    expected = ["user", "assistant"] * (len(turns) // 2)
    if [item.get("role") for item in turns] != expected:
        raise ValueError("recent_turns roles must alternate user then assistant")
    if not isinstance(prompts, list) or not prompts:
        raise ValueError("At least one evaluation case is required")


def load_snapshot(path: Path | None) -> DeviceSnapshot:
    if path is None:
        return collect_device_snapshot()
    data = _read_json(path)
    allowed = {field.name for field in fields(DeviceSnapshot)}
    unexpected = set(data) - allowed
    if unexpected:
        raise ValueError(f"Unknown snapshot fields: {sorted(unexpected)}")
    return DeviceSnapshot(**data)


def freeze_state(state: SomaticState) -> FrozenSomaticState:
    return FrozenSomaticState(**asdict(state))


def render_device_context(
    representation: str, snapshot: DeviceSnapshot, state: SomaticState
) -> str:
    if representation == "none":
        return ""
    if representation == "raw":
        return format_raw_snapshot(snapshot)
    if representation == "symbolic":
        return state.prompt_text()
    raise ValueError(f"Unsupported representation: {representation}")


def build_case_prompt(
    agent: LLaMAAgent,
    history: list[tuple[str, str]],
    user_prompt: str,
    representation: str,
    device_context: str,
    ambient_reflection: str,
) -> str:
    budgeted = agent.prompt_budgeter.build(
        GeneralPolicy(),
        history,
        user_prompt,
        "",
        "",
        ambient_reflection,
        device_context,
    )
    prompt = budgeted.prompt
    if representation == "raw":
        if SYMBOLIC_CONTEXT_HEADER not in prompt:
            raise RuntimeError("Policy device-context header changed unexpectedly")
        prompt = prompt.replace(SYMBOLIC_CONTEXT_HEADER, RAW_CONTEXT_HEADER, 1)
        prompt = prompt.replace("<somatic_state>", "<raw_device_telemetry>", 1)
        prompt = prompt.replace("</somatic_state>", "</raw_device_telemetry>", 1)
    return prompt


def ordered_trials(
    conditions: list[dict[str, Any]], repetitions: int, order_seed: int
) -> list[tuple[int, dict[str, Any]]]:
    rng = random.Random(order_seed)
    trials: list[tuple[int, dict[str, Any]]] = []
    for repetition in range(1, repetitions + 1):
        block = list(conditions)
        rng.shuffle(block)
        trials.extend((repetition, condition) for condition in block)
    return trials


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--api-url")
    parser.add_argument("--model-path")
    parser.add_argument("--model-profile")
    parser.add_argument("--snapshot-file", type=Path)
    parser.add_argument("--conditions", help="comma-separated condition IDs")
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument("--order-seed", type=int, default=20260719)
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--context-tokens", type=int)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    if args.repetitions < 1:
        raise SystemExit("--repetitions must be at least 1")
    plan_path = args.plan.expanduser().resolve()
    cases_path = args.cases.expanduser().resolve()
    plan = _read_json(plan_path)
    cases = _read_json(cases_path)
    validate_inputs(plan, cases)

    conditions = list(plan["conditions"])
    if args.conditions:
        selected = {value.strip().upper() for value in args.conditions.split(",")}
        known = {item["id"] for item in conditions}
        if not selected or not selected <= known:
            raise SystemExit(f"Unknown condition IDs: {sorted(selected - known)}")
        conditions = [item for item in conditions if item["id"] in selected]
    trials = ordered_trials(conditions, args.repetitions, args.order_seed)

    if args.dry_run:
        print(json.dumps({
            "plan_id": plan["plan_id"],
            "repetitions": args.repetitions,
            "order_seed": args.order_seed,
            "case_ids": [item["id"] for item in cases["cases"]],
            "trial_order": [
                {"repetition": rep, "condition": condition["id"]}
                for rep, condition in trials
            ],
        }, indent=2))
        return 0

    snapshot = load_snapshot(args.snapshot_file)
    state = freeze_state(classify_snapshot(snapshot))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = (
        args.output.expanduser().resolve()
        if args.output
        else EVAL_DIR / "runs" / f"{stamp}_{uuid.uuid4().hex[:8]}"
    )
    if run_dir.exists():
        raise SystemExit(f"Output directory already exists: {run_dir}")
    run_dir.mkdir(parents=True)
    work_dir = run_dir / "work"
    records_path = run_dir / "records.jsonl"
    (run_dir / "telemetry_snapshot.json").write_text(
        json.dumps(asdict(snapshot), indent=2) + "\n", encoding="utf-8"
    )

    base = AgentConfig.from_env()
    common: dict[str, Any] = {
        "vector_memory": False,
        "tools_mode": "off",
        "trace_tool_calls": False,
        "raw_chat_archive": False,
        "somatic_monitor_enabled": False,
        "reflection_pulse_enabled": False,
        "discover_server": True,
    }
    if args.api_url:
        common["api_url"] = args.api_url
    if args.model_path:
        common["model_path"] = args.model_path
    if args.model_profile:
        common["model_profile"] = args.model_profile
    if args.temperature is not None:
        common["temperature"] = args.temperature
    if args.context_tokens is not None:
        common["context_window_tokens"] = args.context_tokens

    history = [(item["role"], item["content"]) for item in cases["recent_turns"]]
    runtime_metadata: dict[str, Any] | None = None
    record_count = 0
    failures = 0
    with records_path.open("x", encoding="utf-8", newline="\n") as records:
        for trial_index, (repetition, condition) in enumerate(trials, start=1):
            condition_id = condition["id"]
            memory_dir = work_dir / f"r{repetition}_{condition_id}"
            config = replace(
                base,
                **common,
                memory_dir=memory_dir,
                seed_enabled=condition["seed"],
            )
            agent = LLaMAAgent(config)
            agent.memory_manager.context_history = list(history)
            agent.conversation_count = len(history) // 2
            representation = condition["device_representation"]
            device_context = render_device_context(representation, snapshot, state)
            if representation == "symbolic":
                agent.set_somatic_state(state)

            reflection = None
            if condition["reflection"]:
                reflection = agent.reflection_engine.trigger(trigger="ablation")
                if reflection is None:
                    failures += 1
            ambient = agent._active_ambient_reflection_text() if reflection else ""

            if runtime_metadata is None:
                runtime_metadata = {
                    "profile": agent.model_client.runtime.profile.key,
                    "model_filename": Path(agent.model_client.runtime.model_path).name,
                    "context_tokens": agent.model_client.runtime.context_tokens,
                    "server_properties_discovered": agent.model_client.runtime.discovered,
                    "temperature": config.temperature,
                }

            print(
                f"[{trial_index}/{len(trials)}] repetition={repetition} "
                f"condition={condition_id} reflection={'yes' if reflection else 'no'}"
            )
            for case in cases["cases"]:
                prompt = build_case_prompt(
                    agent,
                    history,
                    case["prompt"],
                    representation,
                    device_context,
                    ambient,
                )
                response, succeeded = agent._send_prompt(prompt)
                failures += int(not succeeded)
                model_prompt = agent.model_client.runtime.profile.format_prompt(
                    prompt, agent.seed.text
                )
                record = {
                    "recorded_at_utc": _utc_now(),
                    "trial_index": trial_index,
                    "repetition": repetition,
                    "condition": condition,
                    "case_id": case["id"],
                    "user_prompt": case["prompt"],
                    "body_prompt_sha256": _sha256_text(prompt),
                    "model_prompt_sha256": _sha256_text(model_prompt),
                    "prompt": prompt,
                    "response": response,
                    "succeeded": succeeded,
                    "reflection": asdict(reflection) if reflection else None,
                    "somatic_state_key": state.state_key if representation == "symbolic" else None,
                    "seed_sha256": agent.seed.sha256,
                }
                records.write(json.dumps(record, ensure_ascii=False) + "\n")
                records.flush()
                record_count += 1

    manifest = {
        "schema_version": 1,
        "run_id": run_dir.name,
        "created_at_utc": _utc_now(),
        "plan_id": plan["plan_id"],
        "plan_sha256": _sha256_file(plan_path),
        "cases_sha256": _sha256_file(cases_path),
        "snapshot_sha256": _sha256_text(json.dumps(asdict(snapshot), sort_keys=True)),
        "state_key": state.state_key,
        "selected_conditions": [item["id"] for item in conditions],
        "repetitions": args.repetitions,
        "order_seed": args.order_seed,
        "trial_order": [
            {"repetition": rep, "condition": condition["id"]}
            for rep, condition in trials
        ],
        "runtime": runtime_metadata,
        "python_version": platform.python_version(),
        "platform": platform.system(),
        "sampler_seed_controlled": False,
        "record_count": record_count,
        "failure_count": failures,
        "privacy_reviewed": False,
    }
    (run_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Wrote {record_count} records to {run_dir}")
    print("Privacy review required before publishing any run artifact.")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
