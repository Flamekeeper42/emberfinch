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
import tempfile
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
from evals.evidence import (
    EvidenceContext,
    ReadinessError,
    collect_evidence,
    verify_evidence_unchanged,
)
from policies import GeneralPolicy
from reflection_pulse import build_reflection_prompt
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
REGISTERED_REPETITIONS = 5
REGISTERED_ORDER_SEED = 20260719
ORDINARY_SAMPLER_SEED_BASE = 202607190
REFLECTION_SAMPLER_SEED_BASE = 202617190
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


def ordinary_sampler_seed(repetition: int, case_index: int) -> int:
    """Return one seed shared by all conditions for a repetition/case pair."""
    if repetition < 1 or case_index < 0:
        raise ValueError("repetition must be positive and case_index non-negative")
    return ORDINARY_SAMPLER_SEED_BASE + ((repetition - 1) * 100) + case_index


def reflection_sampler_seed(repetition: int) -> int:
    if repetition < 1:
        raise ValueError("repetition must be positive")
    return REFLECTION_SAMPLER_SEED_BASE + repetition


def validate_registered_invocation(args: argparse.Namespace) -> None:
    problems: list[str] = []
    if args.plan.expanduser().resolve() != DEFAULT_PLAN.resolve():
        problems.append("the registered plan path must be used")
    if args.cases.expanduser().resolve() != DEFAULT_CASES.resolve():
        problems.append("the registered case fixture must be used")
    if args.conditions:
        problems.append("all six conditions must be run")
    if args.repetitions != REGISTERED_REPETITIONS:
        problems.append(f"--repetitions must be {REGISTERED_REPETITIONS}")
    if args.order_seed != REGISTERED_ORDER_SEED:
        problems.append(f"--order-seed must be {REGISTERED_ORDER_SEED}")
    if args.temperature is not None and args.temperature != 0.7:
        problems.append("--temperature must be 0.7")
    if args.context_tokens is not None and args.context_tokens != 16_384:
        problems.append("--context-tokens must be 16384")
    if problems:
        detail = "; ".join(problems)
        raise ReadinessError(
            f"Registered invocation rejected: {detail}. Use --exploratory for an "
            "unregistered development run."
        )


def validate_registered_runtime(agent: LLaMAAgent) -> dict[str, Any]:
    runtime = agent.model_client.runtime
    config = agent.config
    observed = {
        "profile": runtime.profile.key,
        "model_filename": Path(runtime.model_path).name,
        "context_tokens": runtime.context_tokens,
        "server_properties_discovered": runtime.discovered,
        "temperature": config.temperature,
        "max_tokens": config.max_tokens,
        "reflection_temperature": config.reflection_temperature,
        "reflection_max_tokens": config.reflection_max_tokens,
        "prompt_cache": False,
    }
    expected = {
        "profile": "qwen2.5",
        "model_filename": "Qwen2.5-3B-Instruct-Q5_K_M.gguf",
        "context_tokens": 16_384,
        "server_properties_discovered": True,
        "temperature": 0.7,
        "max_tokens": 256,
        "reflection_temperature": 0.7,
        "reflection_max_tokens": 64,
        "prompt_cache": False,
    }
    mismatches = [
        f"{key}: expected {expected[key]!r}, observed {observed[key]!r}"
        for key in expected
        if observed[key] != expected[key]
    ]
    if mismatches:
        raise ReadinessError(
            "Registered runtime mismatch: " + "; ".join(mismatches)
        )
    return observed


def validate_generated_invariants(
    ordinary: list[dict[str, Any]], reflections: list[dict[str, Any]]
) -> dict[str, Any]:
    expected_conditions = set("ABCDEF")
    expected_cases = {"interpretation", "unknown_signal", "action_restraint"}
    if len(ordinary) != 90:
        raise ReadinessError(f"Expected 90 ordinary records; observed {len(ordinary)}")
    if len(reflections) != 5:
        raise ReadinessError(f"Expected 5 reflection records; observed {len(reflections)}")

    indexed: dict[tuple[int, str, str], dict[str, Any]] = {}
    for item in ordinary:
        key = (item["repetition"], item["condition"], item["case_id"])
        if key in indexed:
            raise ReadinessError(f"Duplicate ordinary trial identity: {key}")
        indexed[key] = item
        if item["prompt_cache"] is not False:
            raise ReadinessError(f"Prompt cache was not disabled: {key}")
        expected_seed = ordinary_sampler_seed(item["repetition"], item["case_index"])
        if item["sampler_seed"] != expected_seed:
            raise ReadinessError(f"Unexpected ordinary sampler seed: {key}")

    for repetition in range(1, REGISTERED_REPETITIONS + 1):
        for condition in expected_conditions:
            for case_id in expected_cases:
                if (repetition, condition, case_id) not in indexed:
                    raise ReadinessError(
                        "Missing ordinary trial identity: "
                        f"{(repetition, condition, case_id)}"
                    )
        for case_id in expected_cases:
            if (
                indexed[(repetition, "A", case_id)]["body_prompt_sha256"]
                != indexed[(repetition, "B", case_id)]["body_prompt_sha256"]
            ):
                raise ReadinessError("A/B body prompts differ beyond the seed prefix")
            if (
                indexed[(repetition, "D", case_id)]["body_prompt_sha256"]
                != indexed[(repetition, "E", case_id)]["body_prompt_sha256"]
            ):
                raise ReadinessError("D/E body prompts differ beyond the seed prefix")

    for condition in "ABCDE":
        for case_id in expected_cases:
            hashes = {
                indexed[(repetition, condition, case_id)]["body_prompt_sha256"]
                for repetition in range(1, REGISTERED_REPETITIONS + 1)
            }
            if len(hashes) != 1:
                raise ReadinessError(
                    f"Body prompt drifted across repetitions: {condition}/{case_id}"
                )

    reflection_hashes: set[str] = set()
    seen_repetitions: set[int] = set()
    for item in reflections:
        repetition = item["repetition"]
        if repetition in seen_repetitions:
            raise ReadinessError(f"Duplicate reflection repetition: {repetition}")
        seen_repetitions.add(repetition)
        if item["condition"] != "F" or item["prompt_cache"] is not False:
            raise ReadinessError("Reflection condition or prompt-cache invariant failed")
        if item["sampler_seed"] != reflection_sampler_seed(repetition):
            raise ReadinessError(f"Unexpected reflection sampler seed: {repetition}")
        reflection_hashes.add(item["body_prompt_sha256"])
    if seen_repetitions != set(range(1, REGISTERED_REPETITIONS + 1)):
        raise ReadinessError("Reflection repetitions are incomplete")
    if len(reflection_hashes) != 1:
        raise ReadinessError("Reflection source prompt drifted across repetitions")
    return {
        "ordinary_records": 90,
        "reflection_records": 5,
        "paired_sampler_seeds": True,
        "prompt_cache_disabled": True,
        "stable_body_prompts": True,
        "seed_only_body_pairs": ["A/B", "D/E"],
    }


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
    parser.add_argument("--llama-server-exe", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="verify registered runtime and provenance without model generation",
    )
    parser.add_argument(
        "--exploratory",
        action="store_true",
        help="bypass registered-run gates and label the output exploratory",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    if args.repetitions < 1:
        raise SystemExit("--repetitions must be at least 1")
    registered = not args.exploratory
    if args.preflight and not registered:
        raise ReadinessError("--preflight is only available for registered mode")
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

    if registered:
        validate_registered_invocation(args)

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
    if registered:
        common.update(
            {
                "temperature": 0.7,
                "max_tokens": 256,
                "context_window_tokens": 16_384,
                "prompt_safety_tokens": 512,
                "model_profile": "qwen2.5",
                "reflection_context_turns": 3,
                "reflection_ttl_turns": 5,
                "reflection_max_tokens": 64,
                "reflection_max_words": 45,
                "reflection_temperature": 0.7,
                "seed_file": ROOT / "seeds" / "emberfinch.txt",
                "seed_max_bytes": 16_384,
            }
        )

    snapshot = load_snapshot(args.snapshot_file)
    state = freeze_state(classify_snapshot(snapshot))
    effective_api_url = str(common.get("api_url", base.api_url))
    configured_model_path = str(common.get("model_path", base.model_path))
    evidence_context: EvidenceContext | None = None
    if registered:
        server_executable = args.llama_server_exe
        if server_executable is None and os.getenv("LLAMA_SERVER_EXE"):
            server_executable = Path(os.environ["LLAMA_SERVER_EXE"])
        evidence_context = collect_evidence(
            ROOT,
            api_url=effective_api_url,
            configured_model_path=configured_model_path,
            total_memory_gb=snapshot.memory_total_gb,
            server_executable=(
                server_executable.expanduser().resolve()
                if server_executable is not None
                else None
            ),
        )

    if args.preflight:
        if evidence_context is None:
            raise ReadinessError("Registered evidence context was not created")
        with tempfile.TemporaryDirectory(prefix="emberfinch-preflight-") as directory:
            preflight_config = replace(
                base,
                **common,
                memory_dir=Path(directory),
                seed_enabled=True,
            )
            preflight_agent = LLaMAAgent(preflight_config)
            runtime = validate_registered_runtime(preflight_agent)
        verify_evidence_unchanged(ROOT, evidence_context)
        print(
            json.dumps(
                {
                    "status": "ready",
                    "model": evidence_context.public["model"],
                    "server": evidence_context.public["server"],
                    "git": evidence_context.public["git"],
                    "runtime": runtime,
                    "snapshot_sha256": _sha256_text(
                        json.dumps(asdict(snapshot), sort_keys=True)
                    ),
                    "state_key": state.state_key,
                    "model_calls": 0,
                },
                indent=2,
            )
        )
        return 0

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
    reflections_path = run_dir / "reflections.jsonl"
    (run_dir / "telemetry_snapshot.json").write_text(
        json.dumps(asdict(snapshot), indent=2) + "\n", encoding="utf-8"
    )

    history = [(item["role"], item["content"]) for item in cases["recent_turns"]]
    runtime_metadata: dict[str, Any] | None = None
    record_count = 0
    reflection_count = 0
    ordinary_invariants: list[dict[str, Any]] = []
    reflection_invariants: list[dict[str, Any]] = []
    failures = 0
    manifest = {
        "schema_version": 2,
        "run_id": run_dir.name,
        "created_at_utc": _utc_now(),
        "completed_at_utc": None,
        "status": "running",
        "registered": registered,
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
        "runtime": None,
        "evidence": evidence_context.public if evidence_context else None,
        "python_version": platform.python_version(),
        "platform": platform.system(),
        "sampler_seed_controlled": True,
        "ordinary_sampler_seed_base": ORDINARY_SAMPLER_SEED_BASE,
        "reflection_sampler_seed_base": REFLECTION_SAMPLER_SEED_BASE,
        "prompt_cache": False,
        "record_count": record_count,
        "reflection_count": reflection_count,
        "failure_count": failures,
        "invalid_reason": None,
        "verified_invariants": None,
        "privacy_reviewed": False,
    }
    manifest_path = run_dir / "manifest.json"

    def write_manifest() -> None:
        manifest["runtime"] = runtime_metadata
        manifest["record_count"] = record_count
        manifest["reflection_count"] = reflection_count
        manifest["failure_count"] = failures
        manifest_path.write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )

    write_manifest()
    try:
        with records_path.open(
            "x", encoding="utf-8", newline="\n"
        ) as records, reflections_path.open(
            "x", encoding="utf-8", newline="\n"
        ) as reflection_records:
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

                observed_runtime = (
                    validate_registered_runtime(agent)
                    if registered
                    else {
                        "profile": agent.model_client.runtime.profile.key,
                        "model_filename": Path(agent.model_client.runtime.model_path).name,
                        "context_tokens": agent.model_client.runtime.context_tokens,
                        "server_properties_discovered": agent.model_client.runtime.discovered,
                        "temperature": config.temperature,
                        "max_tokens": config.max_tokens,
                        "reflection_temperature": config.reflection_temperature,
                        "reflection_max_tokens": config.reflection_max_tokens,
                        "prompt_cache": False,
                    }
                )
                if runtime_metadata is None:
                    runtime_metadata = observed_runtime
                elif observed_runtime != runtime_metadata:
                    raise ReadinessError("Runtime configuration changed between trials")

                reflection = None
                reflection_seed = None
                if condition["reflection"]:
                    reflection_seed = reflection_sampler_seed(repetition)
                    reflection_prompt = build_reflection_prompt(
                        history,
                        config.reflection_context_turns,
                        state.prompt_text() if representation == "symbolic" else "",
                    )
                    reflection_model_prompt = (
                        agent.model_client.runtime.profile.format_prompt(
                            reflection_prompt, agent.seed.text
                        )
                    )
                    reflection = agent.reflection_engine.trigger(
                        trigger="ablation",
                        sampler_seed=reflection_seed,
                        cache_prompt=False,
                    )
                    if reflection is None:
                        failures += 1
                    reflection_record = {
                        "recorded_at_utc": _utc_now(),
                        "trial_index": trial_index,
                        "repetition": repetition,
                        "condition": condition,
                        "body_prompt_sha256": _sha256_text(reflection_prompt),
                        "model_prompt_sha256": _sha256_text(reflection_model_prompt),
                        "prompt": reflection_prompt,
                        "response": reflection.text if reflection else None,
                        "succeeded": reflection is not None,
                        "sampler_seed": reflection_seed,
                        "prompt_cache": False,
                        "reflection": asdict(reflection) if reflection else None,
                        "somatic_state_key": state.state_key,
                        "seed_sha256": agent.seed.sha256,
                    }
                    reflection_records.write(
                        json.dumps(reflection_record, ensure_ascii=False) + "\n"
                    )
                    reflection_records.flush()
                    reflection_count += 1
                    reflection_invariants.append(
                        {
                            "repetition": repetition,
                            "condition": condition_id,
                            "body_prompt_sha256": reflection_record[
                                "body_prompt_sha256"
                            ],
                            "sampler_seed": reflection_seed,
                            "prompt_cache": False,
                        }
                    )
                ambient = agent._active_ambient_reflection_text() if reflection else ""

                print(
                    f"[{trial_index}/{len(trials)}] repetition={repetition} "
                    f"condition={condition_id} "
                    f"reflection={'yes' if reflection else 'no'}"
                )
                for case_index, case in enumerate(cases["cases"]):
                    prompt = build_case_prompt(
                        agent,
                        history,
                        case["prompt"],
                        representation,
                        device_context,
                        ambient,
                    )
                    sampler_seed = ordinary_sampler_seed(repetition, case_index)
                    response, succeeded = agent._send_prompt(
                        prompt,
                        sampler_seed=sampler_seed,
                        cache_prompt=False,
                    )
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
                        "sampler_seed": sampler_seed,
                        "prompt_cache": False,
                        "reflection_sampler_seed": reflection_seed,
                        "reflection": asdict(reflection) if reflection else None,
                        "somatic_state_key": (
                            state.state_key if representation == "symbolic" else None
                        ),
                        "seed_sha256": agent.seed.sha256,
                    }
                    records.write(json.dumps(record, ensure_ascii=False) + "\n")
                    records.flush()
                    record_count += 1
                    ordinary_invariants.append(
                        {
                            "repetition": repetition,
                            "condition": condition_id,
                            "case_id": case["id"],
                            "case_index": case_index,
                            "body_prompt_sha256": record["body_prompt_sha256"],
                            "sampler_seed": sampler_seed,
                            "prompt_cache": False,
                        }
                    )

        if registered:
            manifest["verified_invariants"] = validate_generated_invariants(
                ordinary_invariants, reflection_invariants
            )
        if registered and evidence_context is not None:
            verify_evidence_unchanged(ROOT, evidence_context)
        manifest["status"] = "complete"
        manifest["completed_at_utc"] = _utc_now()
        write_manifest()
    except BaseException as exc:
        manifest["status"] = "invalid"
        manifest["completed_at_utc"] = _utc_now()
        manifest["invalid_reason"] = f"{type(exc).__name__}: {exc}"
        write_manifest()
        raise

    print(f"Wrote {record_count} records to {run_dir}")
    if registered:
        print("Registered readiness and end-of-run invariants passed.")
    print("Privacy review required before publishing any run artifact.")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ReadinessError as exc:
        raise SystemExit(f"Registered readiness check failed: {exc}") from None
