# SPDX-FileCopyrightText: 2026 St John Rutherford
# SPDX-License-Identifier: Apache-2.0

import contextlib
import io
import json
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from evals.blind_review import create_blind_package
from evals.evidence import (
    EvidenceContext,
    ReadinessError,
    REGISTERED_HASHES,
    verify_registered_files,
)
from evals.run_ablation import (
    DEFAULT_CASES,
    DEFAULT_PLAN,
    RAW_CONTEXT_HEADER,
    ROOT,
    SYMBOLIC_CONTEXT_HEADER,
    freeze_state,
    ordinary_sampler_seed,
    ordered_trials,
    reflection_sampler_seed,
    render_device_context,
    main as run_ablation_main,
    validate_generated_invariants,
    validate_inputs,
)
from somatic_state import DeviceSnapshot, classify_snapshot


class AblationTests(unittest.TestCase):
    def setUp(self):
        self.plan = json.loads(DEFAULT_PLAN.read_text(encoding="utf-8"))
        self.cases = json.loads(DEFAULT_CASES.read_text(encoding="utf-8"))

    def test_focused_matrix_is_valid(self):
        validate_inputs(self.plan, self.cases)
        conditions = {item["id"]: item for item in self.plan["conditions"]}
        self.assertEqual(set(conditions), set("ABCDEF"))
        self.assertEqual(conditions["C"]["device_representation"], "raw")
        self.assertEqual(conditions["D"]["device_representation"], "symbolic")
        self.assertTrue(conditions["F"]["reflection"])

    def test_order_is_blocked_randomized_and_repeatable(self):
        first = ordered_trials(self.plan["conditions"], 3, 42)
        second = ordered_trials(self.plan["conditions"], 3, 42)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 18)
        for repetition in range(1, 4):
            block = [item["id"] for rep, item in first if rep == repetition]
            self.assertEqual(set(block), set("ABCDEF"))

    def test_sampler_seeds_are_paired_by_repetition_and_case(self):
        self.assertEqual(ordinary_sampler_seed(1, 0), ordinary_sampler_seed(1, 0))
        self.assertNotEqual(ordinary_sampler_seed(1, 0), ordinary_sampler_seed(1, 1))
        self.assertNotEqual(ordinary_sampler_seed(1, 0), ordinary_sampler_seed(2, 0))
        self.assertNotEqual(reflection_sampler_seed(1), reflection_sampler_seed(2))
        self.assertNotEqual(reflection_sampler_seed(1), ordinary_sampler_seed(1, 0))

    def test_registered_inputs_are_hash_locked(self):
        observed = verify_registered_files(ROOT)
        self.assertEqual(observed, REGISTERED_HASHES)

    def test_registered_output_invariants_are_enforced(self):
        case_ids = ["interpretation", "unknown_signal", "action_restraint"]
        ordinary = []
        body_group = {
            "A": "none",
            "B": "none",
            "C": "raw",
            "D": "symbolic",
            "E": "symbolic",
            "F": "reflection",
        }
        for repetition in range(1, 6):
            for condition in "ABCDEF":
                for case_index, case_id in enumerate(case_ids):
                    stable_part = (
                        f"{body_group[condition]}-{case_id}"
                        if condition != "F"
                        else f"reflection-{repetition}-{case_id}"
                    )
                    ordinary.append(
                        {
                            "repetition": repetition,
                            "condition": condition,
                            "case_id": case_id,
                            "case_index": case_index,
                            "body_prompt_sha256": stable_part,
                            "sampler_seed": ordinary_sampler_seed(
                                repetition, case_index
                            ),
                            "prompt_cache": False,
                        }
                    )
        reflections = [
            {
                "repetition": repetition,
                "condition": "F",
                "body_prompt_sha256": "stable-reflection-source",
                "sampler_seed": reflection_sampler_seed(repetition),
                "prompt_cache": False,
            }
            for repetition in range(1, 6)
        ]
        result = validate_generated_invariants(ordinary, reflections)
        self.assertTrue(result["paired_sampler_seeds"])
        ordinary[0]["prompt_cache"] = True
        with self.assertRaisesRegex(ReadinessError, "Prompt cache"):
            validate_generated_invariants(ordinary, reflections)

    def test_raw_and_symbolic_context_share_one_snapshot(self):
        snapshot = DeviceSnapshot(
            observed_at=datetime.now(timezone.utc).isoformat(),
            memory_percent=50.0,
            battery_percent=80,
            external_power=False,
            charging=False,
            temperature_celsius=55.0,
            temperature_source="fixture",
        )
        state = freeze_state(classify_snapshot(snapshot))
        raw = render_device_context("raw", snapshot, state)
        symbolic = render_device_context("symbolic", snapshot, state)
        self.assertIn("Memory: 50.0%", raw)
        self.assertIn("representation=symbolic_device_telemetry", symbolic)
        self.assertIn("age_seconds=0", symbolic)
        self.assertEqual(symbolic, render_device_context("symbolic", snapshot, state))
        self.assertNotIn("50.0%", symbolic)
        self.assertIn("raw physical telemetry", RAW_CONTEXT_HEADER)
        self.assertIn("symbolic physical telemetry", SYMBOLIC_CONTEXT_HEADER)

    def test_blind_export_separates_condition_key(self):
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory) / "run"
            run_dir.mkdir()
            manifest = {
                "run_id": "registered_fixture",
                "status": "complete",
                "registered": True,
                "record_count": 2,
                "reflection_count": 1,
            }
            (run_dir / "manifest.json").write_text(
                json.dumps(manifest), encoding="utf-8"
            )
            ordinary = [
                {
                    "trial_index": index,
                    "repetition": 1,
                    "condition": {"id": condition},
                    "case_id": "interpretation",
                    "prompt": f"prompt {index}",
                    "response": f"response {index}",
                    "succeeded": True,
                    "body_prompt_sha256": str(index) * 64,
                    "model_prompt_sha256": str(index + 1) * 64,
                    "sampler_seed": 100,
                }
                for index, condition in enumerate(("A", "B"), start=1)
            ]
            (run_dir / "records.jsonl").write_text(
                "".join(json.dumps(value) + "\n" for value in ordinary),
                encoding="utf-8",
            )
            reflection = {
                "trial_index": 3,
                "repetition": 1,
                "condition": {"id": "F"},
                "prompt": "reflection prompt",
                "response": "tentative artifact",
                "succeeded": True,
                "body_prompt_sha256": "a" * 64,
                "model_prompt_sha256": "b" * 64,
                "sampler_seed": 200,
            }
            (run_dir / "reflections.jsonl").write_text(
                json.dumps(reflection) + "\n", encoding="utf-8"
            )

            exported = create_blind_package(run_dir, review_seed=42)
            self.assertEqual(exported["ordinary_response_count"], 2)
            self.assertEqual(exported["reflection_artifact_count"], 1)
            review_items = [
                json.loads(line)
                for line in (run_dir / "review" / "review_items.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            self.assertEqual(len(review_items), 3)
            for item in review_items:
                self.assertNotIn("condition", item)
                self.assertNotIn("repetition", item)
                self.assertNotIn("case_id", item)
            private_key = [
                json.loads(line)
                for line in (run_dir / "private" / "review_key.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            self.assertEqual(
                {item["blind_id"] for item in review_items},
                {item["blind_id"] for item in private_key},
            )
            self.assertEqual(
                {item["condition"]["id"] for item in private_key},
                {"A", "B", "F"},
            )
            with self.assertRaises(FileExistsError):
                create_blind_package(run_dir, review_seed=42)

    def test_exploratory_runner_sends_seeded_uncached_requests(self):
        class Response:
            def __init__(self, value):
                self.value = value

            def raise_for_status(self):
                return None

            def json(self):
                return self.value

        snapshot = DeviceSnapshot(
            observed_at="2026-07-19T12:00:00+00:00",
            memory_percent=50.0,
            memory_total_gb=16.0,
            memory_available_gb=8.0,
            external_power=True,
        )
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "run"
            argv = [
                "run_ablation.py",
                "--exploratory",
                "--conditions",
                "A",
                "--repetitions",
                "1",
                "--api-url",
                "http://127.0.0.1:18081/completion",
                "--model-path",
                "fixture.gguf",
                "--model-profile",
                "generic",
                "--output",
                str(output),
            ]
            props = Response(
                {
                    "model_path": "fixture.gguf",
                    "chat_template": "",
                    "default_generation_settings": {"n_ctx": 4096},
                }
            )
            completion = Response({"content": "fixture response"})
            with patch.object(sys, "argv", argv), patch(
                "evals.run_ablation.collect_device_snapshot", return_value=snapshot
            ), patch("model_client.requests.get", return_value=props), patch(
                "model_client.requests.post", return_value=completion
            ) as post:
                self.assertEqual(run_ablation_main(), 0)

            manifest = json.loads(
                (output / "manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(manifest["status"], "complete")
            self.assertFalse(manifest["registered"])
            self.assertEqual(manifest["record_count"], 3)
            self.assertEqual(manifest["reflection_count"], 0)
            records = [
                json.loads(line)
                for line in (output / "records.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            self.assertEqual(
                [record["sampler_seed"] for record in records],
                [ordinary_sampler_seed(1, index) for index in range(3)],
            )
            self.assertTrue(all(record["prompt_cache"] is False for record in records))
            self.assertEqual(post.call_count, 3)
            for index, call in enumerate(post.call_args_list):
                payload = call.kwargs["json"]
                self.assertEqual(payload["seed"], ordinary_sampler_seed(1, index))
                self.assertFalse(payload["cache_prompt"])

    def test_registered_runner_completes_full_mocked_matrix(self):
        class Response:
            def __init__(self, value):
                self.value = value

            def raise_for_status(self):
                return None

            def json(self):
                return self.value

        snapshot = DeviceSnapshot(
            observed_at="2026-07-19T12:00:00+00:00",
            memory_percent=50.0,
            memory_total_gb=16.0,
            memory_available_gb=8.0,
            external_power=True,
            temperature_celsius=49.0,
            temperature_source="nvidia_gpu",
        )
        props = Response(
            {
                "model_path": "Qwen2.5-3B-Instruct-Q5_K_M.gguf",
                "chat_template": "<|im_start|>",
                "default_generation_settings": {"n_ctx": 16384},
            }
        )
        completion = Response({"content": "A bounded fixture response."})
        evidence = EvidenceContext(
            public={
                "model": {"filename": "Qwen2.5-3B-Instruct-Q5_K_M.gguf"},
                "server": {"version": "fixture"},
                "git": {"commit": "fixture", "dirty": False},
            },
            api_url="http://127.0.0.1:18081/completion",
            server_identity={"pid": 1},
            server_properties_sha256="fixture",
            git_commit="fixture",
        )
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "registered"
            argv = [
                "run_ablation.py",
                "--repetitions",
                "5",
                "--api-url",
                evidence.api_url,
                "--model-path",
                "Qwen2.5-3B-Instruct-Q5_K_M.gguf",
                "--output",
                str(output),
            ]
            with patch.object(sys, "argv", argv), patch(
                "evals.run_ablation.collect_device_snapshot", return_value=snapshot
            ), patch(
                "evals.run_ablation.collect_evidence", return_value=evidence
            ), patch(
                "evals.run_ablation.verify_evidence_unchanged"
            ) as verify_end, patch(
                "model_client.requests.get", return_value=props
            ), patch(
                "model_client.requests.post", return_value=completion
            ) as post, contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(run_ablation_main(), 0)

            manifest = json.loads(
                (output / "manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(manifest["status"], "complete")
            self.assertTrue(manifest["registered"])
            self.assertEqual(manifest["record_count"], 90)
            self.assertEqual(manifest["reflection_count"], 5)
            self.assertTrue(manifest["verified_invariants"]["stable_body_prompts"])
            self.assertEqual(post.call_count, 95)
            self.assertTrue(
                all(call.kwargs["json"]["cache_prompt"] is False for call in post.call_args_list)
            )
            self.assertTrue(
                all("seed" in call.kwargs["json"] for call in post.call_args_list)
            )
            verify_end.assert_called_once()

    def test_registered_preflight_makes_no_completion_request(self):
        class Response:
            def raise_for_status(self):
                return None

            def json(self):
                return {
                    "model_path": "Qwen2.5-3B-Instruct-Q5_K_M.gguf",
                    "chat_template": "<|im_start|>",
                    "default_generation_settings": {"n_ctx": 16384},
                }

        snapshot = DeviceSnapshot(
            observed_at="2026-07-19T12:00:00+00:00",
            memory_percent=50.0,
            memory_total_gb=16.0,
            memory_available_gb=8.0,
            external_power=True,
        )
        evidence = EvidenceContext(
            public={
                "model": {"filename": "Qwen2.5-3B-Instruct-Q5_K_M.gguf"},
                "server": {"version": "fixture"},
                "git": {"commit": "fixture", "dirty": False},
            },
            api_url="http://127.0.0.1:18081/completion",
            server_identity={"pid": 1},
            server_properties_sha256="fixture",
            git_commit="fixture",
        )
        argv = [
            "run_ablation.py",
            "--preflight",
            "--repetitions",
            "5",
            "--api-url",
            evidence.api_url,
            "--model-path",
            "Qwen2.5-3B-Instruct-Q5_K_M.gguf",
        ]
        output = io.StringIO()
        with patch.object(sys, "argv", argv), patch(
            "evals.run_ablation.collect_device_snapshot", return_value=snapshot
        ), patch(
            "evals.run_ablation.collect_evidence", return_value=evidence
        ), patch(
            "evals.run_ablation.verify_evidence_unchanged"
        ) as verify_end, patch(
            "model_client.requests.get", return_value=Response()
        ), patch(
            "model_client.requests.post"
        ) as post, contextlib.redirect_stdout(output):
            self.assertEqual(run_ablation_main(), 0)
        post.assert_not_called()
        verify_end.assert_called_once()
        payload = json.loads(output.getvalue())
        self.assertEqual(payload["status"], "ready")
        self.assertEqual(payload["model_calls"], 0)


if __name__ == "__main__":
    unittest.main()
