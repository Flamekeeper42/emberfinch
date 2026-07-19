# SPDX-FileCopyrightText: 2026 St John Rutherford
# SPDX-License-Identifier: Apache-2.0

import json
import unittest
from datetime import datetime, timezone
from pathlib import Path

from evals.run_ablation import (
    DEFAULT_CASES,
    DEFAULT_PLAN,
    RAW_CONTEXT_HEADER,
    SYMBOLIC_CONTEXT_HEADER,
    freeze_state,
    ordered_trials,
    render_device_context,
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


if __name__ == "__main__":
    unittest.main()
