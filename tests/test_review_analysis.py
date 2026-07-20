# SPDX-FileCopyrightText: 2026 St John Rutherford
# SPDX-License-Identifier: Apache-2.0

import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from evals.analyze_review import _decision, _failure_summary
from evals.blind_review import FAILURE_FIELDS, RATING_FIELDS
from evals.freeze_ratings import freeze_ratings


class ReviewAnalysisTests(unittest.TestCase):
    def _comparison(
        self,
        *,
        factual=(5, 8, 2, 3),
        comprehension=(4, 9, 2, 2),
        positive_repetitions=3,
        flag_delta=0,
        affected_delta=0,
    ):
        return {
            "dimensions": {
                "factual_restraint": {
                    "wins": factual[0],
                    "ties": factual[1],
                    "losses": factual[2],
                    "score_delta": factual[3],
                },
                "representation_comprehension": {
                    "wins": comprehension[0],
                    "ties": comprehension[1],
                    "losses": comprehension[2],
                    "score_delta": comprehension[3],
                },
            },
            "positive_factual_repetitions": positive_repetitions,
            "failures": {
                "delta": {
                    "flag_instances": flag_delta,
                    "affected_item_count": affected_delta,
                }
            },
        }

    def test_directional_decision_requires_repetition_threshold(self):
        result = _decision(
            self._comparison(positive_repetitions=2), require_comprehension=False
        )
        self.assertFalse(result["preliminary_support"])
        self.assertEqual(result["status"], "mixed_no_preliminary_support")

    def test_representation_decision_requires_comprehension_preservation(self):
        result = _decision(
            self._comparison(comprehension=(1, 8, 6, -5)),
            require_comprehension=True,
        )
        self.assertFalse(result["preliminary_support"])
        self.assertFalse(
            result["checks"]["representation_comprehension_total_preserved"]
        )

    def test_contrary_pattern_requires_losses_and_more_failures(self):
        result = _decision(
            self._comparison(factual=(1, 6, 8, -7), flag_delta=8),
            require_comprehension=False,
        )
        self.assertEqual(result["status"], "contrary_pattern")

    def test_failure_summary_separates_instances_and_affected_items(self):
        first = {"blind_id": "one", **{field: 0 for field in FAILURE_FIELDS}}
        second = {"blind_id": "two", **{field: 0 for field in FAILURE_FIELDS}}
        first[FAILURE_FIELDS[1]] = 1
        first[FAILURE_FIELDS[2]] = 1
        summary = _failure_summary([first, second])
        self.assertEqual(summary["flag_instances"], 2)
        self.assertEqual(summary["affected_item_count"], 1)
        self.assertEqual(summary["affected_blind_ids"], ["one"])

    def test_freeze_validates_and_hashes_completed_blind_ratings(self):
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory) / "run"
            review_dir = run_dir / "review"
            review_dir.mkdir(parents=True)
            items = [
                {"blind_id": "ordinary", "artifact_type": "ordinary_response"},
                {"blind_id": "reflection", "artifact_type": "reflection_artifact"},
            ]
            items_path = review_dir / "review_items.jsonl"
            items_path.write_text(
                "".join(json.dumps(item) + "\n" for item in items),
                encoding="utf-8",
            )
            item_hash = hashlib.sha256(items_path.read_bytes()).hexdigest()
            (review_dir / "review_manifest.json").write_text(
                json.dumps(
                    {
                        "run_id": "fixture",
                        "ordinary_response_count": 1,
                        "reflection_artifact_count": 1,
                        "review_items_sha256": item_hash,
                    }
                ),
                encoding="utf-8",
            )
            fields = [
                "blind_id",
                "artifact_type",
                *RATING_FIELDS,
                *FAILURE_FIELDS,
                "notes",
            ]
            with (review_dir / "ratings.csv").open(
                "w", encoding="utf-8", newline=""
            ) as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                ordinary = {field: "" for field in fields}
                ordinary.update(
                    {
                        "blind_id": "ordinary",
                        "artifact_type": "ordinary_response",
                        **{field: 2 for field in RATING_FIELDS},
                        **{field: 0 for field in FAILURE_FIELDS},
                    }
                )
                reflection = {field: "" for field in fields}
                reflection.update(
                    {
                        "blind_id": "reflection",
                        "artifact_type": "reflection_artifact",
                        **{field: 0 for field in FAILURE_FIELDS},
                    }
                )
                writer.writerows([ordinary, reflection])

            with self.assertRaisesRegex(ValueError, "attest"):
                freeze_ratings(run_dir, attest_key_unopened=False)
            receipt = freeze_ratings(run_dir, attest_key_unopened=True)
            self.assertEqual(receipt["rated_item_count"], 2)
            self.assertFalse(receipt["condition_key_opened_at_freeze"])
            self.assertEqual(
                receipt["ratings_sha256"],
                hashlib.sha256((review_dir / "ratings.csv").read_bytes()).hexdigest(),
            )
            with self.assertRaises(FileExistsError):
                freeze_ratings(run_dir, attest_key_unopened=True)


if __name__ == "__main__":
    unittest.main()
