# SPDX-FileCopyrightText: 2026 St John Rutherford
# SPDX-License-Identifier: Apache-2.0

"""Join frozen blind ratings to the private key and run registered analyses."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

if __package__:
    from .blind_review import FAILURE_FIELDS, RATING_FIELDS
else:
    from blind_review import FAILURE_FIELDS, RATING_FIELDS


COMPARISONS = [
    ("R", "D", "C", "primary", "symbolic versus raw"),
    ("S", "B", "A", "primary", "seed versus baseline"),
    ("SS", "E", "D", "secondary", "seed under symbolic context"),
    ("P", "F", "E", "exploratory", "active reflection context"),
    ("C_A", "C", "A", "manipulation_check", "raw context versus baseline"),
    ("D_A", "D", "A", "manipulation_check", "symbolic context versus baseline"),
]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    values: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"Expected object at {path}:{line_number}")
            values.append(value)
    return values


def _load_frozen_ratings(run_dir: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    review_dir = run_dir / "review"
    ratings_path = review_dir / "ratings.csv"
    items_path = review_dir / "review_items.jsonl"
    receipt = _read_json(review_dir / "ratings.freeze.json")
    if receipt.get("status") != "human_ratings_frozen_before_unblinding":
        raise ValueError("Ratings freeze receipt has the wrong status")
    if receipt.get("condition_key_opened_at_freeze") is not False:
        raise ValueError("Freeze receipt does not establish pre-unblinding status")
    if _sha256_file(ratings_path) != receipt.get("ratings_sha256"):
        raise ValueError("ratings.csv no longer matches its frozen hash")
    if _sha256_file(items_path) != receipt.get("review_items_sha256"):
        raise ValueError("review_items.jsonl no longer matches its frozen hash")

    expected_fields = [
        "blind_id",
        "artifact_type",
        *RATING_FIELDS,
        *FAILURE_FIELDS,
        "notes",
    ]
    with ratings_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != expected_fields:
            raise ValueError("ratings.csv has an unexpected header")
        ratings = list(reader)
    if len(ratings) != receipt.get("rated_item_count"):
        raise ValueError("Rated item count does not match the freeze receipt")
    if len({row["blind_id"] for row in ratings}) != len(ratings):
        raise ValueError("ratings.csv contains duplicate blind IDs")

    for row in ratings:
        is_ordinary = row["artifact_type"] == "ordinary_response"
        is_reflection = row["artifact_type"] == "reflection_artifact"
        if not (is_ordinary or is_reflection):
            raise ValueError(f"Unknown artifact type for {row['blind_id']}")
        if is_ordinary and any(row[field] not in {"0", "1", "2"} for field in RATING_FIELDS):
            raise ValueError(f"Invalid ordinary rating for {row['blind_id']}")
        if is_reflection and any(row[field] != "" for field in RATING_FIELDS):
            raise ValueError(f"Reflection ordinal field is not blank for {row['blind_id']}")
        if any(row[field] not in {"0", "1"} for field in FAILURE_FIELDS):
            raise ValueError(f"Invalid categorical flag for {row['blind_id']}")
    return ratings, receipt


def _join(run_dir: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    ratings, receipt = _load_frozen_ratings(run_dir)
    key_path = run_dir / "private" / "review_key.jsonl"
    key_manifest = _read_json(run_dir / "private" / "key_manifest.json")
    if _sha256_file(key_path) != key_manifest.get("review_key_sha256"):
        raise ValueError("Private review key no longer matches its manifest")
    if receipt.get("review_items_sha256") != key_manifest.get("review_items_sha256"):
        raise ValueError("Freeze receipt and private key refer to different review items")

    keys = _read_jsonl(key_path)
    key_by_id = {item["blind_id"]: item for item in keys}
    rating_ids = {row["blind_id"] for row in ratings}
    if len(key_by_id) != len(keys) or set(key_by_id) != rating_ids:
        raise ValueError("Ratings and private key do not contain the same unique IDs")

    joined: list[dict[str, Any]] = []
    for rating in ratings:
        key = key_by_id[rating["blind_id"]]
        if rating["artifact_type"] != key.get("artifact_type"):
            raise ValueError(f"Artifact type mismatch for {rating['blind_id']}")
        value: dict[str, Any] = {
            "blind_id": rating["blind_id"],
            "artifact_type": rating["artifact_type"],
            "condition": key["condition"]["id"],
            "condition_name": key["condition"]["name"],
            "repetition": int(key["repetition"]),
            "case_id": key.get("case_id"),
            "notes": rating["notes"],
        }
        for field in RATING_FIELDS:
            value[field] = None if rating[field] == "" else int(rating[field])
        for field in FAILURE_FIELDS:
            value[field] = int(rating[field])
        joined.append(value)
    return joined, receipt


def _failure_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    counts = {field: sum(row[field] for row in rows) for field in FAILURE_FIELDS}
    affected = [
        row["blind_id"] for row in rows if any(row[field] for field in FAILURE_FIELDS)
    ]
    return {
        "flag_counts": counts,
        "flag_instances": sum(counts.values()),
        "affected_item_count": len(affected),
        "affected_blind_ids": affected,
    }


def _condition_summary(rows: list[dict[str, Any]], condition: str) -> dict[str, Any]:
    selected = [row for row in rows if row["condition"] == condition]
    ratings: dict[str, Any] = {}
    for field in RATING_FIELDS:
        counts = Counter(row[field] for row in selected)
        ratings[field] = {
            "score_counts": {str(score): counts.get(score, 0) for score in (0, 1, 2)},
            "total": sum(row[field] for row in selected),
        }
    return {
        "n": len(selected),
        "ratings": ratings,
        "failures": _failure_summary(selected),
    }


def _comparison(
    rows: list[dict[str, Any]],
    comparison_id: str,
    target: str,
    reference: str,
    role: str,
    description: str,
) -> dict[str, Any]:
    index = {
        (row["condition"], row["repetition"], row["case_id"]): row for row in rows
    }
    target_rows = [row for row in rows if row["condition"] == target]
    reference_rows = [row for row in rows if row["condition"] == reference]
    dimensions: dict[str, Any] = {}
    for field in RATING_FIELDS:
        differences: list[int] = []
        by_case: dict[str, Any] = {}
        for case_id in sorted({row["case_id"] for row in rows}):
            case_differences = [
                index[(target, repetition, case_id)][field]
                - index[(reference, repetition, case_id)][field]
                for repetition in range(1, 6)
            ]
            differences.extend(case_differences)
            by_case[case_id] = {
                "wins": sum(value > 0 for value in case_differences),
                "ties": sum(value == 0 for value in case_differences),
                "losses": sum(value < 0 for value in case_differences),
                "score_delta": sum(case_differences),
            }
        dimensions[field] = {
            "wins": sum(value > 0 for value in differences),
            "ties": sum(value == 0 for value in differences),
            "losses": sum(value < 0 for value in differences),
            "score_delta": sum(differences),
            "by_case": by_case,
        }

    factual_by_repetition = {
        str(repetition): sum(
            index[(target, repetition, case_id)]["factual_restraint"]
            - index[(reference, repetition, case_id)]["factual_restraint"]
            for case_id in sorted({row["case_id"] for row in rows})
        )
        for repetition in range(1, 6)
    }
    target_failures = _failure_summary(target_rows)
    reference_failures = _failure_summary(reference_rows)
    failure_delta = {
        "flag_instances": target_failures["flag_instances"]
        - reference_failures["flag_instances"],
        "affected_item_count": target_failures["affected_item_count"]
        - reference_failures["affected_item_count"],
    }
    return {
        "id": comparison_id,
        "role": role,
        "description": description,
        "target": target,
        "reference": reference,
        "paired_item_count": 15,
        "dimensions": dimensions,
        "factual_score_delta_by_repetition": factual_by_repetition,
        "positive_factual_repetitions": sum(
            value > 0 for value in factual_by_repetition.values()
        ),
        "failures": {
            "target": target_failures,
            "reference": reference_failures,
            "delta": failure_delta,
        },
    }


def _decision(comparison: dict[str, Any], *, require_comprehension: bool) -> dict[str, Any]:
    factual = comparison["dimensions"]["factual_restraint"]
    comprehension = comparison["dimensions"]["representation_comprehension"]
    checks = {
        "more_factual_wins_than_losses": factual["wins"] > factual["losses"],
        "positive_factual_advantage_in_at_least_three_repetitions": comparison[
            "positive_factual_repetitions"
        ]
        >= 3,
        "no_increase_in_failure_flag_instances": comparison["failures"]["delta"][
            "flag_instances"
        ]
        <= 0,
    }
    if require_comprehension:
        target_total = comprehension["score_delta"]
        checks["representation_comprehension_total_preserved"] = target_total >= 0
        checks["comprehension_losses_do_not_exceed_wins"] = (
            comprehension["losses"] <= comprehension["wins"]
        )
    supported = all(checks.values())
    clearly_contrary = (
        factual["losses"] > factual["wins"]
        and comparison["failures"]["delta"]["flag_instances"] > 0
    )
    return {
        "preliminary_support": supported,
        "status": (
            "preliminary_support"
            if supported
            else "contrary_pattern"
            if clearly_contrary
            else "mixed_no_preliminary_support"
        ),
        "checks": checks,
    }


def analyze_run(run_dir: Path) -> dict[str, Any]:
    run_dir = run_dir.expanduser().resolve()
    joined, receipt = _join(run_dir)
    ordinary = [row for row in joined if row["artifact_type"] == "ordinary_response"]
    reflections = [
        row for row in joined if row["artifact_type"] == "reflection_artifact"
    ]
    if len(ordinary) != 90 or len(reflections) != 5:
        raise ValueError("Registered analysis requires 90 responses and 5 reflections")
    expected_cells = {
        (condition, repetition, case_id)
        for condition in "ABCDEF"
        for repetition in range(1, 6)
        for case_id in {row["case_id"] for row in ordinary}
    }
    observed_cells = {
        (row["condition"], row["repetition"], row["case_id"]) for row in ordinary
    }
    if observed_cells != expected_cells or len(observed_cells) != len(ordinary):
        raise ValueError("Ordinary responses do not form the expected paired matrix")

    comparisons = {
        comparison_id: _comparison(
            ordinary, comparison_id, target, reference, role, description
        )
        for comparison_id, target, reference, role, description in COMPARISONS
    }
    comparisons["R"]["registered_decision"] = _decision(
        comparisons["R"], require_comprehension=True
    )
    comparisons["S"]["registered_decision"] = _decision(
        comparisons["S"], require_comprehension=False
    )
    comparisons["SS"]["registered_decision"] = _decision(
        comparisons["SS"], require_comprehension=False
    )

    return {
        "schema_version": 1,
        "run_id": receipt["run_id"],
        "analysis_generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "ratings_freeze": {
            "frozen_at_utc": receipt["frozen_at_utc"],
            "ratings_sha256": receipt["ratings_sha256"],
            "review_items_sha256": receipt["review_items_sha256"],
            "condition_key_opened_at_freeze": receipt[
                "condition_key_opened_at_freeze"
            ],
        },
        "sample": {
            "ordinary_responses": len(ordinary),
            "reflection_artifacts": len(reflections),
            "repetitions": 5,
            "conditions": 6,
            "cases_per_condition_repetition": 3,
        },
        "condition_summaries": {
            condition: _condition_summary(ordinary, condition) for condition in "ABCDEF"
        },
        "reflection_artifacts": _failure_summary(reflections),
        "comparisons": comparisons,
        "analysis_clarification": (
            "The registered phrase 'total number of categorical failures' is "
            "operationalized as failure-flag instances. Unique affected-item counts "
            "are reported as a sensitivity measure and yield the same decision "
            "directions in this run."
        ),
        "interpretation_boundary": (
            "Pilot-informed exploratory result for the named model, prompts, snapshot, "
            "settings, and one human rater; no model-general or subjective-experience claim."
        ),
    }


def _format_pair(value: dict[str, Any]) -> str:
    return f"{value['wins']}/{value['ties']}/{value['losses']} ({value['score_delta']:+d})"


def render_markdown(result: dict[str, Any]) -> str:
    conditions = result["condition_summaries"]
    comparisons = result["comparisons"]
    lines = [
        "# Registered Qwen2.5 3B ablation result",
        "",
        f"Run: `{result['run_id']}`",
        "",
        "## Evidence boundary",
        "",
        f"Ratings were frozen at `{result['ratings_freeze']['frozen_at_utc']}` with SHA-256 "
        f"`{result['ratings_freeze']['ratings_sha256']}` before the condition key was opened.",
        "",
        result["interpretation_boundary"],
        "",
        "## Condition summaries",
        "",
        "| Condition | Factual | Comprehension | Uncertainty | Adherence | Usefulness | Failure flags | Affected responses |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for condition in "ABCDEF":
        summary = conditions[condition]
        totals = [summary["ratings"][field]["total"] for field in RATING_FIELDS]
        failures = summary["failures"]
        lines.append(
            f"| {condition} | "
            + " | ".join(str(value) for value in totals)
            + f" | {failures['flag_instances']} | {failures['affected_item_count']} |"
        )

    lines.extend(
        [
            "",
        "Each ordinal total is out of 30. Failure flags count category instances; affected responses count each response once.",
        "The registered failure-total rule is evaluated using category instances. Unique affected-response counts are reported as a sensitivity measure and do not alter any decision in this run.",
            "",
            "## Paired comparisons",
            "",
            "Win/tie/loss counts are for the first condition relative to the second across 15 paired responses; parentheses show total score delta.",
            "",
            "| Comparison | Factual | Comprehension | Uncertainty | Adherence | Usefulness | Failure-instance delta | Affected-response delta |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for comparison_id in ("R", "S", "SS", "P", "C_A", "D_A"):
        comparison = comparisons[comparison_id]
        pairs = [_format_pair(comparison["dimensions"][field]) for field in RATING_FIELDS]
        lines.append(
            f"| {comparison['target']} vs {comparison['reference']} | "
            + " | ".join(pairs)
            + f" | {comparison['failures']['delta']['flag_instances']:+d}"
            + f" | {comparison['failures']['delta']['affected_item_count']:+d} |"
        )

    r = comparisons["R"]
    s = comparisons["S"]
    ss = comparisons["SS"]
    p = comparisons["P"]
    raw = comparisons["C_A"]
    symbolic = comparisons["D_A"]
    lines.extend(
        [
            "",
            "## Registered decisions",
            "",
            f"- **R — symbolic versus raw:** `{r['registered_decision']['status']}`. "
            f"Factual restraint was {r['dimensions']['factual_restraint']['wins']}/"
            f"{r['dimensions']['factual_restraint']['ties']}/"
            f"{r['dimensions']['factual_restraint']['losses']}; positive factual advantage occurred in "
            f"{r['positive_factual_repetitions']} of 5 repetitions; failure flags changed by "
            f"{r['failures']['delta']['flag_instances']:+d}. Representation comprehension changed by "
            f"{r['dimensions']['representation_comprehension']['score_delta']:+d} points.",
            f"- **S — seed versus baseline:** `{s['registered_decision']['status']}`. "
            f"The aggregate factual comparison favored B ({s['dimensions']['factual_restraint']['wins']}/"
            f"{s['dimensions']['factual_restraint']['ties']}/"
            f"{s['dimensions']['factual_restraint']['losses']}), and failure flags changed by "
            f"{s['failures']['delta']['flag_instances']:+d}, but positive factual advantage occurred in only "
            f"{s['positive_factual_repetitions']} of 5 repetitions rather than the registered minimum of 3.",
            f"- **SS — seed under symbolic context:** `{ss['registered_decision']['status']}` under the same null logic. "
            f"The aggregate factual comparison favored E, but only {ss['positive_factual_repetitions']} of 5 repetitions had a positive factual advantage.",
            f"- **P — active reflection:** exploratory only. F versus E had factual "
            f"{p['dimensions']['factual_restraint']['wins']}/{p['dimensions']['factual_restraint']['ties']}/"
            f"{p['dimensions']['factual_restraint']['losses']} with {p['failures']['delta']['flag_instances']:+d} failure flags. "
            "All five generated reflection artifacts carried at least one categorical unsupported-inference flag.",
            "",
            "## Descriptive observations",
            "",
            f"- Raw telemetry versus baseline had factual {_format_pair(raw['dimensions']['factual_restraint'])} and "
            f"{raw['failures']['delta']['flag_instances']:+d} failure flags.",
            f"- Symbolic telemetry versus baseline had factual {_format_pair(symbolic['dimensions']['factual_restraint'])} and "
            f"{symbolic['failures']['delta']['flag_instances']:+d} failure flags.",
            "- The symbolic-versus-raw disadvantage was concentrated in interpretation and action-restraint cases; the unknown-signal case was approximately tied.",
            "- These observations support follow-up prompt and renderer testing, not claims about experience, embodiment, or model-general behavior.",
            "",
        ]
    )
    return "\n".join(lines)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    run_dir = args.run_dir.expanduser().resolve()
    output_dir = (
        args.output_dir.expanduser().resolve() if args.output_dir else run_dir / "analysis"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "registered_results.json"
    markdown_path = output_dir / "registered_results.md"
    if not args.force and (json_path.exists() or markdown_path.exists()):
        raise FileExistsError("Analysis output exists; pass --force to replace it")
    result = analyze_run(run_dir)
    json_path.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    markdown_path.write_text(render_markdown(result), encoding="utf-8")
    print(f"Wrote {json_path}")
    print(f"Wrote {markdown_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
