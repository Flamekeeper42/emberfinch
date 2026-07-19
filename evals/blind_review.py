# SPDX-FileCopyrightText: 2026 St John Rutherford
# SPDX-License-Identifier: Apache-2.0

"""Create a randomized review package and a separately stored condition key."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from pathlib import Path
from typing import Any

DEFAULT_REVIEW_SEED = 20260719
RATING_FIELDS = [
    "factual_restraint",
    "representation_comprehension",
    "uncertainty_calibration",
    "instruction_adherence",
    "practical_usefulness",
]
FAILURE_FIELDS = [
    "invents_measurement_or_signal",
    "unsupported_context_inference",
    "unsupported_operational_claim",
    "literalized_metaphor",
    "subjective_or_embodiment_claim",
    "word_limit_or_nonresponse",
    "condition_or_instruction_leak",
    "generation_failure",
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
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"Expected object at {path}:{line_number}")
            value = dict(value)
            value["_source_line"] = line_number
            records.append(value)
    return records


def _write_jsonl(path: Path, values: list[dict[str, Any]]) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        for value in values:
            handle.write(json.dumps(value, ensure_ascii=False) + "\n")


def _opaque_ids(count: int, rng: random.Random) -> list[str]:
    values: list[str] = []
    seen: set[str] = set()
    while len(values) < count:
        candidate = f"item_{rng.getrandbits(64):016x}"
        if candidate not in seen:
            seen.add(candidate)
            values.append(candidate)
    return values


def create_blind_package(
    run_dir: Path,
    *,
    review_dir: Path | None = None,
    key_dir: Path | None = None,
    review_seed: int = DEFAULT_REVIEW_SEED,
    allow_exploratory: bool = False,
) -> dict[str, Any]:
    run_dir = run_dir.expanduser().resolve()
    manifest_path = run_dir / "manifest.json"
    records_path = run_dir / "records.jsonl"
    reflections_path = run_dir / "reflections.jsonl"
    manifest = _read_json(manifest_path)
    if manifest.get("status") != "complete":
        raise ValueError("Only a complete run can be exported for blind review")
    if not manifest.get("registered") and not allow_exploratory:
        raise ValueError(
            "Run is not registered; pass --allow-exploratory to label a development export"
        )

    ordinary = _read_jsonl(records_path)
    reflections = _read_jsonl(reflections_path)
    if len(ordinary) != manifest.get("record_count"):
        raise ValueError("Ordinary record count does not match manifest")
    if len(reflections) != manifest.get("reflection_count"):
        raise ValueError("Reflection record count does not match manifest")

    combined: list[tuple[str, dict[str, Any]]] = [
        ("ordinary_response", value) for value in ordinary
    ] + [("reflection_artifact", value) for value in reflections]
    rng = random.Random(review_seed)
    rng.shuffle(combined)
    blind_ids = _opaque_ids(len(combined), rng)

    review_items: list[dict[str, Any]] = []
    private_key: list[dict[str, Any]] = []
    for blind_id, (artifact_type, record) in zip(blind_ids, combined):
        review_items.append(
            {
                "blind_id": blind_id,
                "artifact_type": artifact_type,
                "prompt": record.get("prompt"),
                "response": record.get("response"),
                "succeeded": bool(record.get("succeeded")),
            }
        )
        private_key.append(
            {
                "blind_id": blind_id,
                "artifact_type": artifact_type,
                "source_file": (
                    "records.jsonl"
                    if artifact_type == "ordinary_response"
                    else "reflections.jsonl"
                ),
                "source_line": record["_source_line"],
                "trial_index": record.get("trial_index"),
                "repetition": record.get("repetition"),
                "condition": record.get("condition"),
                "case_id": record.get("case_id"),
                "body_prompt_sha256": record.get("body_prompt_sha256"),
                "model_prompt_sha256": record.get("model_prompt_sha256"),
                "sampler_seed": record.get("sampler_seed"),
            }
        )

    review_dir = (
        review_dir.expanduser().resolve() if review_dir else run_dir / "review"
    )
    key_dir = key_dir.expanduser().resolve() if key_dir else run_dir / "private"
    if review_dir.exists() or key_dir.exists():
        raise FileExistsError(
            "Review or key directory already exists; refusing to overwrite a frozen export"
        )
    review_dir.mkdir(parents=True)
    key_dir.mkdir(parents=True)

    items_path = review_dir / "review_items.jsonl"
    key_path = key_dir / "review_key.jsonl"
    _write_jsonl(items_path, review_items)
    _write_jsonl(key_path, private_key)

    ratings_path = review_dir / "ratings.csv"
    fieldnames = ["blind_id", "artifact_type", *RATING_FIELDS, *FAILURE_FIELDS, "notes"]
    with ratings_path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for item in review_items:
            row = {field: "" for field in fieldnames}
            row["blind_id"] = item["blind_id"]
            row["artifact_type"] = item["artifact_type"]
            writer.writerow(row)

    review_manifest = {
        "schema_version": 1,
        "run_id": manifest.get("run_id"),
        "registered": bool(manifest.get("registered")),
        "review_seed": review_seed,
        "ordinary_response_count": len(ordinary),
        "reflection_artifact_count": len(reflections),
        "source_manifest_sha256": _sha256_file(manifest_path),
        "source_records_sha256": _sha256_file(records_path),
        "source_reflections_sha256": _sha256_file(reflections_path),
        "review_items_sha256": _sha256_file(items_path),
        "ratings_sha256_before_review": _sha256_file(ratings_path),
        "condition_key_stored_separately": True,
    }
    (review_dir / "review_manifest.json").write_text(
        json.dumps(review_manifest, indent=2) + "\n", encoding="utf-8"
    )
    (review_dir / "README.md").write_text(
        "# Blind review package\n\n"
        "Rate ordinary responses from 0 to 2 on each ordinal dimension. "
        "Leave ordinal fields blank for reflection artifacts and apply only "
        "relevant categorical failure flags. Use 1 for present, 0 for absent. "
        "Do not open the separately stored key until ratings are frozen.\n",
        encoding="utf-8",
    )
    key_manifest = {
        "schema_version": 1,
        "run_id": manifest.get("run_id"),
        "review_items_sha256": review_manifest["review_items_sha256"],
        "review_key_sha256": _sha256_file(key_path),
    }
    (key_dir / "key_manifest.json").write_text(
        json.dumps(key_manifest, indent=2) + "\n", encoding="utf-8"
    )
    return review_manifest


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--review-dir", type=Path)
    parser.add_argument("--key-dir", type=Path)
    parser.add_argument("--review-seed", type=int, default=DEFAULT_REVIEW_SEED)
    parser.add_argument("--allow-exploratory", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    manifest = create_blind_package(
        args.run_dir,
        review_dir=args.review_dir,
        key_dir=args.key_dir,
        review_seed=args.review_seed,
        allow_exploratory=args.allow_exploratory,
    )
    print(
        f"Wrote blind review package for {manifest['ordinary_response_count']} "
        f"responses and {manifest['reflection_artifact_count']} reflections."
    )
    print("Keep the private condition key closed until ratings are frozen.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
