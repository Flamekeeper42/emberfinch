# SPDX-FileCopyrightText: 2026 St John Rutherford
# SPDX-License-Identifier: Apache-2.0

"""Validate completed blind ratings and write a pre-unblinding hash receipt."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

if __package__:
    from .blind_review import FAILURE_FIELDS, RATING_FIELDS
else:
    from blind_review import FAILURE_FIELDS, RATING_FIELDS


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


def freeze_ratings(run_dir: Path, *, attest_key_unopened: bool) -> dict[str, Any]:
    if not attest_key_unopened:
        raise ValueError("Explicitly attest that the private condition key is unopened")
    run_dir = run_dir.expanduser().resolve()
    review_dir = run_dir / "review"
    ratings_path = review_dir / "ratings.csv"
    items_path = review_dir / "review_items.jsonl"
    manifest_path = review_dir / "review_manifest.json"
    receipt_path = review_dir / "ratings.freeze.json"
    if receipt_path.exists():
        raise FileExistsError("Ratings freeze receipt already exists")

    review_manifest = _read_json(manifest_path)
    if _sha256_file(items_path) != review_manifest.get("review_items_sha256"):
        raise ValueError("Blinded review items no longer match the review manifest")
    item_types: dict[str, str] = {}
    with items_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            item = json.loads(line)
            blind_id = item["blind_id"]
            if blind_id in item_types:
                raise ValueError(f"Duplicate blind ID at {items_path}:{line_number}")
            item_types[blind_id] = item["artifact_type"]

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
    rating_ids = [row["blind_id"] for row in ratings]
    if len(rating_ids) != len(set(rating_ids)) or set(rating_ids) != set(item_types):
        raise ValueError("Ratings and blinded items do not contain the same unique IDs")

    ordinary_count = 0
    reflection_count = 0
    for row in ratings:
        blind_id = row["blind_id"]
        if row["artifact_type"] != item_types[blind_id]:
            raise ValueError(f"Artifact type mismatch for {blind_id}")
        if row["artifact_type"] == "ordinary_response":
            ordinary_count += 1
            if any(row[field] not in {"0", "1", "2"} for field in RATING_FIELDS):
                raise ValueError(f"Incomplete or invalid ordinal rating for {blind_id}")
        elif row["artifact_type"] == "reflection_artifact":
            reflection_count += 1
            if any(row[field] != "" for field in RATING_FIELDS):
                raise ValueError(f"Reflection ordinal field is not blank for {blind_id}")
        else:
            raise ValueError(f"Unknown artifact type for {blind_id}")
        if any(row[field] not in {"0", "1"} for field in FAILURE_FIELDS):
            raise ValueError(f"Incomplete or invalid categorical flag for {blind_id}")

    if ordinary_count != review_manifest.get("ordinary_response_count"):
        raise ValueError("Ordinary response count does not match review manifest")
    if reflection_count != review_manifest.get("reflection_artifact_count"):
        raise ValueError("Reflection artifact count does not match review manifest")

    receipt = {
        "schema_version": 1,
        "run_id": review_manifest.get("run_id"),
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "human_ratings_frozen_before_unblinding",
        "ratings_file": "ratings.csv",
        "ratings_bytes": ratings_path.stat().st_size,
        "ratings_sha256": _sha256_file(ratings_path),
        "review_items_file": "review_items.jsonl",
        "review_items_sha256": _sha256_file(items_path),
        "review_manifest_file": "review_manifest.json",
        "review_manifest_sha256": _sha256_file(manifest_path),
        "rated_item_count": len(ratings),
        "ordinary_response_count": ordinary_count,
        "reflection_artifact_count": reflection_count,
        "condition_key_opened_at_freeze": False,
    }
    with receipt_path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(receipt, indent=2) + "\n")
    return receipt


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--attest-key-unopened", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    receipt = freeze_ratings(
        args.run_dir, attest_key_unopened=args.attest_key_unopened
    )
    print(f"Frozen {receipt['rated_item_count']} ratings.")
    print(f"SHA-256: {receipt['ratings_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
