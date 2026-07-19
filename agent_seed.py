# SPDX-FileCopyrightText: 2026 St John Rutherford
# SPDX-License-Identifier: Apache-2.0

"""Validated, immutable archetype seed loading."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ArchetypeSeed:
    """One startup-loaded orientation shared by every model inference."""

    text: str
    path: Path | None
    sha256: str | None

    @property
    def name(self) -> str | None:
        return self.path.stem if self.path else None


def load_archetype_seed(
    path: Path,
    *,
    enabled: bool = True,
    max_bytes: int = 16_384,
) -> ArchetypeSeed:
    """Load a bounded UTF-8 seed once, failing closed on invalid configuration."""
    if not enabled:
        return ArchetypeSeed(text="", path=None, sha256=None)
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise ValueError(f"Could not read archetype seed {path}: {exc}") from exc
    if not raw:
        raise ValueError(f"Archetype seed is empty: {path}")
    if len(raw) > max_bytes:
        raise ValueError(
            f"Archetype seed exceeds {max_bytes} bytes: {path}"
        )
    try:
        text = raw.decode("utf-8").strip()
    except UnicodeDecodeError as exc:
        raise ValueError(f"Archetype seed must be valid UTF-8: {path}") from exc
    if not text:
        raise ValueError(f"Archetype seed contains no text: {path}")
    return ArchetypeSeed(
        text=text,
        path=path,
        sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
    )
