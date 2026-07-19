# SPDX-FileCopyrightText: 2026 St John Rutherford
# SPDX-License-Identifier: Apache-2.0

"""Portable, bounded tools for the local agent on Windows and Termux."""

from __future__ import annotations

import itertools
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict

from somatic_state import collect_device_snapshot, format_raw_snapshot

try:
    from ddgs import DDGS
except Exception:
    try:
        from duckduckgo_search import DDGS
    except Exception:
        DDGS = None

logger = logging.getLogger(__name__)


def get_local_time() -> str:
    """Return the local date, time, weekday, and timezone."""
    now = datetime.now().astimezone()
    return now.strftime("%A, %B %d, %Y, %I:%M %p %Z (UTC%z)")


def web_search(query: str, max_results: int = 4) -> str:
    """Search DuckDuckGo and return a small, bounded set of snippets."""
    if DDGS is None:
        return "Web search is unavailable. Install the optional web dependency from requirements.txt."
    query = str(query).strip()
    if not query:
        return "Error: search query cannot be empty."
    try:
        limit = max(1, min(int(max_results), 8))
    except (TypeError, ValueError):
        return "Error: max_results must be an integer."

    try:
        logger.info("Executing web search for %r", query)
        with DDGS() as ddgs:
            results = list(ddgs.text(query[:500], max_results=limit))
        if not results:
            return "Search yielded zero results."
        formatted = []
        for index, result in enumerate(results, 1):
            formatted.append(
                f"[{index}] {result.get('title', 'Untitled')}\n"
                f"Source: {result.get('href', '')}\n"
                f"Snippet: {result.get('body', '')}"
            )
        return "\n---\n".join(formatted)
    except Exception:
        logger.exception("Web search failed")
        return "Web search failed."


def _allowed_roots() -> list[Path]:
    configured = os.getenv("AGENT_ALLOWED_PATHS", "")
    raw_roots = [part for part in configured.split(os.pathsep) if part.strip()]
    if not raw_roots:
        raw_roots = [str(Path.home())]
    return [Path(root).expanduser().resolve() for root in raw_roots]


def _is_allowed_path(target: Path) -> bool:
    for root in _allowed_roots():
        try:
            target.relative_to(root)
            return True
        except ValueError:
            continue
    return False


def list_and_read_path(path: str, action: str = "list", max_bytes: int = 2000) -> str:
    """List or read a path under an explicitly allowed root.

    ``AGENT_ALLOWED_PATHS`` is an OS-path-separator-delimited allowlist. It
    defaults to the current user's home directory.
    """
    if not isinstance(path, str) or not path.strip():
        return "Error: path is required."
    try:
        byte_limit = max(1, min(int(max_bytes), 50_000))
    except (TypeError, ValueError):
        return "Error: max_bytes must be an integer."

    try:
        target = Path(path).expanduser().resolve()
    except (OSError, RuntimeError):
        return "Error: path could not be resolved."
    if not _is_allowed_path(target):
        roots = ", ".join(str(root) for root in _allowed_roots())
        return f"Error: path is outside the allowed roots: {roots}"
    if not target.exists():
        return f"Error: path '{target}' does not exist."

    try:
        if action == "list":
            if not target.is_dir():
                return f"Error: '{target}' is a file; use the read action."
            max_entries = 250
            sampled = list(itertools.islice(target.iterdir(), max_entries + 1))
            shown = sorted(sampled[:max_entries], key=lambda item: item.name.casefold())
            details = [f"[DIR] {item.name}" if item.is_dir() else f"[FILE] {item.name}" for item in shown]
            if len(sampled) > max_entries:
                details.append("[Truncated: more entries are available]")
            return f"Contents of {target}:\n" + ("\n".join(details) if details else "[empty]")

        if action == "read":
            if not target.is_file():
                return f"Error: '{target}' is a directory; use the list action."
            file_size = target.stat().st_size
            with target.open("r", encoding="utf-8", errors="replace") as handle:
                content = handle.read(byte_limit)
            result = f"File: {target} ({file_size} bytes):\n---\n{content}"
            if file_size > byte_limit:
                result += f"\n---\n[Truncated after {byte_limit} characters.]"
            return result

        return "Error: action must be either 'list' or 'read'."
    except OSError as exc:
        logger.warning("Filesystem tool failed for %s: %s", target, exc)
        return f"Filesystem error while accessing '{target}'."


def get_device_diagnostics() -> str:
    """Return best-effort, non-root diagnostics for Windows, Linux, and Termux."""
    return format_raw_snapshot(collect_device_snapshot())


TOOL_CATALOGUE = [
    {
        "name": "get_local_time",
        "description": "Get the device's current local date, time, and timezone.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "web_search",
        "description": "Search the live web for current information.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "max_results": {"type": "integer", "minimum": 1, "maximum": 8},
            },
            "required": ["query"],
        },
    },
    {
        "name": "list_and_read_path",
        "description": "List a directory or read a text file within AGENT_ALLOWED_PATHS.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "action": {"type": "string", "enum": ["list", "read"]},
                "max_bytes": {"type": "integer", "minimum": 1, "maximum": 50000},
            },
            "required": ["path", "action"],
        },
    },
    {
        "name": "get_device_diagnostics",
        "description": "Get best-effort RAM, battery, and thermal diagnostics for this device.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
]


def _call_web_search(arguments: Dict[str, Any]) -> str:
    return web_search(arguments.get("query", ""), arguments.get("max_results", 4))


def _call_path(arguments: Dict[str, Any]) -> str:
    return list_and_read_path(
        arguments.get("path", ""),
        arguments.get("action", "list"),
        arguments.get("max_bytes", 2000),
    )


TOOL_HANDLERS: Dict[str, Callable[[Dict[str, Any]], str]] = {
    "get_local_time": lambda _: get_local_time(),
    "web_search": _call_web_search,
    "list_and_read_path": _call_path,
    "get_device_diagnostics": lambda _: get_device_diagnostics(),
}


def call_tool(name: str, arguments: dict) -> str:
    """Validate and dispatch one registered tool call."""
    if not isinstance(arguments, dict):
        return "Error: tool arguments must be a JSON object."
    handler = TOOL_HANDLERS.get(name)
    if handler is None:
        return f"Error: tool '{name}' is not registered."
    return handler(arguments)
