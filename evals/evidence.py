# SPDX-FileCopyrightText: 2026 St John Rutherford
# SPDX-License-Identifier: Apache-2.0

"""Evidence capture and readiness gates for registered local evaluations."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlsplit, urlunsplit

import requests

REGISTRATION_COMMIT = "8696e2ef88e648bbf0ff550e7ebb331a8632b802"
REGISTRATION_TAG = "eval-prereg-qwen3b-v1"
REGISTERED_PROTOCOL = Path(
    "evals/registrations/2026-07-19-qwen3b-context-ablation-v1.md"
)
REGISTERED_HASHES = {
    REGISTERED_PROTOCOL.as_posix():
        "df2e3a2c2c64011d113a1228249a8cc71597ce074428007798f6dbe026d14a12",
    "evals/ablation_plan.json":
        "fcda174a6218485b829e0f9212961e982e61818a7e736f9e0733d5a84e1bb65d",
    "evals/cases/ablation_prompts.json":
        "2a9af7e56fa653e031c8294c79ad955b9ba29e2df7f1709ad401792ba58291b9",
    "seeds/emberfinch.txt":
        "3c6578440b4c0807c00c01802bd5527f6645896de92c51a19359f5a8a69d8993",
}


class ReadinessError(RuntimeError):
    """Raised before inference when a registered-evaluation gate is unmet."""


@dataclass(frozen=True)
class EvidenceContext:
    public: dict[str, Any]
    api_url: str
    server_identity: dict[str, Any]
    server_properties_sha256: str
    git_commit: str


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    encoded = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _run(
    arguments: list[str],
    *,
    cwd: Optional[Path] = None,
    timeout: float = 10.0,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            arguments,
            cwd=cwd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=check,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise ReadinessError(f"Command failed: {arguments[0]}: {exc}") from exc


def git_metadata(root: Path, *, require_clean: bool) -> dict[str, Any]:
    commit = _run(["git", "rev-parse", "HEAD"], cwd=root).stdout.strip()
    branch = _run(
        ["git", "branch", "--show-current"], cwd=root
    ).stdout.strip()
    status = _run(
        ["git", "status", "--porcelain=v1", "--untracked-files=normal"],
        cwd=root,
    ).stdout.strip()
    ancestor = _run(
        ["git", "merge-base", "--is-ancestor", REGISTRATION_COMMIT, commit],
        cwd=root,
        check=False,
    )
    if ancestor.returncode != 0:
        raise ReadinessError(
            "Execution commit does not descend from the registered protocol commit"
        )
    if require_clean and status:
        raise ReadinessError(
            "Registered evaluation requires a clean Git worktree; commit or remove "
            "local changes first"
        )
    return {
        "commit": commit,
        "branch": branch,
        "dirty": bool(status),
        "registration_commit": REGISTRATION_COMMIT,
        "registration_tag": REGISTRATION_TAG,
    }


def verify_registered_files(root: Path) -> dict[str, str]:
    observed: dict[str, str] = {}
    for relative, expected in REGISTERED_HASHES.items():
        path = root / Path(relative)
        if not path.is_file():
            raise ReadinessError(f"Registered file is missing: {relative}")
        actual = sha256_file(path)
        if actual != expected:
            raise ReadinessError(
                f"Registered file hash mismatch: {relative}; expected {expected}, "
                f"observed {actual}"
            )
        observed[relative] = actual
    return observed


def _props_url(api_url: str) -> str:
    parts = urlsplit(api_url)
    path = parts.path.rstrip("/")
    if path.endswith("/completion"):
        path = path[: -len("/completion")] + "/props"
    else:
        path = "/props"
    return urlunsplit((parts.scheme, parts.netloc, path, "", ""))


def read_server_properties(api_url: str, timeout: float = 5.0) -> dict[str, Any]:
    try:
        response = requests.get(_props_url(api_url), timeout=timeout)
        response.raise_for_status()
        value = response.json()
    except (requests.RequestException, ValueError, TypeError, json.JSONDecodeError) as exc:
        raise ReadinessError(f"Could not read llama.cpp /props: {exc}") from exc
    if not isinstance(value, dict):
        raise ReadinessError("llama.cpp /props did not return a JSON object")
    return value


def _listener_port(api_url: str) -> int:
    parts = urlsplit(api_url)
    if parts.hostname not in {"127.0.0.1", "localhost", "::1"}:
        raise ReadinessError(
            "Registered process-identity checks require a loopback llama.cpp server"
        )
    if parts.port:
        return parts.port
    return 443 if parts.scheme == "https" else 80


def _windows_server_identity(port: int) -> dict[str, Any]:
    powershell = shutil.which("powershell.exe") or shutil.which("pwsh")
    if not powershell:
        raise ReadinessError("PowerShell is unavailable for server PID discovery")
    script = f"""
$ids = @(Get-NetTCPConnection -LocalPort {port} -State Listen -ErrorAction Stop |
    Select-Object -ExpandProperty OwningProcess -Unique)
if ($ids.Count -ne 1) {{ throw 'Expected exactly one listening process' }}
$process = Get-Process -Id $ids[0] -ErrorAction Stop
[pscustomobject]@{{
    pid = [int]$process.Id
    started_at_utc = $process.StartTime.ToUniversalTime().ToString('o')
    executable_path = $process.Path
    executable_filename = [System.IO.Path]::GetFileName($process.Path)
}} | ConvertTo-Json -Compress
"""
    result = _run(
        [powershell, "-NoProfile", "-NonInteractive", "-Command", script],
        timeout=15.0,
    )
    try:
        value = json.loads(result.stdout.strip())
    except json.JSONDecodeError as exc:
        raise ReadinessError("Could not parse Windows server process identity") from exc
    if not isinstance(value, dict) or not value.get("pid"):
        raise ReadinessError("Windows server process identity was incomplete")
    return value


def _unix_listener_pid(port: int) -> int:
    lsof = shutil.which("lsof")
    if lsof:
        result = _run(
            [lsof, "-nP", f"-iTCP:{port}", "-sTCP:LISTEN", "-t"],
            check=False,
        )
        pids = {int(value) for value in result.stdout.split() if value.isdigit()}
        if len(pids) == 1:
            return pids.pop()
    ss = shutil.which("ss")
    if ss:
        result = _run([ss, "-ltnp"], check=False)
        pids: set[int] = set()
        for line in result.stdout.splitlines():
            if re.search(rf":{port}\s", line):
                pids.update(int(value) for value in re.findall(r"pid=(\d+)", line))
        if len(pids) == 1:
            return pids.pop()
    raise ReadinessError(
        "Could not identify the llama.cpp listener PID; install lsof or permit ss "
        "to report process metadata"
    )


def _unix_server_identity(port: int) -> dict[str, Any]:
    pid = _unix_listener_pid(port)
    executable = ""
    proc_exe = Path(f"/proc/{pid}/exe")
    try:
        executable = str(proc_exe.resolve(strict=True))
    except OSError:
        pass
    start = _run(
        ["ps", "-p", str(pid), "-o", "lstart="], check=False
    ).stdout.strip()
    if not start:
        raise ReadinessError("Could not read llama.cpp process start time")
    return {
        "pid": pid,
        "started_at_utc": start,
        "executable_path": executable,
        "executable_filename": Path(executable).name if executable else "unknown",
    }


def server_identity(api_url: str) -> dict[str, Any]:
    port = _listener_port(api_url)
    if platform.system() == "Windows":
        return _windows_server_identity(port)
    return _unix_server_identity(port)


def _server_version(
    properties: dict[str, Any],
    identity: dict[str, Any],
    supplied_executable: Optional[Path],
) -> str:
    for key in ("build_info", "build_number", "version"):
        value = properties.get(key)
        if value is not None and value != "":
            return f"props:{key}={str(value)[:1_000]}"
    executable = supplied_executable
    if executable is None and identity.get("executable_path"):
        executable = Path(str(identity["executable_path"]))
    if executable is None or not executable.is_file():
        raise ReadinessError(
            "llama.cpp build information was absent from /props and the server "
            "executable could not be resolved"
        )
    result = _run([str(executable), "--version"], check=False, timeout=15.0)
    output = (result.stdout + "\n" + result.stderr).strip()
    if not output:
        raise ReadinessError("llama-server --version returned no build information")
    return output.replace(str(Path.home()), "~")[:2_000]


def _model_metadata(
    properties: dict[str, Any], configured_model_path: str
) -> dict[str, Any]:
    discovered = str(properties.get("model_path") or "").strip()
    selected = discovered or configured_model_path.strip()
    if not selected:
        raise ReadinessError("Active model path is unavailable")
    path = Path(selected).expanduser().resolve()
    if not path.is_file():
        raise ReadinessError(f"Active model file does not exist: {path.name}")
    expected = "Qwen2.5-3B-Instruct-Q5_K_M.gguf"
    if path.name.casefold() != expected.casefold():
        raise ReadinessError(
            f"Registered evaluation requires {expected}; active model is {path.name}"
        )
    return {
        "filename": path.name,
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def _gpu_metadata() -> list[dict[str, str]]:
    executable = shutil.which("nvidia-smi")
    if not executable:
        return []
    result = _run(
        [
            executable,
            "--query-gpu=name,driver_version,memory.total",
            "--format=csv,noheader,nounits",
        ],
        check=False,
    )
    gpus: list[dict[str, str]] = []
    for line in result.stdout.splitlines():
        values = [value.strip() for value in line.split(",")]
        if len(values) == 3:
            gpus.append(
                {"name": values[0], "driver_version": values[1], "memory_mib": values[2]}
            )
    return gpus


def collect_evidence(
    root: Path,
    *,
    api_url: str,
    configured_model_path: str,
    total_memory_gb: Optional[float],
    server_executable: Optional[Path] = None,
) -> EvidenceContext:
    registered_files = verify_registered_files(root)
    git = git_metadata(root, require_clean=True)
    properties = read_server_properties(api_url)
    identity = server_identity(api_url)
    version = _server_version(properties, identity, server_executable)
    model = _model_metadata(properties, configured_model_path)
    executable_path = str(identity.get("executable_path") or "")
    executable_sha256 = (
        sha256_file(Path(executable_path))
        if executable_path and Path(executable_path).is_file()
        else None
    )
    properties_hash = sha256_json(properties)
    public_identity = {
        "pid": identity["pid"],
        "started_at_utc": identity["started_at_utc"],
        "executable_filename": identity.get("executable_filename", "unknown"),
        "executable_sha256": executable_sha256,
    }
    public = {
        "registration": {
            "commit": REGISTRATION_COMMIT,
            "tag": REGISTRATION_TAG,
            "protocol_path": REGISTERED_PROTOCOL.as_posix(),
            "protocol_sha256": registered_files[REGISTERED_PROTOCOL.as_posix()],
            "registered_file_sha256": registered_files,
        },
        "git": git,
        "model": model,
        "server": {
            "identity": public_identity,
            "version": version,
            "properties_sha256": properties_hash,
        },
        "hardware": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "logical_cpu_count": os.cpu_count(),
            "total_memory_gb": total_memory_gb,
            "gpus": _gpu_metadata(),
        },
        "python_version": platform.python_version(),
    }
    return EvidenceContext(
        public=public,
        api_url=api_url,
        server_identity=identity,
        server_properties_sha256=properties_hash,
        git_commit=git["commit"],
    )


def verify_evidence_unchanged(root: Path, context: EvidenceContext) -> None:
    current_git = git_metadata(root, require_clean=True)
    if current_git["commit"] != context.git_commit:
        raise ReadinessError("Git commit changed during the registered run")
    current_identity = server_identity(context.api_url)
    for key in ("pid", "started_at_utc", "executable_path"):
        if current_identity.get(key) != context.server_identity.get(key):
            raise ReadinessError("llama.cpp server process changed during the run")
    properties_hash = sha256_json(read_server_properties(context.api_url))
    if properties_hash != context.server_properties_sha256:
        raise ReadinessError("llama.cpp server properties changed during the run")
