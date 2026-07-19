# SPDX-FileCopyrightText: 2026 St John Rutherford
# SPDX-License-Identifier: Apache-2.0

"""Structured physical telemetry and deterministic symbolic embodiment."""

from __future__ import annotations

import ctypes
import json
import logging
import os
import platform
import shutil
import subprocess
import threading
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from agent_core import LLaMAAgent

logger = logging.getLogger(__name__)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return ""


@dataclass(frozen=True)
class DeviceSnapshot:
    observed_at: str
    source: str = "wrapper_host"
    memory_percent: Optional[float] = None
    memory_total_gb: Optional[float] = None
    memory_available_gb: Optional[float] = None
    battery_percent: Optional[int] = None
    external_power: Optional[bool] = None
    charging: Optional[bool] = None
    temperature_celsius: Optional[float] = None
    temperature_source: Optional[str] = None


@dataclass(frozen=True)
class SomaticState:
    memory: str
    thermal: str
    power: str
    severity: str
    phrase: str
    observed_at: str
    source: str = "wrapper_host"
    thermal_source: str = "unavailable"

    @property
    def state_key(self) -> str:
        return f"memory:{self.memory}|thermal:{self.thermal}|power:{self.power}"

    def age_seconds(self, now: Optional[datetime] = None) -> int:
        try:
            observed = datetime.fromisoformat(self.observed_at)
            current = now or datetime.now(timezone.utc)
            return max(0, int((current - observed).total_seconds()))
        except (TypeError, ValueError):
            return 0

    def prompt_text(self) -> str:
        coverage = (
            "partial"
            if "unknown" in {self.memory, self.thermal, self.power}
            else "complete"
        )
        alert = "none" if self.severity == "comfortable" else self.severity
        if coverage == "complete":
            severity_text = f"alert_level={alert}"
        else:
            severity_text = (
                "overall_alert=unknown; "
                f"known_signal_alert={alert}"
            )
        return (
            f"source={self.source}; representation=symbolic_device_telemetry; "
            f"memory={self.memory}; thermal={self.thermal}; "
            f"thermal_source={self.thermal_source}; power={self.power}; "
            f"{severity_text}; coverage={coverage}; "
            f"age_seconds={self.age_seconds()}\n"
            f"{self.phrase}"
        )


class _WindowsMemoryStatus(ctypes.Structure):
    _fields_ = [
        ("length", ctypes.c_ulong),
        ("memory_load", ctypes.c_ulong),
        ("total_physical", ctypes.c_ulonglong),
        ("available_physical", ctypes.c_ulonglong),
        ("total_page_file", ctypes.c_ulonglong),
        ("available_page_file", ctypes.c_ulonglong),
        ("total_virtual", ctypes.c_ulonglong),
        ("available_virtual", ctypes.c_ulonglong),
        ("available_extended_virtual", ctypes.c_ulonglong),
    ]


class _WindowsPowerStatus(ctypes.Structure):
    _fields_ = [
        ("ac_line_status", ctypes.c_ubyte),
        ("battery_flag", ctypes.c_ubyte),
        ("battery_life_percent", ctypes.c_ubyte),
        ("system_status_flag", ctypes.c_ubyte),
        ("battery_life_time", ctypes.c_ulong),
        ("battery_full_life_time", ctypes.c_ulong),
    ]


def _windows_snapshot() -> DeviceSnapshot:
    values = {}
    try:
        memory = _WindowsMemoryStatus()
        memory.length = ctypes.sizeof(_WindowsMemoryStatus)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)):
            total = memory.total_physical / (1024**3)
            available = memory.available_physical / (1024**3)
            values.update(
                memory_percent=round((1.0 - available / total) * 100.0, 1),
                memory_total_gb=round(total, 2),
                memory_available_gb=round(available, 2),
            )
    except (AttributeError, OSError, ZeroDivisionError):
        logger.debug("Windows memory telemetry unavailable", exc_info=True)

    try:
        power = _WindowsPowerStatus()
        if ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(power)):
            external = power.ac_line_status == 1 if power.ac_line_status in {0, 1} else None
            battery = (
                int(power.battery_life_percent)
                if power.battery_life_percent <= 100
                else None
            )
            charging = (
                bool(power.battery_flag & 8)
                if power.battery_flag != 255
                else None
            )
            values.update(
                battery_percent=battery,
                external_power=external,
                charging=charging,
            )
    except (AttributeError, OSError):
        logger.debug("Windows power telemetry unavailable", exc_info=True)

    return DeviceSnapshot(observed_at=_utc_now(), **values)


def _linux_snapshot() -> DeviceSnapshot:
    values = {}
    meminfo = {}
    for line in _read_text(Path("/proc/meminfo")).splitlines():
        key, separator, value = line.partition(":")
        if separator:
            meminfo[key] = value.strip().split()[0]
    try:
        total = int(meminfo["MemTotal"]) / (1024 * 1024)
        available = int(meminfo["MemAvailable"]) / (1024 * 1024)
        values.update(
            memory_percent=round((1.0 - available / total) * 100.0, 1),
            memory_total_gb=round(total, 2),
            memory_available_gb=round(available, 2),
        )
    except (KeyError, ValueError, ZeroDivisionError):
        pass

    temperatures = []
    for node in Path("/sys/class/thermal").glob("thermal_zone*/temp"):
        try:
            raw = float(_read_text(node))
            temperature = raw / 1000 if abs(raw) > 500 else raw
            if -30 <= temperature <= 150:
                temperatures.append(temperature)
        except ValueError:
            continue
    if temperatures:
        values["temperature_celsius"] = round(max(temperatures), 1)
        values["temperature_source"] = "device_sensor"

    for root in Path("/sys/class/power_supply").glob("*"):
        capacity = _read_text(root / "capacity")
        if not capacity:
            continue
        try:
            battery = max(0, min(100, int(capacity)))
        except ValueError:
            continue
        status = _read_text(root / "status").casefold()
        values.update(
            battery_percent=battery,
            external_power=status in {"charging", "full", "not charging"},
            charging=status == "charging",
        )
        break
    return DeviceSnapshot(observed_at=_utc_now(), **values)


def _nvidia_gpu_temperature() -> Optional[float]:
    """Return the hottest NVIDIA GPU temperature without collecting identifiers."""
    executable = shutil.which("nvidia-smi")
    if not executable:
        return None
    command = [
        executable,
        "--query-gpu=temperature.gpu",
        "--format=csv,noheader,nounits",
    ]
    kwargs = {
        "capture_output": True,
        "text": True,
        "timeout": 2.0,
        "check": False,
    }
    if platform.system() == "Windows":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        result = subprocess.run(command, **kwargs)
    except (OSError, subprocess.SubprocessError):
        logger.debug("NVIDIA GPU temperature unavailable", exc_info=True)
        return None
    if result.returncode != 0:
        return None
    temperatures = []
    for line in result.stdout.splitlines():
        try:
            temperature = float(line.strip())
        except ValueError:
            continue
        if -30 <= temperature <= 150:
            temperatures.append(temperature)
    return round(max(temperatures), 1) if temperatures else None


def collect_device_snapshot() -> DeviceSnapshot:
    """Collect only bounded physical operating metrics from the wrapper host."""
    system = platform.system()
    if system == "Windows":
        snapshot = _windows_snapshot()
    elif system == "Linux":
        snapshot = _linux_snapshot()
    else:
        snapshot = DeviceSnapshot(observed_at=_utc_now())
    gpu_temperature = _nvidia_gpu_temperature()
    if gpu_temperature is not None:
        snapshot = replace(
            snapshot,
            temperature_celsius=gpu_temperature,
            temperature_source="nvidia_gpu",
        )
    return snapshot


def _memory_band(percent: Optional[float], previous: Optional[str]) -> str:
    if percent is None:
        return "unknown"
    if previous == "pressured" and percent >= 80:
        return "pressured"
    if previous == "crowded" and percent >= 65:
        return "crowded" if percent < 85 else "pressured"
    if percent >= 85:
        return "pressured"
    if percent >= 70:
        return "crowded"
    return "open"


def _thermal_band(celsius: Optional[float], previous: Optional[str]) -> str:
    if celsius is None:
        return "unknown"
    if previous == "hot" and celsius >= 75:
        return "hot"
    if previous == "warm" and celsius >= 65:
        return "warm" if celsius < 80 else "hot"
    if celsius >= 80:
        return "hot"
    if celsius >= 70:
        return "warm"
    return "comfortable"


def _power_band(snapshot: DeviceSnapshot) -> str:
    if snapshot.charging:
        return "charging"
    if snapshot.external_power:
        return "external"
    if snapshot.battery_percent is None:
        return "unknown"
    if snapshot.battery_percent <= 10:
        return "critical"
    if snapshot.battery_percent <= 20:
        return "low"
    return "steady"


def classify_snapshot(
    snapshot: DeviceSnapshot, previous: Optional[SomaticState] = None
) -> SomaticState:
    """Reduce factual telemetry into stable, auditable canonical bands."""
    memory = _memory_band(snapshot.memory_percent, previous.memory if previous else None)
    thermal = _thermal_band(
        snapshot.temperature_celsius, previous.thermal if previous else None
    )
    power = _power_band(snapshot)

    severity = "comfortable"
    if memory in {"crowded", "pressured"} or thermal == "warm" or power == "low":
        severity = "notice"
    if thermal == "hot" or power == "critical":
        severity = "warning"

    memory_phrase = {
        "unknown": "",
        "open": "The workbench has room.",
        "crowded": "The workbench is growing crowded.",
        "pressured": "The workbench is pressed close at its edges.",
    }[memory]
    thermal_phrase = {
        "unknown": "",
        "comfortable": "The forge burns steadily.",
        "warm": "The forge is running warm.",
        "hot": "The forge is burning too fiercely.",
    }[thermal]
    power_phrase = {
        "unknown": "",
        "external": "The ember draws from an external current.",
        "charging": "The ember is replenishing.",
        "steady": "The ember holds steady.",
        "low": "The ember is thinning.",
        "critical": "The ember needs shelter soon.",
    }[power]
    phrases = [phrase for phrase in (thermal_phrase, memory_phrase, power_phrase) if phrase]
    rendered_phrase = " ".join(phrases) or "The instruments offer no current reading."
    return SomaticState(
        memory=memory,
        thermal=thermal,
        power=power,
        severity=severity,
        phrase=rendered_phrase,
        observed_at=snapshot.observed_at,
        source=snapshot.source,
        thermal_source=(
            (snapshot.temperature_source or "device_sensor")
            if snapshot.temperature_celsius is not None
            else "unavailable"
        ),
    )


def format_raw_snapshot(snapshot: DeviceSnapshot) -> str:
    """Render exact available measurements for the explicit diagnostics tool."""
    lines = [
        "Device telemetry source: wrapper_host",
        f"Observed: {snapshot.observed_at}",
    ]
    if snapshot.memory_percent is None:
        lines.append("Memory: unavailable")
    else:
        detail = f"{snapshot.memory_percent:.1f}% used"
        if snapshot.memory_total_gb is not None and snapshot.memory_available_gb is not None:
            detail += (
                f" ({snapshot.memory_available_gb:.2f} GB available / "
                f"{snapshot.memory_total_gb:.2f} GB total)"
            )
        lines.append("Memory: " + detail)
    if snapshot.battery_percent is None:
        supply = "external" if snapshot.external_power else "unavailable"
        lines.append("Power supply: " + supply)
    else:
        if snapshot.charging:
            supply = "external (charging)"
        elif snapshot.external_power:
            supply = "external"
        else:
            supply = "battery"
        lines.append(
            f"Battery: {snapshot.battery_percent}%; power supply: {supply}"
        )
    if snapshot.temperature_celsius is None:
        lines.append("Thermal: unavailable")
    else:
        label = {
            "nvidia_gpu": "NVIDIA GPU",
            "device_sensor": "device sensor",
        }.get(snapshot.temperature_source or "", "sensor")
        lines.append(f"Thermal ({label}): {snapshot.temperature_celsius:.1f} °C")
    return "\n".join(lines)


class SomaticMonitor:
    """Refresh one replaceable symbolic state without invoking the model."""

    def __init__(self, agent: "LLaMAAgent"):
        self.agent = agent
        self.config = agent.config
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.last_snapshot: Optional[DeviceSnapshot] = None

    def sample(self) -> SomaticState:
        snapshot = collect_device_snapshot()
        self.last_snapshot = snapshot
        previous = self.agent.get_somatic_state(include_stale=True)
        state = classify_snapshot(snapshot, previous)
        changed = previous is None or previous.state_key != state.state_key
        self.agent.set_somatic_state(state)
        if changed:
            self._append_transition(snapshot, state, "initial" if previous is None else "transition")
            logger.info("Somatic state %s: %s", state.state_key, state.phrase)
        return state

    def start(self) -> bool:
        if not self.config.somatic_monitor_enabled:
            return False
        if self._thread and self._thread.is_alive():
            return True
        self.sample()
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run, name="somatic-monitor", daemon=True
        )
        self._thread.start()
        return True

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=max(1.0, self.config.somatic_sample_seconds * 0.1))

    def _run(self) -> None:
        while not self._stop_event.wait(self.config.somatic_sample_seconds):
            try:
                self.sample()
            except Exception:
                logger.exception("Somatic telemetry sample failed")

    def _append_transition(
        self, snapshot: DeviceSnapshot, state: SomaticState, event: str
    ) -> None:
        record = {
            "schema_version": 1,
            "event": event,
            "snapshot": asdict(snapshot),
            "state": asdict(state),
        }
        try:
            self.config.memory_dir.mkdir(parents=True, exist_ok=True)
            with self.config.somatic_journal_file.open(
                "a", encoding="utf-8", newline="\n"
            ) as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
        except (OSError, TypeError, ValueError) as exc:
            logger.warning("Could not append somatic journal: %s", exc)
