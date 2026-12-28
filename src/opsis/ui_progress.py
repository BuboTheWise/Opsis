"""Parse renderer progress lines and derive TUI health summaries."""

from __future__ import annotations

import re
from typing import Any

from opsis.progress import format_duration

CLIP_TOLERANCE_S = 0.45

STEP_RE = re.compile(
    r"\[(?P<step>\d+)\s*/\s*(?P<steps>\d+)\]"
    r"(?:\s*Sliding Window\s*(?P<window>\d+)\s*/\s*(?P<windows>\d+))?"
    r"(?:\s*-\s*(?P<stage>[^|\r\n]+))?"
    r"(?:\|\s*Phase\s*(?P<phase>\d+)\s*/\s*(?P<phases>\d+)\s*(?P<phase_name>[^\r\n]+))?",
    re.IGNORECASE,
)
WINDOW_RE = re.compile(r"Sliding Window\s*(\d+)\s*/\s*(\d+)", re.IGNORECASE)
PHASE_RE = re.compile(r"Phase\s*(\d+)\s*/\s*(\d+)\s*([^\r\n|]+)", re.IGNORECASE)
LOAD_RE = re.compile(r"(loading|preload|vram|model load|loaded model)", re.IGNORECASE)
ATTEMPT_RE = re.compile(r"attempt\s+(\d+)", re.IGNORECASE)
QA_CODE_RE = re.compile(
    r"\b(BLACK_FRAMES|FROZEN_CLIP|INVALID_VIDEO|FLICKER_SPIKE|DURATION_MISMATCH|RESOLUTION_MISMATCH|FPS_MISMATCH|UNKNOWN_MODEL_TYPE)\b"
)


def parse_renderer_progress(line: str) -> dict[str, Any] | None:
    text = " ".join(str(line or "").replace("\r", " ").split())
    if not text:
        return None
    info: dict[str, Any] = {"raw": text}
    match = STEP_RE.search(text)
    if match:
        info["step"] = int(match.group("step"))
        info["steps"] = int(match.group("steps"))
        if match.group("window"):
            info["window"] = int(match.group("window"))
            info["windows"] = int(match.group("windows"))
        if match.group("stage"):
            info["stage"] = match.group("stage").strip(" -")
        if match.group("phase"):
            info["phase"] = int(match.group("phase"))
            info["phases"] = int(match.group("phases"))
            info["phase_name"] = (match.group("phase_name") or "").strip()
    window = WINDOW_RE.search(text)
    if window and "window" not in info:
        info["window"] = int(window.group(1))
        info["windows"] = int(window.group(2))
    phase = PHASE_RE.search(text)
    if phase and "phase" not in info:
        info["phase"] = int(phase.group(1))
        info["phases"] = int(phase.group(2))
        info["phase_name"] = phase.group(3).strip()
    if LOAD_RE.search(text):
        info["loading"] = True
        info.setdefault("stage", "model load")
    attempt = ATTEMPT_RE.search(text)
    if attempt:
        info["attempt"] = int(attempt.group(1))
    if len(info) == 1:
        return None
    return info


def format_inner_progress(info: dict[str, Any] | None) -> str:
    if not info:
        return "idle"
    parts: list[str] = []
    if info.get("loading") and not info.get("step"):
        parts.append("model load / VRAM preload")
    if info.get("window") and info.get("windows"):
        parts.append(f"window {info['window']}/{info['windows']}")
    if info.get("step") and info.get("steps"):
        parts.append(f"denoise {info['step']}/{info['steps']}")
    if info.get("phase_name"):
        parts.append(str(info["phase_name"]))
    elif info.get("stage"):
        parts.append(str(info["stage"]))
    return " · ".join(parts) if parts else str(info.get("raw") or "working")


def health_counts(state: dict[str, Any], *, max_attempts: int = 3) -> dict[str, int]:
    counts = {
        "passed": 0,
        "failed": 0,
        "retrying": 0,
        "active": 0,
        "pending": 0,
        "skipped": 0,
        "total": 0,
    }
    for item in state.get("items") or []:
        counts["total"] += 1
        status = item.get("status")
        attempt = item.get("attempt")
        if status == "passed":
            counts["passed"] += 1
        elif status == "reused":
            counts["skipped"] += 1
        elif status == "failed":
            counts["failed"] += 1
        elif status == "running":
            counts["active"] += 1
            if isinstance(attempt, int) and attempt > 1:
                counts["retrying"] += 1
        else:
            counts["pending"] += 1
    done = counts["passed"] + counts["failed"] + counts["skipped"]
    counts["percent"] = int(round(done / counts["total"] * 100)) if counts["total"] else 0
    counts["max_attempts"] = max_attempts
    return counts


def _fmt_clip_seconds(value: Any) -> str:
    if value is None:
        return "--"
    try:
        return f"{float(value):.2f}s"
    except (TypeError, ValueError):
        return "--"


def clip_duration_mismatch(item: dict[str, Any], *, tolerance_s: float = CLIP_TOLERANCE_S) -> bool:
    expected = item.get("expected_duration_s")
    if expected is None:
        expected = item.get("duration_s")
    measured = item.get("measured_duration_s")
    if expected is None or measured is None:
        return False
    try:
        return abs(float(measured) - float(expected)) > float(tolerance_s)
    except (TypeError, ValueError):
        return False


def format_clip_column(item: dict[str, Any]) -> str:
    if item.get("stage") == "keyframes":
        return "--"
    expected = item.get("expected_duration_s")
    if expected is None:
        expected = item.get("duration_s")
    text = f"{_fmt_clip_seconds(expected)} / {_fmt_clip_seconds(item.get('measured_duration_s'))}"
    if clip_duration_mismatch(item):
        text += " !"
    return text


def live_render_seconds(item: dict[str, Any], run: dict[str, Any] | None = None) -> float | None:
    render_s = item.get("render_s")
    if item.get("status") != "running":
        try:
            return None if render_s is None else float(render_s)
        except (TypeError, ValueError):
            return None
    started = item.get("render_started_elapsed_s")
    elapsed_now = None if not run else run.get("elapsed_s")
    live = None
    if started is not None and elapsed_now is not None:
        try:
            live = max(0.0, float(elapsed_now) - float(started))
        except (TypeError, ValueError):
            live = None
    recorded = None
    try:
        recorded = None if render_s is None else float(render_s)
    except (TypeError, ValueError):
        recorded = None
    if live is None:
        return recorded
    if recorded is None:
        return live
    return max(live, recorded)


def format_render_column(item: dict[str, Any], run: dict[str, Any] | None = None) -> str:
    status = item.get("status")
    if status == "reused":
        return "reused"
    if status == "queued":
        return "--"
    seconds = live_render_seconds(item, run)
    if seconds is None:
        return "--" if status != "running" else "0s"
    return format_duration(seconds)


def anomaly_alerts(state: dict[str, Any], *, max_attempts: int = 3) -> list[str]:
    alerts: list[str] = []
    items = list(state.get("items") or [])
    failed = [item for item in items if item.get("status") == "failed"]
    if failed:
        codes = []
        for item in failed:
            error = str(item.get("error") or "")
            match = QA_CODE_RE.search(error)
            codes.append(match.group(1) if match else error or "failed")
        alerts.append(
            f"{len(failed)} shot(s) failed QA ({', '.join(sorted(set(codes)))}). "
            "Inspect the failed shots before spending more GPU time."
        )
    retrying = [
        item for item in items
        if item.get("status") == "running" and isinstance(item.get("attempt"), int) and int(item["attempt"]) > 1
    ]
    if retrying:
        labels = []
        for item in retrying:
            label = f"{item['id']} (attempt {item['attempt']}/{max_attempts})"
            reason = " ".join(str(item.get("error") or "").split())
            if reason:
                label += f" — {reason}"
            labels.append(label)
        systemic = (
            len(retrying) >= 2
            or bool(failed)
            or any(int(item["attempt"]) >= 3 for item in retrying)
        )
        if systemic:
            alerts.append(
                "Retrying " + ", ".join(labels) + ". Repeated QA failures usually mean a systemic problem."
            )
        else:
            alerts.append("Retrying " + labels[0])
    consecutive = 1
    last_code = None
    worst = 1
    worst_code = None
    for item in items:
        if item.get("status") != "failed":
            consecutive = 1
            last_code = None
            continue
        match = QA_CODE_RE.search(str(item.get("error") or ""))
        code = match.group(1) if match else str(item.get("error") or "failed")
        if code == last_code:
            consecutive += 1
        else:
            consecutive = 1
            last_code = code
        if consecutive > worst:
            worst = consecutive
            worst_code = code
    if worst >= 2 and worst_code:
        alerts.append(
            f"{worst} consecutive shots failed with {worst_code}. "
            "Stop or inspect before burning more GPU hours; retries will likely fail the same way."
        )
    return alerts
