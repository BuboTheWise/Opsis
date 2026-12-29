"""Storyboard craft statistics.

Reads an opsis-storyboard/1 document and reports framing mix, camera-motion
mix, hands-as-subject share, shot-length stats, beat-grid cut alignment, and
anchor-set returns. Classification uses declared shot fields when present and
falls back to prompt text. No clips or models are required.
"""

from __future__ import annotations

import re
import statistics
from typing import Any

FRAMING_ORDER = ("ecu", "cu", "mcu", "ms", "mws", "ws", "insert", "unknown")
MOTION_ORDER = (
    "push-in",
    "pull-back",
    "track",
    "orbit",
    "crane",
    "pan",
    "static",
    "mixed",
    "unspecified",
)

_MCU_RE = re.compile(
    r"\b(medium[- ]close[- ]?ups?|medium close|mcu|chest[- ]up|head and shoulders|over[- ]the[- ]shoulder)\b",
    re.IGNORECASE,
)
_ECU_RE = re.compile(
    r"\b(extreme close[- ]?ups?|extreme macro|ecu|macro close[- ]?up|macro shot|macro)\b",
    re.IGNORECASE,
)
_CU_RE = re.compile(
    r"\b(close[- ]?ups?|closeup|tight close|tight cinematic close)\b",
    re.IGNORECASE,
)
_MWS_RE = re.compile(r"\b(medium[- ]wide|cowboy shot)\b", re.IGNORECASE)
_MS_RE = re.compile(r"\b(medium shots?|mid[- ]shot|waist[- ]up)\b", re.IGNORECASE)
_WS_RE = re.compile(
    r"\b(wide shots?|wide establishing|establishing shot|full[- ]length|full[- ]body|"
    r"aerial|long shot|high wide|sweeping high wide)\b",
    re.IGNORECASE,
)
_INSERT_RE = re.compile(
    r"\b(insert|macro shot of|close-up of raindrops|circuit boards)\b",
    re.IGNORECASE,
)

_HANDS_SUBJECT_RE = re.compile(
    r"("
    r"hands[- ]only|"
    r"two hands|"
    r"woman's two hands|"
    r"(?:close-up|closeup) of [^,]{0,40}hands|"
    r"hands assembling|"
    r"no face or head in frame"
    r")",
    re.IGNORECASE,
)
_FACE_RE = re.compile(r"\b(face|portrait|eyes|gaze|singing)\b", re.IGNORECASE)

_PUSH_RE = re.compile(
    r"\b(push[- ]in|dolly[- ]in|dolly in|macro push)\b",
    re.IGNORECASE,
)
_PULL_RE = re.compile(
    r"\b(pull[- ]back|pull[- ]out|dolly[- ]back|dolly back|dolly out)\b",
    re.IGNORECASE,
)
_TRACK_RE = re.compile(
    r"\b(track(?:ing)?(?: shot)?|lateral dolly|lateral slide|trucking)\b",
    re.IGNORECASE,
)
_ORBIT_RE = re.compile(r"\b(orbit|arc around|slow arc|dolly around)\b", re.IGNORECASE)
_CRANE_RE = re.compile(r"\b(crane(?: up| down)?|descending crane)\b", re.IGNORECASE)
_PAN_RE = re.compile(r"\b(pan(?:s|ning)?|tilt(?:s|ing)?)\b", re.IGNORECASE)
_STATIC_RE = re.compile(
    r"\b(static frame|almost static|almost still|locked[- ]off|no camera move)\b",
    re.IGNORECASE,
)

_MOTION_PATTERNS = (
    ("push-in", _PUSH_RE),
    ("pull-back", _PULL_RE),
    ("track", _TRACK_RE),
    ("orbit", _ORBIT_RE),
    ("crane", _CRANE_RE),
    ("pan", _PAN_RE),
)


def _shot_text(shot: dict[str, Any], *keys: str) -> str:
    return " ".join(str(shot.get(key) or "") for key in keys)


def classify_framing(shot: dict[str, Any]) -> str:
    declared = shot.get("framing") or shot.get("shot_type")
    if isinstance(declared, str) and declared.strip():
        token = declared.strip().lower().replace("_", "-")
        aliases = {
            "extreme-close-up": "ecu",
            "extreme close-up": "ecu",
            "close-up": "cu",
            "closeup": "cu",
            "medium-close-up": "mcu",
            "medium close-up": "mcu",
            "medium-shot": "ms",
            "medium shot": "ms",
            "medium-wide": "mws",
            "wide": "ws",
            "wide-shot": "ws",
        }
        if token in FRAMING_ORDER:
            return token
        if token in aliases:
            return aliases[token]
    keyframe = str(shot.get("keyframe_prompt") or "")
    motion = str(shot.get("motion_prompt") or "")
    for text in (keyframe, motion, _shot_text(shot, "framing", "shot_type")):
        found = _framing_from_text(text)
        if found:
            return found
    if hands_are_main_subject(shot) and not _FACE_RE.search(keyframe):
        return "cu"
    if _INSERT_RE.search(keyframe) and shot.get("persona") is None:
        return "insert"
    return "unknown"


def _framing_from_text(text: str) -> str | None:
    if not text:
        return None
    if _MCU_RE.search(text):
        return "mcu"
    if _ECU_RE.search(text):
        return "ecu"
    if _MWS_RE.search(text):
        return "mws"
    if _WS_RE.search(text):
        return "ws"
    if _CU_RE.search(text):
        return "cu"
    if _MS_RE.search(text):
        return "ms"
    return None


def classify_motion(shot: dict[str, Any]) -> str:
    declared = shot.get("camera_motion") or shot.get("camera")
    if isinstance(declared, str) and declared.strip():
        token = declared.strip().lower().replace("_", "-")
        if token in MOTION_ORDER:
            return token
    text = str(shot.get("motion_prompt") or "")
    hits = [name for name, pattern in _MOTION_PATTERNS if pattern.search(text)]
    if len(hits) > 1:
        return "mixed"
    if hits:
        return hits[0]
    if _STATIC_RE.search(text):
        return "static"
    return "unspecified"


def hands_are_main_subject(shot: dict[str, Any]) -> bool:
    declared = shot.get("hands_subject")
    if isinstance(declared, bool):
        return declared
    text = _shot_text(shot, "keyframe_prompt", "motion_prompt")
    if _HANDS_SUBJECT_RE.search(text):
        return True
    keyframe = str(shot.get("keyframe_prompt") or "")
    if (
        shot.get("persona") is None
        and re.search(r"\bhands?\b", text, re.IGNORECASE)
        and (_CU_RE.search(keyframe) or _ECU_RE.search(keyframe) or _MCU_RE.search(keyframe))
        and not _FACE_RE.search(keyframe)
    ):
        return True
    return False


def _as_float_list(value: Any) -> list[float]:
    if not isinstance(value, list):
        return []
    out: list[float] = []
    for item in value:
        if isinstance(item, (int, float)):
            out.append(float(item))
    return out


def _beats_from_half(half: dict[str, Any], start: float, end: float) -> list[float]:
    bpm = half.get("bpm")
    if not isinstance(bpm, (int, float)) or bpm <= 0:
        return []
    phase = half.get("phase_s", 0.0)
    if not isinstance(phase, (int, float)):
        phase = 0.0
    period = 60.0 / float(bpm)
    t = float(phase)
    if t > start:
        while t - period >= start - 1e-9:
            t -= period
    while t < start - 1e-9:
        t += period
    beats: list[float] = []
    guard = 0
    while t <= end + 1e-9:
        guard += 1
        if guard > 20000:
            break
        beats.append(round(t, 6))
        t += period
    return beats


def beat_times(board: dict[str, Any]) -> list[float]:
    grid = board.get("beat_grid")
    if isinstance(grid, dict):
        listed = _as_float_list(grid.get("beats_s"))
        if listed:
            return listed
        duration = float(board.get("duration_s") or 0.0)
        halves: list[float] = []
        first = grid.get("first_half")
        second = grid.get("second_half")
        if isinstance(first, dict):
            until = first.get("until_s", duration)
            if not isinstance(until, (int, float)):
                until = duration
            halves.extend(_beats_from_half(first, 0.0, float(until)))
        if isinstance(second, dict):
            start = second.get("from_s", 0.0)
            if not isinstance(start, (int, float)):
                start = 0.0
            halves.extend(_beats_from_half(second, float(start), duration or 1e9))
        if halves:
            return halves
    listed = _as_float_list(board.get("beats_s"))
    if listed:
        return listed
    bpm = board.get("bpm")
    duration = board.get("duration_s")
    if isinstance(bpm, (int, float)) and bpm > 0 and isinstance(duration, (int, float)):
        return _beats_from_half({"bpm": bpm, "phase_s": 0.0}, 0.0, float(duration))
    return []


def _shot_setting(shot: dict[str, Any]) -> str | None:
    for key in ("setting", "location", "set", "anchor_set"):
        value = shot.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _anchor_label(board: dict[str, Any], override: str | None) -> str | None:
    if isinstance(override, str) and override.strip():
        return override.strip()
    value = board.get("anchor_set")
    if isinstance(value, str) and value.strip():
        return value.strip()
    shots = [s for s in (board.get("shots") or []) if isinstance(s, dict)]
    if shots:
        first = _shot_setting(shots[0])
        if first:
            return first
    return None


def _shot_matches_anchor(shot: dict[str, Any], anchor: str) -> bool:
    setting = _shot_setting(shot)
    needle = anchor.lower()
    if setting and needle in setting.lower():
        return True
    text = _shot_text(shot, "keyframe_prompt", "motion_prompt", "setting", "location")
    return needle in text.lower()


def _mix(labels: list[str], order: tuple[str, ...]) -> dict[str, Any]:
    counts = {key: 0 for key in order}
    for label in labels:
        counts[label] = counts.get(label, 0) + 1
    total = len(labels) or 1
    share = {key: round(counts.get(key, 0) / total, 4) for key in order if counts.get(key, 0)}
    return {"counts": {k: v for k, v in counts.items() if v}, "share": share, "n": len(labels)}


def craft_stats(
    board: dict[str, Any],
    *,
    anchor_set: str | None = None,
    beat_tolerance_s: float | None = None,
) -> dict[str, Any]:
    shots = [s for s in (board.get("shots") or []) if isinstance(s, dict)]
    fps = board.get("fps", 24)
    if not isinstance(fps, (int, float)) or fps <= 0:
        fps = 24
    tolerance = float(beat_tolerance_s) if beat_tolerance_s is not None else (1.0 / float(fps))

    durations = [float(s.get("duration_s") or 0.0) for s in shots]
    framings = [classify_framing(s) for s in shots]
    motions = [classify_motion(s) for s in shots]
    hands_ids = [str(s.get("id") or "?") for s in shots if hands_are_main_subject(s)]
    lip_ids = [
        str(s.get("id") or "?")
        for s in shots
        if s.get("mode") == "s2v" or bool(s.get("lip_sync"))
    ]

    beats = beat_times(board)
    off_grid: list[dict[str, Any]] = []
    if beats:
        for shot in shots[1:]:
            t = float(shot.get("start_s") or 0.0)
            nearest = min(beats, key=lambda b: abs(b - t))
            delta = abs(nearest - t)
            if delta > tolerance + 1e-9:
                off_grid.append({
                    "id": str(shot.get("id") or "?"),
                    "start_s": t,
                    "nearest_beat_s": round(nearest, 4),
                    "delta_s": round(delta, 4),
                })

    anchor = _anchor_label(board, anchor_set)
    anchor_ids: list[str] = []
    returns: list[dict[str, Any]] = []
    if anchor:
        flags = [_shot_matches_anchor(s, anchor) for s in shots]
        seen = False
        left = False
        for shot, flag in zip(shots, flags):
            sid = str(shot.get("id") or "?")
            if flag:
                anchor_ids.append(sid)
                if seen and left:
                    returns.append({"id": sid, "start_s": shot.get("start_s")})
                    left = False
                seen = True
            elif seen:
                left = True

    close_share = 0.0
    if framings:
        close_share = sum(1 for f in framings if f in {"ecu", "cu", "mcu"}) / len(framings)

    payload = {
        "ok": True,
        "shot_count": len(shots),
        "duration_s": board.get("duration_s"),
        "median_shot_s": round(statistics.median(durations), 3) if durations else None,
        "mean_shot_s": round(statistics.mean(durations), 3) if durations else None,
        "min_shot_s": round(min(durations), 3) if durations else None,
        "max_shot_s": round(max(durations), 3) if durations else None,
        "framing_mix": _mix(framings, FRAMING_ORDER),
        "cu_mcu_share": round(close_share, 4),
        "camera_motion_mix": _mix(motions, MOTION_ORDER),
        "hands_subject_share": round(len(hands_ids) / len(shots), 4) if shots else 0.0,
        "hands_subject_shots": hands_ids,
        "lip_sync_share": round(len(lip_ids) / len(shots), 4) if shots else 0.0,
        "lip_sync_shots": lip_ids,
        "beat_grid_present": bool(beats),
        "beat_tolerance_s": round(tolerance, 4),
        "cuts_not_on_beat_grid": off_grid,
        "cuts_not_on_beat_grid_count": len(off_grid),
        "internal_cuts": max(len(shots) - 1, 0),
        "anchor_set": anchor,
        "anchor_set_shots": anchor_ids,
        "anchor_set_returns": returns,
        "anchor_set_return_count": len(returns),
        "per_shot": [
            {
                "id": str(shot.get("id") or "?"),
                "duration_s": shot.get("duration_s"),
                "framing": framing,
                "camera_motion": motion,
                "hands_subject": hands_are_main_subject(shot),
                "lip_sync": bool(shot.get("mode") == "s2v" or shot.get("lip_sync")),
            }
            for shot, framing, motion in zip(shots, framings, motions)
        ],
    }
    payload["text"] = format_craft_stats(payload)
    return payload


def format_craft_stats(payload: dict[str, Any]) -> str:
    lines = [
        f"shots: {payload['shot_count']}",
        f"median_shot_s: {payload['median_shot_s']}",
        f"mean_shot_s: {payload['mean_shot_s']}",
        f"min_shot_s: {payload['min_shot_s']}",
        f"max_shot_s: {payload['max_shot_s']}",
        f"cu_mcu_share: {payload['cu_mcu_share']}",
        "framing_mix: " + ", ".join(
            f"{k}={v}" for k, v in (payload.get("framing_mix") or {}).get("counts", {}).items()
        ),
        "camera_motion_mix: " + ", ".join(
            f"{k}={v}" for k, v in (payload.get("camera_motion_mix") or {}).get("counts", {}).items()
        ),
        f"hands_subject_share: {payload['hands_subject_share']} ({', '.join(payload['hands_subject_shots']) or 'none'})",
        f"lip_sync_share: {payload['lip_sync_share']}",
        f"cuts_not_on_beat_grid: {payload['cuts_not_on_beat_grid_count']}/{payload['internal_cuts']}",
    ]
    for item in payload.get("cuts_not_on_beat_grid") or []:
        lines.append(
            f"  {item['id']} start_s={item['start_s']} nearest={item['nearest_beat_s']} delta_s={item['delta_s']}"
        )
    if payload.get("anchor_set"):
        lines.append(
            f"anchor_set: {payload['anchor_set']} returns={payload['anchor_set_return_count']} "
            f"shots={', '.join(payload['anchor_set_shots']) or 'none'}"
        )
        for item in payload.get("anchor_set_returns") or []:
            lines.append(f"  return {item['id']} at {item['start_s']}")
    else:
        lines.append("anchor_set: undeclared")
    return "\n".join(lines)
