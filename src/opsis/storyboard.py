"""Deterministic beat-locked storyboard builder.

Reads a Melos manifest, an audio file, or both, and writes an
opsis-storyboard/1 shot list of 5-8 second clips.
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any

from opsis.provenance import safe_relpath
from opsis.schema import STORYBOARD_SCHEMA, validate_storyboard

MIN_SHOT_S = 5.0
MAX_SHOT_S = 8.0
TARGET_SHOT_S = 6.5

PROFILE_SIZE = {
    "24gb-3090": (832, 480),
    "16gb": (832, 480),
    "plan-only": (832, 480),
    "nvidia-24g": (832, 480),
    "nvidia-16g": (832, 480),
    "nvidia-12g": (832, 480),
    "amd-rocm-24g": (832, 480),
    "amd-rocm-16g": (832, 480),
    "bc250-16g": (832, 480),
    "cpu-orchestrator": (832, 480),
}

SMALL_PROFILES = {
    "16gb",
    "nvidia-16g",
    "nvidia-12g",
    "amd-rocm-16g",
    "bc250-16g",
    "cpu-orchestrator",
}

_TIME_RE = re.compile(r"^\[(\d{1,2}):(\d{2})(?:\.(\d+))?\]\s*(.*)$")
_CLOSEUP_RE = re.compile(r"\[(?:close-up|closeup|vocal close-up)\]", re.IGNORECASE)


def probe_duration(path: str | Path) -> float | None:
    try:
        proc = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1",
                str(path),
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0:
        return None
    try:
        return float(proc.stdout.strip())
    except ValueError:
        return None


def _dig_duration(doc: Any) -> float | None:
    if not isinstance(doc, dict):
        return None
    for key in ("duration_s", "duration", "audio_duration_s"):
        value = doc.get(key)
        if isinstance(value, (int, float)) and value > 0:
            return float(value)
    for key in ("audio", "track", "analysis", "render", "output"):
        nested = doc.get(key)
        found = _dig_duration(nested)
        if found:
            return found
    return None


def _dig_bpm(doc: Any) -> float | None:
    if not isinstance(doc, dict):
        return None
    value = doc.get("bpm")
    if isinstance(value, (int, float)) and value > 0:
        return float(value)
    for key in ("audio", "track", "analysis", "job", "profile"):
        found = _dig_bpm(doc.get(key))
        if found:
            return found
    return None


def _dig_beats(doc: Any) -> list[float]:
    if not isinstance(doc, dict):
        return []
    grid = doc.get("beat_grid")
    if isinstance(grid, dict) and isinstance(grid.get("beats_s"), list):
        return [float(x) for x in grid["beats_s"] if isinstance(x, (int, float))]
    if isinstance(doc.get("beats_s"), list):
        return [float(x) for x in doc["beats_s"] if isinstance(x, (int, float))]
    if isinstance(doc.get("beats"), list) and doc["beats"] and isinstance(doc["beats"][0], (int, float)):
        return [float(x) for x in doc["beats"]]
    for key in ("audio", "analysis", "track"):
        found = _dig_beats(doc.get(key))
        if found:
            return found
    return []


def _manifest_audio_candidates(manifest_path: Path, doc: dict[str, Any]) -> list[Path]:
    names: list[str] = []
    outputs = doc.get("outputs")
    if isinstance(outputs, dict):
        names.extend(str(k) for k in outputs)
    for key in ("audio", "output", "mix"):
        value = doc.get(key)
        if isinstance(value, str):
            names.append(value)
        elif isinstance(value, dict):
            for sub in ("path", "file", "mix"):
                if isinstance(value.get(sub), str):
                    names.append(value[sub])
    found: list[Path] = []
    for name in names:
        p = Path(name)
        if not p.is_absolute():
            p = manifest_path.parent / p
        if p.suffix.lower() in {".wav", ".mp3", ".flac", ".ogg", ".m4a"} and p.exists():
            found.append(p)
    return found


def parse_lyrics(text: str) -> list[dict[str, Any]]:
    lines: list[dict[str, Any]] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = _TIME_RE.match(line)
        if match:
            minutes = int(match.group(1))
            seconds = int(match.group(2))
            frac = match.group(3) or "0"
            t = minutes * 60 + seconds + float(f"0.{frac}")
            body = match.group(4).strip()
        else:
            t = None
            body = line
        lines.append({
            "time_s": t,
            "text": body,
            "close_up": bool(_CLOSEUP_RE.search(line)),
        })
    return lines


def _snap(t: float, beats: list[float], lo: float, hi: float) -> float:
    if not beats:
        return t
    candidates = [b for b in beats if lo <= b <= hi]
    if not candidates:
        return t
    return min(candidates, key=lambda b: (abs(b - t), b))


def split_shots(duration_s: float, beats: list[float] | None = None) -> list[tuple[float, float]]:
    """Split a timeline into contiguous shots, each ideally 5-8 seconds."""
    beats = beats or []
    if duration_s <= 0:
        raise ValueError("duration must be positive")
    if duration_s <= MAX_SHOT_S:
        return [(0.0, round(duration_s, 3))]

    bounds = [0.0]
    t = 0.0
    guard = 0
    while duration_s - t > MAX_SHOT_S + 1e-6:
        guard += 1
        if guard > 10000:
            raise RuntimeError("shot split did not converge")
        end = t + TARGET_SHOT_S
        remaining = duration_s - end
        if remaining < MIN_SHOT_S:
            end = duration_s - MIN_SHOT_S
        lo = t + MIN_SHOT_S
        hi = min(t + MAX_SHOT_S, duration_s - MIN_SHOT_S if duration_s - t > MAX_SHOT_S else duration_s)
        if hi < lo:
            hi = lo
        end = _snap(end, beats, lo, hi)
        end = min(max(end, lo), hi)
        if end <= t + 0.05:
            end = min(t + TARGET_SHOT_S, duration_s)
        bounds.append(round(end, 3))
        t = end

    bounds.append(round(duration_s, 3))
    shots = [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]

    # Merge a short tail into the previous shot when the union still fits.
    if len(shots) >= 2:
        last_start, last_end = shots[-1]
        prev_start, prev_end = shots[-2]
        if (last_end - last_start) < MIN_SHOT_S and (last_end - prev_start) <= MAX_SHOT_S + 1e-6:
            shots[-2] = (prev_start, last_end)
            shots.pop()
    return shots


def _lyric_for_window(lines: list[dict[str, Any]], start: float, end: float, duration: float) -> tuple[str | None, bool]:
    if not lines:
        return None, False
    timed = [ln for ln in lines if ln["time_s"] is not None]
    if timed:
        chosen = [ln for ln in timed if start - 1e-6 <= float(ln["time_s"]) < end - 1e-9]
        if not chosen:
            # nearest preceding line
            prev = [ln for ln in timed if float(ln["time_s"]) <= start]
            chosen = prev[-1:] if prev else []
    else:
        # Spread untimed lines evenly across the song.
        n = len(lines)
        chosen = []
        for i, ln in enumerate(lines):
            a = duration * i / n
            b = duration * (i + 1) / n
            if a < end and b > start:
                chosen.append(ln)
    if not chosen:
        return None, False
    text = " / ".join(ln["text"] for ln in chosen if ln["text"])
    close = any(ln["close_up"] for ln in chosen)
    return (text or None), close


def build_storyboard(
    *,
    melos_manifest: str | Path | None = None,
    audio: str | Path | None = None,
    lyrics: str | Path | None = None,
    beats_path: str | Path | None = None,
    profile: str = "24gb-3090",
    fps: int = 24,
    seed: int = 1000,
    style_prompt: str = "original cinematic scene, coherent lighting, natural motion",
    lip_sync_vocals: bool = False,
    base_dir: str | Path | None = None,
) -> dict[str, Any]:
    doc: dict[str, Any] = {}
    source_kind = "manual"
    source_path: str | None = None
    duration: float | None = None
    bpm: float | None = None
    beats: list[float] = []

    if melos_manifest is not None:
        mp = Path(melos_manifest)
        doc = json.loads(mp.read_text(encoding="utf-8"))
        if not isinstance(doc, dict):
            raise ValueError("Melos manifest must be a JSON object")
        source_kind = "melos-manifest"
        source_path = safe_relpath(mp, base_dir or mp.parent)
        duration = _dig_duration(doc)
        bpm = _dig_bpm(doc)
        beats = _dig_beats(doc)
        if duration is None:
            for cand in _manifest_audio_candidates(mp, doc):
                duration = probe_duration(cand)
                if duration:
                    break

    if audio is not None:
        ap = Path(audio)
        probed = probe_duration(ap)
        if probed:
            duration = probed
        if source_kind == "manual":
            source_kind = "audio"
            source_path = safe_relpath(ap, base_dir or ap.parent)

    if beats_path is not None:
        beat_doc = json.loads(Path(beats_path).read_text(encoding="utf-8"))
        if isinstance(beat_doc, list):
            beats = [float(x) for x in beat_doc]
        else:
            beats = _dig_beats(beat_doc) or beats

    if duration is None:
        raise ValueError("could not determine duration; pass --audio or a Melos manifest with duration_s")

    lyric_lines: list[dict[str, Any]] = []
    if lyrics is not None:
        lyric_lines = parse_lyrics(Path(lyrics).read_text(encoding="utf-8"))

    width, height = PROFILE_SIZE.get(profile, (832, 480))
    windows = split_shots(float(duration), beats)
    shots: list[dict[str, Any]] = []
    for i, (start, end) in enumerate(windows):
        lyric, close = _lyric_for_window(lyric_lines, start, end, float(duration))
        lip = bool(close or (lip_sync_vocals and lyric))
        snippet = f" Scene cue: {lyric}." if lyric else ""
        shots.append({
            "id": f"shot-{i + 1:03d}",
            "index": i,
            "start_s": round(start, 3),
            "end_s": round(end, 3),
            "duration_s": round(end - start, 3),
            "seed": int(seed) + i * 17,
            "keyframe_prompt": f"{style_prompt}. Still keyframe for seconds {start:.2f}-{end:.2f}.{snippet}",
            "motion_prompt": f"{style_prompt}. Gentle continuous camera motion, stable subject.{snippet}",
            "mode": "s2v" if lip else "i2v",
            "lip_sync": lip,
            "model": "wan2.2-s2v-14b" if lip and profile not in SMALL_PROFILES else ("wan2.2-ti2v-5b" if profile in SMALL_PROFILES or lip else "wan2.2-i2v-a14b"),
            "lyric": lyric,
            "guidance_scale": 5.0,
        })

    board = {
        "schema": STORYBOARD_SCHEMA,
        "source": {"kind": source_kind, "path": source_path},
        "duration_s": round(float(duration), 3),
        "bpm": bpm,
        "fps": int(fps),
        "width": width,
        "height": height,
        "aspect": "16:9",
        "profile": profile,
        "shots": shots,
    }
    return validate_storyboard(board)
