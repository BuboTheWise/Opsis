"""Shot QA gate based on ffprobe metadata and decoded grayscale frames."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

BLACK_FRAMES = "BLACK_FRAMES"
FROZEN_CLIP = "FROZEN_CLIP"
INVALID_VIDEO = "INVALID_VIDEO"
FLICKER_SPIKE = "FLICKER_SPIKE"
DURATION_MISMATCH = "DURATION_MISMATCH"
RESOLUTION_MISMATCH = "RESOLUTION_MISMATCH"
FPS_MISMATCH = "FPS_MISMATCH"

HINTS = {
    BLACK_FRAMES: "Most frames are black. Re-seed this shot and strengthen the keyframe prompt with visible lighting.",
    FROZEN_CLIP: "The clip barely moves. Re-seed and add clear subject or camera motion to the motion prompt.",
    INVALID_VIDEO: "The file is missing, corrupt, or has no video stream. Render this shot again.",
    FLICKER_SPIKE: "Brightness jumps sharply between frames. Re-seed and lower guidance slightly for steadier lighting.",
    DURATION_MISMATCH: "Clip duration is outside tolerance. Render again at the storyboard duration.",
    RESOLUTION_MISMATCH: "Clip resolution does not match the storyboard. Render again at the storyboard size.",
    FPS_MISMATCH: "Clip frame rate does not match the storyboard. Render again at the storyboard fps.",
}

SAMPLE_W = 64
SAMPLE_H = 36


def _run(cmd: list[str], timeout: float = 60) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(cmd, check=False, capture_output=True, timeout=timeout)


def probe_video(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.exists() or p.stat().st_size == 0:
        return {"ok": False, "error": "missing or empty file"}
    try:
        proc = _run([
            "ffprobe", "-v", "error",
            "-show_streams", "-show_format",
            "-of", "json",
            str(p),
        ])
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"ok": False, "error": str(exc)}
    if proc.returncode != 0:
        return {"ok": False, "error": proc.stderr.decode("utf-8", "ignore")[:300]}
    try:
        data = json.loads(proc.stdout.decode("utf-8"))
    except ValueError:
        return {"ok": False, "error": "ffprobe returned invalid json"}
    video = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), None)
    if video is None:
        return {"ok": False, "error": "no video stream"}
    duration = None
    for src in (video.get("duration"), (data.get("format") or {}).get("duration")):
        try:
            if src is not None:
                duration = float(src)
                break
        except ValueError:
            continue
    fps = None
    rate = video.get("avg_frame_rate") or video.get("r_frame_rate") or "0/0"
    if isinstance(rate, str) and "/" in rate:
        num, den = rate.split("/", 1)
        try:
            if float(den) != 0:
                fps = float(num) / float(den)
        except ValueError:
            fps = None
    return {
        "ok": True,
        "width": int(video.get("width") or 0),
        "height": int(video.get("height") or 0),
        "duration_s": duration,
        "fps": fps,
        "codec": video.get("codec_name"),
    }


def decode_gray_frames(path: str | Path) -> list[bytes]:
    frame_size = SAMPLE_W * SAMPLE_H
    try:
        proc = _run([
            "ffmpeg", "-v", "error", "-i", str(path),
            "-vf", f"scale={SAMPLE_W}:{SAMPLE_H},format=gray",
            "-f", "rawvideo", "-",
        ], timeout=120)
    except (OSError, subprocess.TimeoutExpired):
        return []
    if proc.returncode != 0 or not proc.stdout:
        return []
    raw = proc.stdout
    frames = []
    for i in range(0, len(raw) - frame_size + 1, frame_size):
        frames.append(raw[i:i + frame_size])
    return frames


def _mean(frame: bytes) -> float:
    return sum(frame) / len(frame) if frame else 0.0


def _mad(a: bytes, b: bytes) -> float:
    if not a or len(a) != len(b):
        return 0.0
    return sum(abs(x - y) for x, y in zip(a, b)) / len(a)


# A frame is black only when it is dark AND has no visible highlight.
# Mean luma alone rejects dark cyber-noir shots (a small glowing LED or rain
# on dark glass) whose average is low but whose peak is clearly lit.
BLACK_MEAN_LUMA = 16.0
BLACK_PEAK_LUMA = 32


def _frame_is_black(frame: bytes) -> bool:
    if not frame:
        return True
    mean = _mean(frame)
    peak = max(frame)
    return mean < BLACK_MEAN_LUMA and peak < BLACK_PEAK_LUMA


def analyze_frames(frames: list[bytes]) -> dict[str, Any]:
    if not frames:
        return {"frame_count": 0, "black_ratio": 1.0, "motion": 0.0, "max_luma_jump": 0.0}
    means = [_mean(f) for f in frames]
    black = sum(1 for f in frames if _frame_is_black(f))
    diffs = [_mad(frames[i], frames[i - 1]) for i in range(1, len(frames))]
    jumps = [abs(means[i] - means[i - 1]) for i in range(1, len(means))]
    motion = sum(diffs) / len(diffs) if diffs else 0.0
    return {
        "frame_count": len(frames),
        "black_ratio": round(black / len(frames), 4),
        "motion": round(motion, 4),
        "max_luma_jump": round(max(jumps) if jumps else 0.0, 4),
        "mean_luma": round(sum(means) / len(means), 3),
    }


# Full-frame mean abs diff. Normal dynamic shots use 0.8.
# Lip-sync close-ups mostly move the mouth, eyes, and a slight head tilt,
# and intentionally slow or still shots move even less, so those use a
# lower bar. A truly frozen still (near 0.0) still fails both.
FROZEN_MOTION_DEFAULT = 0.8
FROZEN_MOTION_LIPSYNC = 0.15
FROZEN_MOTION_SLOW = 0.20

SLOW_MOTION_PHRASES = (
    "almost static",
    "very slow",
    "still, quiet",
    "still quiet",
    "minimal movement",
)

# InfiniteTalk / S2V buckets output to the reference portrait aspect ratio
# around 480p. Assembly scales and pads to the storyboard size afterwards.
BUCKET_MIN_SIDE = 360
BUCKET_MAX_SIDE = 1920


def shot_is_lipsync(shot: dict[str, Any] | None) -> bool:
    if not shot:
        return False
    mode = str(shot.get("mode") or "").lower()
    model = str(shot.get("model") or "").lower()
    return mode == "s2v" or bool(shot.get("lip_sync")) or "s2v" in model or "infinitetalk" in model


def shot_asks_for_slow_motion(shot: dict[str, Any] | None) -> bool:
    if not shot:
        return False
    text = " ".join(
        str(shot.get(key) or "")
        for key in ("motion_prompt", "composed_prompt")
    ).lower()
    return any(phrase in text for phrase in SLOW_MOTION_PHRASES)


def frozen_threshold_for_shot(shot: dict[str, Any] | None) -> float:
    if shot_is_lipsync(shot):
        return FROZEN_MOTION_LIPSYNC
    if shot_asks_for_slow_motion(shot):
        return FROZEN_MOTION_SLOW
    return FROZEN_MOTION_DEFAULT


def resolution_is_480p_bucket(width: int, height: int) -> bool:
    """True when both sides sit inside a reasonable 480p aspect-bucket range."""
    if width <= 0 or height <= 0:
        return False
    shorter = min(width, height)
    longer = max(width, height)
    return shorter >= BUCKET_MIN_SIDE and longer <= BUCKET_MAX_SIDE


def evaluate_shot(
    path: str | Path,
    *,
    expected_duration_s: float | None = None,
    expected_width: int | None = None,
    expected_height: int | None = None,
    expected_fps: float | None = None,
    duration_tolerance_s: float = 0.45,
    fps_tolerance: float = 1.5,
    black_ratio_fail: float = 0.85,
    frozen_motion_max: float | None = None,
    flicker_jump_min: float = 70.0,
    allow_aspect_bucket: bool = False,
    shot: dict[str, Any] | None = None,
) -> dict[str, Any]:
    probe = probe_video(path)
    codes: list[str] = []
    if not probe.get("ok"):
        codes.append(INVALID_VIDEO)
        return {
            "ok": False,
            "path": Path(path).name,
            "failure_codes": codes,
            "hints": [HINTS[c] for c in codes],
            "probe": probe,
            "frames": {},
        }

    frames = decode_gray_frames(path)
    stats = analyze_frames(frames)
    if stats["frame_count"] == 0:
        codes.append(INVALID_VIDEO)

    if expected_duration_s is not None and probe.get("duration_s") is not None:
        if abs(float(probe["duration_s"]) - float(expected_duration_s)) > duration_tolerance_s:
            codes.append(DURATION_MISMATCH)
    if frozen_motion_max is None:
        frozen_motion_max = frozen_threshold_for_shot(shot)
    if shot_is_lipsync(shot):
        allow_aspect_bucket = True

    if expected_width and expected_height:
        width = int(probe.get("width") or 0)
        height = int(probe.get("height") or 0)
        exact = width == int(expected_width) and height == int(expected_height)
        if not exact and not (allow_aspect_bucket and resolution_is_480p_bucket(width, height)):
            codes.append(RESOLUTION_MISMATCH)
    if expected_fps and probe.get("fps"):
        if abs(float(probe["fps"]) - float(expected_fps)) > fps_tolerance:
            codes.append(FPS_MISMATCH)

    if stats["frame_count"] and stats["black_ratio"] >= black_ratio_fail:
        codes.append(BLACK_FRAMES)
    elif stats["frame_count"] > 1 and stats["motion"] <= frozen_motion_max:
        codes.append(FROZEN_CLIP)

    if stats["frame_count"] > 1 and stats["max_luma_jump"] >= flicker_jump_min and BLACK_FRAMES not in codes:
        codes.append(FLICKER_SPIKE)

    # Stable order, unique.
    ordered = []
    for code in (
        INVALID_VIDEO, BLACK_FRAMES, FROZEN_CLIP, FLICKER_SPIKE,
        DURATION_MISMATCH, RESOLUTION_MISMATCH, FPS_MISMATCH,
    ):
        if code in codes and code not in ordered:
            ordered.append(code)

    return {
        "ok": not ordered,
        "path": Path(path).name,
        "failure_codes": ordered,
        "hints": [HINTS[c] for c in ordered],
        "probe": {
            "width": probe.get("width"),
            "height": probe.get("height"),
            "duration_s": probe.get("duration_s"),
            "fps": probe.get("fps"),
        },
        "frames": stats,
    }
