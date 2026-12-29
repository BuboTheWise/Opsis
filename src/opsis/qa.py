"""Shot QA gate based on ffprobe metadata and decoded grayscale frames."""

from __future__ import annotations

import json
import math
import struct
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


# WanGP aligns every requested canvas down to the model VAE block (usually 16)
# and, for I2V, reallocates that pixel budget to the start-image aspect ratio.
WAN_BLOCK = 16
# When the start image is missing, still accept the common WanGP 16:9 / 9:16
# snaps of a draft 832x480 request (848x480, 832x464, 480x848, 464x832).
I2V_HINT_ASPECTS = ((16, 9), (9, 16))


def wangp_align_down(value: int, block: int = WAN_BLOCK) -> int:
    value = int(value)
    block = max(1, int(block))
    return max(block, (value // block) * block)


def wangp_i2v_dimensions(
    canvas_width: int,
    canvas_height: int,
    image_width: int,
    image_height: int,
    fit_canvas: int | None = 0,
    block: int = WAN_BLOCK,
) -> tuple[int, int]:
    """Return (width, height) WanGP emits for an I2V start image.

    Matches Wan2GP ``calculate_new_dimensions``: fit 0 keeps the pixel budget
    and the image aspect, fit 1 fits inside the canvas, fit 2 crops to the
    requested canvas. Requested canvas sides are first aligned down to ``block``.
    """
    canvas_width = wangp_align_down(canvas_width, block)
    canvas_height = wangp_align_down(canvas_height, block)
    image_width = max(1, int(image_width))
    image_height = max(1, int(image_height))
    if fit_canvas is None or int(fit_canvas) == 2:
        return canvas_width, canvas_height
    if int(fit_canvas) == 1:
        scale1 = min(canvas_height / image_height, canvas_width / image_width)
        scale2 = min(canvas_width / image_height, canvas_height / image_width)
        scale = max(scale1, scale2)
    else:
        scale = math.sqrt((canvas_height * canvas_width) / (image_height * image_width))
    new_height = int(round(image_height * scale / block) * block)
    new_width = int(round(image_width * scale / block) * block)
    return max(block, new_width), max(block, new_height)


def probe_image_size(path: str | Path) -> tuple[int, int] | None:
    """Read width and height from a PNG header, otherwise ffprobe."""
    p = Path(path)
    if not p.is_file():
        return None
    try:
        header = p.read_bytes()[:24]
    except OSError:
        header = b""
    if len(header) >= 24 and header[:8] == b"\x89PNG\r\n\x1a\n":
        width, height = struct.unpack(">II", header[16:24])
        if width > 0 and height > 0:
            return int(width), int(height)
    try:
        proc = _run([
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height", "-of", "json", str(p),
        ])
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0:
        return None
    try:
        data = json.loads(proc.stdout.decode("utf-8"))
        stream = (data.get("streams") or [None])[0] or {}
        width = int(stream.get("width") or 0)
        height = int(stream.get("height") or 0)
    except (ValueError, TypeError, IndexError):
        return None
    if width > 0 and height > 0:
        return width, height
    return None


def shot_is_i2v(shot: dict[str, Any] | None) -> bool:
    if not shot or shot_is_lipsync(shot):
        return False
    fallback = (shot.get("_attachment_notes") or {}).get("model_fallback") or {}
    if fallback.get("to"):
        return False
    attachments = shot.get("_attachments") or {}
    if attachments.get("image_start"):
        return True
    mode = str(shot.get("mode") or "").lower()
    model = str(shot.get("model") or "").lower()
    return mode == "i2v" or "i2v" in model


def _keyframe_size_for_shot(shot: dict[str, Any] | None) -> tuple[int, int] | None:
    if not shot:
        return None
    attachments = shot.get("_attachments") or {}
    candidates = [
        attachments.get("image_start"),
        shot.get("keyframe"),
        shot.get("keyframe_image"),
    ]
    for value in candidates:
        if not value:
            continue
        size = probe_image_size(value)
        if size:
            return size
    return None


def accepted_i2v_resolutions(
    expected_width: int,
    expected_height: int,
    shot: dict[str, Any] | None = None,
) -> set[tuple[int, int]]:
    """Sizes a WanGP I2V clip may legally have for this request."""
    expected_width = int(expected_width)
    expected_height = int(expected_height)
    accepted = {
        (expected_width, expected_height),
        (wangp_align_down(expected_width), wangp_align_down(expected_height)),
    }
    images: list[tuple[int, int]] = []
    probed = _keyframe_size_for_shot(shot)
    if probed:
        images.append(probed)
    else:
        images.append((expected_width, expected_height))
        for aspect_w, aspect_h in I2V_HINT_ASPECTS:
            images.append((aspect_w * 64, aspect_h * 64))
    for image_w, image_h in images:
        for fit in (0, 1, 2):
            accepted.add(wangp_i2v_dimensions(expected_width, expected_height, image_w, image_h, fit))
    return accepted


def resolution_matches_request(
    width: int,
    height: int,
    expected_width: int,
    expected_height: int,
    *,
    allow_aspect_bucket: bool = False,
    shot: dict[str, Any] | None = None,
) -> bool:
    width = int(width)
    height = int(height)
    expected_width = int(expected_width)
    expected_height = int(expected_height)
    if width == expected_width and height == expected_height:
        return True
    if allow_aspect_bucket and resolution_is_480p_bucket(width, height):
        return True
    aligned = (wangp_align_down(expected_width), wangp_align_down(expected_height))
    if (width, height) == aligned:
        return True
    if shot_is_i2v(shot) and min(expected_width, expected_height) >= BUCKET_MIN_SIDE:
        return (width, height) in accepted_i2v_resolutions(expected_width, expected_height, shot)
    return False


def format_qa_failure(
    code: str,
    *,
    probe: dict[str, Any] | None = None,
    expected_width: int | None = None,
    expected_height: int | None = None,
    expected_duration_s: float | None = None,
    expected_fps: float | None = None,
) -> str:
    probe = probe or {}
    if code == RESOLUTION_MISMATCH:
        got_w = probe.get("width")
        got_h = probe.get("height")
        if got_w and got_h and expected_width and expected_height:
            return f"{code} (got {int(got_w)}x{int(got_h)}, expected {int(expected_width)}x{int(expected_height)})"
    if code == DURATION_MISMATCH and probe.get("duration_s") is not None and expected_duration_s is not None:
        return f"{code} (got {float(probe['duration_s']):.2f}s, expected {float(expected_duration_s):.2f}s)"
    if code == FPS_MISMATCH and probe.get("fps") is not None and expected_fps is not None:
        return f"{code} (got {float(probe['fps']):.2f}, expected {float(expected_fps):.2f})"
    return str(code)


def format_qa_failures(
    codes: list[str],
    *,
    probe: dict[str, Any] | None = None,
    expected_width: int | None = None,
    expected_height: int | None = None,
    expected_duration_s: float | None = None,
    expected_fps: float | None = None,
) -> list[str]:
    return [
        format_qa_failure(
            code,
            probe=probe,
            expected_width=expected_width,
            expected_height=expected_height,
            expected_duration_s=expected_duration_s,
            expected_fps=expected_fps,
        )
        for code in codes
    ]


def collect_qa_stats(
    report: dict[str, Any] | None,
    shot: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Flatten analyze_frames output, the applied frozen threshold, and probe measurements."""
    report = report or {}
    frames = report.get("frames") if isinstance(report.get("frames"), dict) else {}
    probe = report.get("probe") if isinstance(report.get("probe"), dict) else {}
    threshold = report.get("frozen_threshold")
    if threshold is None:
        threshold = frozen_threshold_for_shot(shot)
    stats: dict[str, Any] = {
        "motion": frames.get("motion"),
        "black_ratio": frames.get("black_ratio"),
        "max_luma_jump": frames.get("max_luma_jump"),
        "mean_luma": frames.get("mean_luma"),
        "frame_count": frames.get("frame_count"),
        "frozen_threshold": threshold,
        "duration_s": probe.get("duration_s"),
        "fps": probe.get("fps"),
        "width": probe.get("width"),
        "height": probe.get("height"),
    }
    return stats


def format_qa_stats(stats: dict[str, Any] | None) -> str:
    """Plain-language QA measurements for inspect views and the CLI."""
    if not isinstance(stats, dict) or not stats:
        return ""
    lines: list[str] = []
    motion = stats.get("motion")
    threshold = stats.get("frozen_threshold")
    if motion is not None and threshold is not None:
        lines.append(f"motion {float(motion):.2f} (frozen below {float(threshold):.2f})")
    elif motion is not None:
        lines.append(f"motion {float(motion):.2f}")
    if stats.get("black_ratio") is not None:
        lines.append(f"black ratio {float(stats['black_ratio']):.2f}")
    if stats.get("max_luma_jump") is not None:
        lines.append(f"luma jump {float(stats['max_luma_jump']):.2f}")
    if stats.get("mean_luma") is not None:
        lines.append(f"mean luma {float(stats['mean_luma']):.1f}")
    if stats.get("frame_count") is not None:
        lines.append(f"frames {int(stats['frame_count'])}")
    measured: list[str] = []
    if stats.get("duration_s") is not None:
        measured.append(f"{float(stats['duration_s']):.2f}s")
    if stats.get("fps") is not None:
        measured.append(f"{float(stats['fps']):.2f} fps")
    if stats.get("width") and stats.get("height"):
        measured.append(f"{int(stats['width'])}x{int(stats['height'])}")
    if measured:
        lines.append("measured " + ", ".join(measured))
    return "\n".join(lines)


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
    if frozen_motion_max is None:
        frozen_motion_max = frozen_threshold_for_shot(shot)
    if not probe.get("ok"):
        codes.append(INVALID_VIDEO)
        return {
            "ok": False,
            "path": Path(path).name,
            "failure_codes": codes,
            "failure_details": list(codes),
            "hints": [HINTS[c] for c in codes],
            "probe": probe,
            "expected": {
                "width": expected_width,
                "height": expected_height,
                "duration_s": expected_duration_s,
                "fps": expected_fps,
            },
            "frames": {},
            "frozen_threshold": frozen_motion_max,
        }

    frames = decode_gray_frames(path)
    stats = analyze_frames(frames)
    if stats["frame_count"] == 0:
        codes.append(INVALID_VIDEO)

    if expected_duration_s is not None and probe.get("duration_s") is not None:
        if abs(float(probe["duration_s"]) - float(expected_duration_s)) > duration_tolerance_s:
            codes.append(DURATION_MISMATCH)
    if shot_is_lipsync(shot):
        allow_aspect_bucket = True

    if expected_width and expected_height:
        width = int(probe.get("width") or 0)
        height = int(probe.get("height") or 0)
        if not resolution_matches_request(
            width,
            height,
            int(expected_width),
            int(expected_height),
            allow_aspect_bucket=allow_aspect_bucket,
            shot=shot,
        ):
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

    probe_out = {
        "width": probe.get("width"),
        "height": probe.get("height"),
        "duration_s": probe.get("duration_s"),
        "fps": probe.get("fps"),
    }
    details = format_qa_failures(
        ordered,
        probe=probe_out,
        expected_width=expected_width,
        expected_height=expected_height,
        expected_duration_s=expected_duration_s,
        expected_fps=expected_fps,
    )
    return {
        "ok": not ordered,
        "path": Path(path).name,
        "failure_codes": ordered,
        "failure_details": details,
        "hints": [HINTS[c] for c in ordered],
        "probe": probe_out,
        "expected": {
            "width": expected_width,
            "height": expected_height,
            "duration_s": expected_duration_s,
            "fps": expected_fps,
        },
        "frames": stats,
        "frozen_threshold": frozen_motion_max,
    }
