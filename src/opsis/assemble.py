"""Beat-locked ffmpeg assembly with metadata stripped from the export."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

from opsis.provenance import build_manifest, safe_relpath, sha256_file, write_manifest
from opsis.schema import validate_storyboard


def _run(cmd: list[str]) -> None:
    proc = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=600)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or "ffmpeg failed")


def _shots_are_contiguous(shots: list[dict[str, Any]], order: list[str]) -> bool:
    positions = [order.index(shot["id"]) for shot in shots]
    if positions != list(range(positions[0], positions[0] + len(positions))):
        return False
    for prev, nxt in zip(shots, shots[1:]):
        if abs(float(nxt["start_s"]) - float(prev["end_s"])) > 0.05:
            return False
    return True


def slice_preview_audio(
    audio: str | Path,
    shots: list[dict[str, Any]],
    dest: str | Path,
    *,
    storyboard_ids: list[str] | None = None,
) -> Path:
    """Cut the soundtrack to the selected shots.

    Contiguous shots use one span from the first start to the last end.
    Non-contiguous shots are sliced per shot and concatenated in storyboard order.
    """
    src = Path(audio)
    out = Path(dest)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not shots:
        raise ValueError("no shots selected for preview audio")
    order = storyboard_ids or [shot["id"] for shot in shots]
    if _shots_are_contiguous(shots, order):
        start = float(shots[0]["start_s"])
        end = float(shots[-1]["end_s"])
        duration = max(0.05, end - start)
        _run([
            "ffmpeg", "-y", "-v", "error",
            "-ss", f"{start:.3f}",
            "-t", f"{duration:.3f}",
            "-i", str(src),
            "-vn",
            "-c:a", "pcm_s16le",
            str(out),
        ])
        return out

    parts: list[Path] = []
    for i, shot in enumerate(shots):
        part = out.parent / f"preview-a{i:03d}.wav"
        start = float(shot["start_s"])
        duration = max(0.05, float(shot["duration_s"]))
        _run([
            "ffmpeg", "-y", "-v", "error",
            "-ss", f"{start:.3f}",
            "-t", f"{duration:.3f}",
            "-i", str(src),
            "-vn",
            "-c:a", "pcm_s16le",
            str(part),
        ])
        parts.append(part)
    concat_list = out.parent / "preview-audio.txt"
    concat_list.write_text("".join(f"file '{p.resolve().as_posix()}'\n" for p in parts), encoding="utf-8")
    _run([
        "ffmpeg", "-y", "-v", "error",
        "-f", "concat", "-safe", "0", "-i", str(concat_list),
        "-c", "copy",
        str(out),
    ])
    return out


def _srt_time(seconds: float) -> str:
    ms = max(0, int(round(float(seconds) * 1000)))
    hours, rem = divmod(ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def shot_lyric(shot: dict[str, Any]) -> str:
    """Lyric text for subtitles: lyric, else lyric_cue. Parenthetical stage notes are skipped."""
    for key in ("lyric", "lyric_cue"):
        value = shot.get(key)
        if isinstance(value, str) and value.strip():
            text = value.strip()
            if text.startswith("(") and text.endswith(")"):
                return ""
            return text
    return ""


def build_srt(shots: list[dict[str, Any]]) -> str:
    """Build SRT subtitles on the assembled timeline (shots play back to back)."""
    lines: list[str] = []
    cursor = 0.0
    index = 1
    for shot in shots:
        duration = float(shot.get("duration_s") or 0.0)
        text = shot_lyric(shot)
        if text:
            lines.append(str(index))
            lines.append(f"{_srt_time(cursor)} --> {_srt_time(cursor + duration)}")
            lines.append(text)
            lines.append("")
            index += 1
        cursor += duration
    return "\n".join(lines)


def subtitles_filter_available() -> bool:
    try:
        proc = subprocess.run(["ffmpeg", "-hide_banner", "-filters"], check=False, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return any(line.split()[1:2] == ["subtitles"] for line in proc.stdout.splitlines() if line.strip())


def _escape_filter_path(path: Path) -> str:
    text = path.resolve().as_posix()
    return text.replace("\\", "/").replace(":", "\\:").replace("'", "\\'")


def assemble_video(
    storyboard: dict[str, Any],
    clips: dict[str, Path],
    out_path: str | Path,
    *,
    audio: str | Path | None = None,
    work_dir: str | Path | None = None,
    attempts: list[dict[str, Any]] | None = None,
    manifest_path: str | Path | None = None,
    backend: str = "mock",
    status: str = "passed",
    burn_lyrics: bool = False,
) -> dict[str, Any]:
    board = validate_storyboard(storyboard)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    work = Path(work_dir) if work_dir else out.parent / ".opsis-assemble"
    work.mkdir(parents=True, exist_ok=True)

    fps = int(board.get("fps") or 24)
    width = int(board["width"])
    height = int(board["height"])
    trimmed: list[Path] = []
    for shot in board["shots"]:
        sid = shot["id"]
        src = clips.get(sid)
        if src is None or not Path(src).exists():
            raise FileNotFoundError(f"missing clip for {sid}")
        dest = work / f"{sid}.trim.mp4"
        dur = float(shot["duration_s"])
        _run([
            "ffmpeg", "-y", "-v", "error",
            "-i", str(src),
            "-t", f"{dur:.3f}",
            # Fit mixed aspect ratios (InfiniteTalk buckets to the portrait)
            # inside the storyboard frame and pad the rest, instead of stretching.
            "-vf", (
                f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
                f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:black,"
                f"fps={fps},format=yuv420p"
            ),
            "-an",
            "-c:v", "libx264", "-preset", "ultrafast",
            "-map_metadata", "-1",
            str(dest),
        ])
        trimmed.append(dest)

    concat_list = work / "concat.txt"
    concat_list.write_text("".join(f"file '{p.resolve().as_posix()}'\n" for p in trimmed), encoding="utf-8")
    silent = work / "silent.mp4"
    _run([
        "ffmpeg", "-y", "-v", "error",
        "-f", "concat", "-safe", "0", "-i", str(concat_list),
        "-c", "copy",
        str(silent),
    ])

    lyrics_report: dict[str, Any] = {"requested": bool(burn_lyrics), "burned": False}
    video_input = silent
    if burn_lyrics:
        srt_text = build_srt(board["shots"])
        srt_path = work / "lyrics.srt"
        srt_path.write_text(srt_text, encoding="utf-8")
        lyrics_report["srt"] = srt_path.name
        lyrics_report["cue_count"] = srt_text.count(" --> ")
        if not srt_text.strip():
            lyrics_report["reason"] = "no shot has lyric or lyric_cue text"
        elif not subtitles_filter_available():
            lyrics_report["reason"] = "ffmpeg has no subtitles filter (libass); exported without burned lyrics"
        else:
            burned = work / "burned.mp4"
            style = "FontName=Sans,FontSize=22,PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,BorderStyle=1,Outline=1.4,Shadow=0,MarginV=36"
            try:
                _run([
                    "ffmpeg", "-y", "-v", "error",
                    "-i", str(silent),
                    "-vf", f"subtitles=filename='{_escape_filter_path(srt_path)}':force_style='{style}',format=yuv420p",
                    "-an",
                    "-c:v", "libx264", "-preset", "medium", "-crf", "18",
                    "-map_metadata", "-1",
                    str(burned),
                ])
                video_input = burned
                lyrics_report["burned"] = True
            except RuntimeError as exc:
                lyrics_report["reason"] = f"subtitle burn-in failed, exported without burned lyrics: {exc[:200]}"

    cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(video_input)]
    if audio is not None:
        cmd.extend(["-i", str(audio), "-map", "0:v:0", "-map", "1:a:0"])
        cmd.extend(["-c:v", "copy"] if video_input == silent else ["-c:v", "libx264", "-preset", "medium", "-crf", "18"])
        cmd.extend(["-c:a", "aac", "-shortest"])
    else:
        cmd.extend(["-map", "0:v:0", "-c:v", "copy"])
    cmd.extend([
        "-map_metadata", "-1",
        "-map_chapters", "-1",
        "-fflags", "+bitexact",
        "-flags:v", "+bitexact",
        "-flags:a", "+bitexact",
        "-movflags", "+faststart",
        str(out),
    ])
    _run(cmd)

    base = out.parent
    outputs = {
        safe_relpath(out, base): {"sha256": sha256_file(out), "bytes": out.stat().st_size}
    }
    manifest = build_manifest(
        status=status,
        shipped=True,
        attempts=attempts or [],
        outputs=outputs,
        backend=backend,
        profile=board.get("profile"),
        extra={"assembled": True, "audio_muxed": audio is not None, "lyrics": lyrics_report},
    )
    mpath = Path(manifest_path) if manifest_path else out.with_name("manifest.json")
    write_manifest(manifest, mpath)
    manifest["manifest_path"] = safe_relpath(mpath, base)
    return manifest
