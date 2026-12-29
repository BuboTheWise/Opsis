"""Beat-locked ffmpeg assembly with metadata stripped from the export."""

from __future__ import annotations

import json
import os
import secrets
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

from opsis.progress import format_duration
from opsis.provenance import build_manifest, safe_relpath, sha256_file, write_manifest
from opsis.schema import validate_storyboard

ProgressFn = Callable[[dict[str, Any]], None]

ASSEMBLE_TAIL_PHASES = ("concat", "audio mux", "metadata strip", "final verify")
DURATION_TOLERANCE_S = 0.35


class AssembleError(RuntimeError):
    """Assembly failed in a named phase; ``tail`` is the ffmpeg error tail."""

    def __init__(self, phase: str, message: str, *, tail: str = "") -> None:
        self.phase = phase
        self.tail = tail or message
        detail = f"assemble failed during {phase}: {message}"
        if tail and tail not in message:
            detail = f"{detail}\n{tail}"
        super().__init__(detail)


def _error_tail(text: str, *, lines: int = 12) -> str:
    cleaned = [line.rstrip() for line in str(text or "").splitlines() if line.strip()]
    if not cleaned:
        return "ffmpeg failed"
    return "\n".join(cleaned[-lines:])


def _run(cmd: list[str], *, phase: str = "ffmpeg") -> None:
    proc = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=600)
    if proc.returncode != 0:
        tail = _error_tail(proc.stderr or proc.stdout or "ffmpeg failed")
        raise AssembleError(phase, tail.splitlines()[-1] if tail else "ffmpeg failed", tail=tail)


def format_clock(seconds: float) -> str:
    total = max(0, int(round(float(seconds))))
    minutes, secs = divmod(total, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def format_size(num_bytes: int) -> str:
    value = float(max(0, int(num_bytes)))
    if value >= 1024 * 1024:
        mb = value / (1024 * 1024)
        return f"{mb:.0f} MB" if mb >= 10 else f"{mb:.1f} MB"
    if value >= 1024:
        return f"{value / 1024:.0f} KB"
    return f"{int(value)} B"


def relative_output_path(path: str | Path) -> str:
    target = Path(path)
    try:
        return target.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return target.name


def assemble_progress_line(
    *,
    shot_index: int,
    shot_total: int,
    percent: int,
    action: str,
    eta_s: float | None,
) -> str:
    eta = "--" if eta_s is None else format_duration(float(eta_s))
    return f"Assembling {shot_index}/{shot_total} ({percent}%) · {action} · ETA {eta}"


def probe_streams(path: str | Path) -> dict[str, Any]:
    try:
        proc = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-show_entries", "stream=codec_type,duration:format=duration,size",
                "-of", "json",
                str(path),
            ],
            check=False, capture_output=True, text=True, timeout=60,
        )
        info = json.loads(proc.stdout or "{}")
    except (OSError, subprocess.TimeoutExpired, ValueError):
        return {"ok": False, "duration_s": None, "has_audio": False, "has_video": False, "bytes": 0}
    streams = info.get("streams") or []
    kinds = {str(s.get("codec_type") or "") for s in streams}
    duration = probe_duration_s(path)
    size = 0
    try:
        size = int((info.get("format") or {}).get("size") or Path(path).stat().st_size)
    except (OSError, TypeError, ValueError):
        try:
            size = Path(path).stat().st_size
        except OSError:
            size = 0
    return {
        "ok": duration is not None and "video" in kinds,
        "duration_s": duration,
        "has_audio": "audio" in kinds,
        "has_video": "video" in kinds,
        "bytes": size,
    }


def storyboard_total_s(board: dict[str, Any]) -> float:
    """Assembled timeline length: sum of the shot slots being concatenated.

    Preview runs (`--test`, `--shots`) keep the full-song `duration_s` on the
    storyboard, so the probe check uses the slots actually assembled.
    """
    shots = board.get("shots") or []
    if shots:
        return sum(slot_duration_s(shot) for shot in shots)
    try:
        declared = float(board.get("duration_s") or 0.0)
    except (TypeError, ValueError):
        declared = 0.0
    return declared


def verify_assembled_file(
    path: str | Path,
    board: dict[str, Any],
    *,
    expect_audio: bool,
) -> dict[str, Any]:
    probe = probe_streams(path)
    expected = storyboard_total_s(board)
    duration = probe.get("duration_s")
    duration_ok = duration is not None and abs(float(duration) - float(expected)) <= DURATION_TOLERANCE_S
    audio_ok = bool(probe.get("has_audio")) if expect_audio else True
    ok = bool(probe.get("ok")) and duration_ok and audio_ok and int(probe.get("bytes") or 0) > 0
    probe.update({
        "ok": ok,
        "expected_duration_s": expected,
        "duration_ok": duration_ok,
        "audio_ok": audio_ok,
        "expect_audio": expect_audio,
    })
    return probe


def format_assemble_summary(path: str | Path, probe: dict[str, Any], *, audio_muxed: bool) -> str:
    rel = relative_output_path(path)
    duration = format_clock(float(probe.get("duration_s") or 0.0))
    size = format_size(int(probe.get("bytes") or 0))
    audio = "audio muxed" if audio_muxed else "silent"
    return f"Assemble complete: {rel} · {duration} · {size} · {audio}"


def format_probe_check(probe: dict[str, Any]) -> str:
    duration = probe.get("duration_s")
    expected = probe.get("expected_duration_s")
    dur_txt = "--" if duration is None else format_clock(float(duration))
    exp_txt = "--" if expected is None else format_clock(float(expected))
    duration_bit = (
        f"duration {dur_txt} (storyboard {exp_txt})"
        if probe.get("duration_ok")
        else f"duration {dur_txt} differs from storyboard {exp_txt}"
    )
    if probe.get("expect_audio"):
        audio_bit = "audio stream present" if probe.get("has_audio") else "audio stream missing"
    else:
        audio_bit = "audio stream present" if probe.get("has_audio") else "no audio stream"
    status = "ok" if probe.get("ok") else "FAILED"
    return f"Probe {status}: {duration_bit} · {audio_bit}"


class AssembleProgress:
    """Track assemble phases, overall percent, and a per-shot ETA."""

    def __init__(
        self,
        shot_ids: list[str],
        *,
        printer: ProgressFn | None = None,
        emit_events: bool = True,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.shot_ids = [str(x) for x in shot_ids]
        self.shot_total = len(self.shot_ids)
        self.printer = printer
        self.emit_events = emit_events
        self.clock = clock or time.monotonic
        self.started = self.clock()
        self.shot_starts: dict[str, float] = {}
        self.shot_durations: list[float] = []
        self.completed_shots = 0
        self.current_index = 0
        self.current_shot: str | None = None
        self.phase = "retime"
        self.failed_phase: str | None = None

    def _units_total(self) -> int:
        return max(1, self.shot_total + len(ASSEMBLE_TAIL_PHASES))

    def percent(self, *, finishing_shot: bool = False) -> int:
        tail_index = 0
        if self.phase in ASSEMBLE_TAIL_PHASES:
            tail_index = ASSEMBLE_TAIL_PHASES.index(self.phase) + 1
        shown = min(self.shot_total, max(self.completed_shots, self.current_index))
        done = shown + tail_index
        return int(round(done / self._units_total() * 100))

    def eta_s(self) -> float | None:
        if not self.shot_durations:
            return None
        avg = sum(self.shot_durations) / len(self.shot_durations)
        remaining_shots = max(0, self.shot_total - self.completed_shots)
        remaining_tail = 0
        if self.phase == "retime":
            remaining_tail = len(ASSEMBLE_TAIL_PHASES)
        elif self.phase in ASSEMBLE_TAIL_PHASES:
            remaining_tail = len(ASSEMBLE_TAIL_PHASES) - ASSEMBLE_TAIL_PHASES.index(self.phase)
        # Tail phases are cheaper than a retime; keep a fraction of the shot average.
        return avg * remaining_shots + avg * 0.35 * remaining_tail

    def snapshot(self, action: str) -> dict[str, Any]:
        index = self.current_index or self.completed_shots
        if self.phase != "retime":
            index = self.shot_total
        percent = self.percent()
        eta = self.eta_s()
        line = assemble_progress_line(
            shot_index=index,
            shot_total=self.shot_total,
            percent=percent,
            action=action,
            eta_s=eta,
        )
        return {
            "phase": self.phase,
            "action": action,
            "shot_index": index,
            "shot_total": self.shot_total,
            "shot_id": self.current_shot,
            "percent": percent,
            "eta_s": None if eta is None else round(float(eta), 3),
            "line": line,
        }

    def _emit_event(self, info: dict[str, Any], *, item: dict[str, Any] | None = None) -> None:
        if not self.emit_events:
            return
        try:
            from opsis.ui_state import current_writer
        except Exception:  # noqa: BLE001
            return
        writer = current_writer()
        if writer is None or writer.step != "assemble":
            return
        extra = {
            "percent": info["percent"],
            "phase": info["phase"],
            "shot_index": info["shot_index"],
            "shot_total": info["shot_total"],
        }
        writer.emit(
            "item" if item is not None else "run_started",
            item=item,
            item_ids=self.shot_ids if item is None else None,
            message=info["line"],
            extra=extra,
            eta_s=info.get("eta_s"),
        )

    def _publish(self, info: dict[str, Any], *, item: dict[str, Any] | None = None) -> None:
        if self.printer is not None:
            self.printer(info)
        else:
            print(info["line"], file=sys.stderr, flush=True)
        self._emit_event(info, item=item)

    def begin_run(self) -> None:
        if not self.emit_events:
            return
        try:
            from opsis.ui_state import current_writer, emit_targets
        except Exception:  # noqa: BLE001
            return
        writer = current_writer()
        if writer is None or writer.step != "assemble":
            return
        emit_targets(self.shot_ids)

    def start_shot(self, index: int, shot_id: str) -> None:
        self.phase = "retime"
        self.current_index = index
        self.current_shot = shot_id
        self.shot_starts[shot_id] = self.clock()
        info = self.snapshot(f"retiming {shot_id}")
        self._publish(
            info,
            item={"id": shot_id, "status": "running", "stage": "assemble", "attempt": None, "seed": None, "artifact": None, "error": None},
        )

    def finish_shot(self, shot_id: str) -> None:
        started = self.shot_starts.pop(shot_id, self.clock())
        self.shot_durations.append(max(0.0, self.clock() - started))
        self.shot_durations = self.shot_durations[-5:]
        self.completed_shots += 1
        info = self.snapshot(f"retimed {shot_id}")
        self._publish(
            info,
            item={"id": shot_id, "status": "passed", "stage": "assemble", "attempt": None, "seed": None, "artifact": None, "error": None},
        )

    def start_phase(self, phase: str, action: str) -> None:
        self.phase = phase
        self.current_shot = None
        info = self.snapshot(action)
        self._publish(
            info,
            item={"id": phase, "status": "running", "stage": "assemble", "attempt": None, "seed": None, "artifact": None, "error": None},
        )

    def finish_phase(self, phase: str, action: str) -> None:
        self.phase = phase
        info = self.snapshot(action)
        self._publish(
            info,
            item={"id": phase, "status": "passed", "stage": "assemble", "attempt": None, "seed": None, "artifact": None, "error": None},
        )

    def fail(self, phase: str, tail: str) -> None:
        self.failed_phase = phase
        self.phase = phase
        info = self.snapshot(f"failed during {phase}")
        info["error"] = tail
        if self.printer is not None:
            self.printer(info)
        else:
            print(f"Assemble failed during {phase}", file=sys.stderr, flush=True)
            if tail:
                print(tail, file=sys.stderr, flush=True)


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


# Upper bound on gentle slow-motion when a clip is shorter than its storyboard slot
# (draft renders are capped to one Wan window, ~5.06 s, for shots up to ~9 s).
MAX_SLOWDOWN = 2.5
# Clips within this many seconds of their slot are treated as long enough (trim only).
TIMING_TOLERANCE_S = 0.05


def probe_duration_s(path: str | Path) -> float | None:
    """Return the video stream duration in seconds (format duration as fallback), or None."""
    try:
        proc = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-select_streams", "v:0",
                "-show_entries", "stream=duration:format=duration",
                "-of", "json",
                str(path),
            ],
            check=False, capture_output=True, text=True, timeout=60,
        )
        info = json.loads(proc.stdout or "{}")
    except (OSError, subprocess.TimeoutExpired, ValueError):
        return None
    candidates = [s.get("duration") for s in info.get("streams") or []]
    candidates.append((info.get("format") or {}).get("duration"))
    for value in candidates:
        try:
            dur = float(value)
        except (TypeError, ValueError):
            continue
        if dur > 0:
            return dur
    return None


def slot_duration_s(shot: dict[str, Any]) -> float:
    """Storyboard slot length for a shot: end_s - start_s, falling back to duration_s."""
    try:
        slot = float(shot["end_s"]) - float(shot["start_s"])
    except (KeyError, TypeError, ValueError):
        slot = 0.0
    if slot <= 0:
        slot = float(shot.get("duration_s") or 0.0)
    return slot


def slot_frame_count(shot: dict[str, Any], fps: int, target_dur: float) -> int:
    """Frames for a shot, counted from absolute storyboard boundaries.

    Using round(end_s * fps) - round(start_s * fps) makes per-shot rounding
    cancel out, so the concatenated timeline stays locked to the song instead
    of losing a fraction of a frame on every cut.
    """
    try:
        frames = int(round(float(shot["end_s"]) * fps) - round(float(shot["start_s"]) * fps))
    except (KeyError, TypeError, ValueError):
        frames = 0
    if frames <= 0:
        frames = int(round(target_dur * fps))
    return max(1, frames)


def timing_filters(actual_dur: float | None, target_dur: float, fps: int) -> list[str]:
    """Filters that stretch a clip shorter than its slot up to exactly target_dur.

    Returns [] when the clip is long enough (it is trimmed with -t instead).
    Otherwise applies setpts slow-motion (at most MAX_SLOWDOWN x); hold_filters then
    holds the last frame with tpad when the slowed clip is still short. A small extra
    cloned tail covers frame rounding; -frames:v cuts to the slot.
    """
    if actual_dur is None or actual_dur <= 0:
        return []
    if actual_dur >= target_dur - TIMING_TOLERANCE_S:
        return []
    scale = min(target_dur / actual_dur, MAX_SLOWDOWN)
    return [f"setpts={scale:.6f}*PTS"]


def hold_filters(actual_dur: float | None, target_dur: float, fps: int) -> list[str]:
    """Clone-pad the tail so a retimed clip reaches target_dur.

    Must run after the fps filter: tpad placed before fps loses its padded
    frames. The pad covers whatever the (at most MAX_SLOWDOWN x) slow-motion
    did not fill, plus a small tail for frame rounding; -frames:v cuts to the slot.
    """
    if not timing_filters(actual_dur, target_dur, fps):
        return []
    scale = min(target_dur / float(actual_dur), MAX_SLOWDOWN)
    slowed = float(actual_dur) * scale
    remaining = max(0.0, target_dur - slowed)
    pad = remaining + max(2.0 / max(1, fps), 0.1)
    return [f"tpad=stop_mode=clone:stop_duration={pad:.3f}"]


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
    contact_sheet: bool = True,
    failed_shots: list[str] | None = None,
    progress: AssembleProgress | None = None,
    print_progress: bool = True,
) -> dict[str, Any]:
    board = validate_storyboard(storyboard)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    work = Path(work_dir) if work_dir else out.parent / ".opsis-assemble"
    work.mkdir(parents=True, exist_ok=True)

    from opsis.scenes import assembly_units, fill_scene_clips

    clips = fill_scene_clips(board, clips)
    units = assembly_units(board)
    shot_ids = [str(shot["id"]) for shot in units]
    tracker = progress or AssembleProgress(
        shot_ids,
        printer=None if print_progress else (lambda _info: None),
    )
    tracker.begin_run()
    tmp_out = out.with_name(f".{out.name}.{secrets.token_hex(6)}.tmp.mp4")
    phase = "retime"

    fps = int(board.get("fps") or 24)
    width = int(board["width"])
    height = int(board["height"])
    trimmed: list[Path] = []
    try:
        for index, shot in enumerate(units, start=1):
            sid = str(shot["id"])
            phase = "retime"
            tracker.start_shot(index, sid)
            src = clips.get(sid)
            if src is None or not Path(src).exists():
                raise FileNotFoundError(f"missing clip for {sid}")
            dest = work / f"{sid}.trim.mp4"
            # Lock every shot to its exact storyboard slot (end_s - start_s) so
            # short draft clips (one Wan window) cannot drift earlier than the
            # lyrics or let -shortest cut the song off.
            dur = slot_duration_s(shot)
            actual = probe_duration_s(src)
            if shot.get("_chained_scene"):
                frame_s = 1.0 / float(max(1, fps))
                if actual is None or float(actual) + frame_s < float(dur):
                    got = "missing" if actual is None else f"{float(actual):.3f}s"
                    raise AssembleError(
                        "retime",
                        f"{sid} chained scene clip is {got}, planned {float(dur):.3f}s; "
                        "refusing to stretch a short joined clip against the soundtrack",
                    )
            vf = timing_filters(actual, dur, fps) + [
                # Fit mixed aspect ratios (InfiniteTalk buckets to the portrait)
                # inside the storyboard frame and pad the rest, instead of stretching.
                f"scale={width}:{height}:force_original_aspect_ratio=decrease",
                f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:black",
                f"fps={fps}",
                # After fps: hold the last frame when slow-motion alone cannot fill the slot.
                *hold_filters(actual, dur, fps),
                "format=yuv420p",
            ]
            frames = slot_frame_count(shot, fps, dur)
            _run([
                "ffmpeg", "-y", "-v", "error",
                "-i", str(src),
                "-frames:v", str(frames),
                "-vf", ",".join(vf),
                "-an",
                "-c:v", "libx264", "-preset", "ultrafast",
                "-map_metadata", "-1",
                str(dest),
            ], phase="retime")
            trimmed.append(dest)
            tracker.finish_shot(sid)

        phase = "concat"
        tracker.start_phase("concat", "concatenating")
        concat_list = work / "concat.txt"
        concat_list.write_text("".join(f"file '{p.resolve().as_posix()}'\n" for p in trimmed), encoding="utf-8")
        silent = work / "silent.mp4"
        _run([
            "ffmpeg", "-y", "-v", "error",
            "-f", "concat", "-safe", "0", "-i", str(concat_list),
            "-c", "copy",
            str(silent),
        ], phase="concat")
        tracker.finish_phase("concat", "concatenated")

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
                    ], phase="concat")
                    video_input = burned
                    lyrics_report["burned"] = True
                except (RuntimeError, AssembleError) as exc:
                    lyrics_report["reason"] = f"subtitle burn-in failed, exported without burned lyrics: {str(exc)[:200]}"

        phase = "audio mux"
        tracker.start_phase("audio mux", "muxing audio" if audio is not None else "audio mux skipped")
        muxed = work / "muxed.mp4"
        cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(video_input)]
        if audio is not None:
            cmd.extend(["-i", str(audio), "-map", "0:v:0", "-map", "1:a:0"])
            cmd.extend(["-c:v", "copy"] if video_input == silent else ["-c:v", "libx264", "-preset", "medium", "-crf", "18"])
            cmd.extend(["-c:a", "aac", "-shortest"])
        else:
            cmd.extend(["-map", "0:v:0", "-c:v", "copy"])
        cmd.append(str(muxed))
        _run(cmd, phase="audio mux")
        tracker.finish_phase("audio mux", "audio muxed" if audio is not None else "audio mux skipped")

        phase = "metadata strip"
        tracker.start_phase("metadata strip", "stripping metadata")
        _run([
            "ffmpeg", "-y", "-v", "error",
            "-i", str(muxed),
            "-map", "0",
            "-c", "copy",
            "-map_metadata", "-1",
            "-map_chapters", "-1",
            "-fflags", "+bitexact",
            "-flags:v", "+bitexact",
            "-flags:a", "+bitexact",
            "-movflags", "+faststart",
            str(tmp_out),
        ], phase="metadata strip")
        tracker.finish_phase("metadata strip", "metadata stripped")

        phase = "final verify"
        tracker.start_phase("final verify", "verifying final.mp4")
        probe = verify_assembled_file(tmp_out, board, expect_audio=audio is not None)
        if not probe.get("ok"):
            reasons = []
            if not probe.get("duration_ok"):
                reasons.append(
                    f"duration {probe.get('duration_s')}s is not close to storyboard {probe.get('expected_duration_s')}s"
                )
            if audio is not None and not probe.get("has_audio"):
                reasons.append("audio stream missing")
            if not probe.get("has_video"):
                reasons.append("video stream missing")
            raise AssembleError("final verify", "; ".join(reasons) or "probe check failed")
        os.replace(tmp_out, out)
        tracker.finish_phase("final verify", "verified")
    except Exception as exc:
        if tmp_out.exists():
            try:
                tmp_out.unlink()
            except OSError:
                pass
        tail = getattr(exc, "tail", None) or _error_tail(str(exc))
        fail_phase = getattr(exc, "phase", phase)
        tracker.fail(str(fail_phase), str(tail))
        if isinstance(exc, AssembleError):
            raise
        if isinstance(exc, FileNotFoundError):
            raise
        raise AssembleError(str(fail_phase), str(exc).splitlines()[-1], tail=str(tail)) from exc

    base = out.parent
    outputs = {
        safe_relpath(out, base): {"sha256": sha256_file(out), "bytes": out.stat().st_size}
    }
    summary = format_assemble_summary(out, probe, audio_muxed=audio is not None)
    probe_line = format_probe_check(probe)
    manifest = build_manifest(
        status=status,
        shipped=True,
        attempts=attempts or [],
        outputs=outputs,
        backend=backend,
        profile=board.get("profile"),
        extra={
            "assembled": True,
            "audio_muxed": audio is not None,
            "lyrics": lyrics_report,
            "assemble_summary": {
                "path": relative_output_path(out),
                "duration_s": probe.get("duration_s"),
                "duration": format_clock(float(probe.get("duration_s") or 0.0)),
                "bytes": probe.get("bytes"),
                "size": format_size(int(probe.get("bytes") or 0)),
                "audio_muxed": audio is not None,
                "probe": probe,
                "probe_check": probe_line,
                "text": summary,
            },
            "summary": summary,
        },
    )
    mpath = Path(manifest_path) if manifest_path else out.with_name("manifest.json")
    if contact_sheet:
        from opsis.contact_sheet import auto_contact_sheet

        if failed_shots:
            manifest["failed_shots"] = list(failed_shots)
        auto_contact_sheet(manifest, out, base, board=board, clips=clips)
    write_manifest(manifest, mpath)
    manifest["manifest_path"] = safe_relpath(mpath, base)
    if print_progress:
        print(summary, file=sys.stderr, flush=True)
        print(probe_line, file=sys.stderr, flush=True)
    return manifest
