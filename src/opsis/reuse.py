"""Discover reusable clips and previous run settings for incremental production."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from opsis.contact_sheet import clip_files, recorded_clip, relative_location, resolve_location
from opsis.provenance import sha256_file

from opsis.backends import is_real_backend

AUDIO_SUFFIXES = {".mp3", ".wav", ".flac", ".m4a", ".ogg", ".aac", ".opus", ".wma"}


class AudioResolveError(ValueError):
    """Storyboard declares audio that cannot be found or does not match audio_sha256."""


def has_audio(path: Path) -> bool:
    try:
        proc = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index", "-of", "csv=p=0", str(path)],
            check=False, capture_output=True, text=True, timeout=60,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return proc.returncode == 0 and bool(proc.stdout.strip())


def cache_audio(audio: str | Path | None, out: Path) -> dict[str, Any]:
    """Remember the soundtrack without storing absolute local paths."""
    if audio is None:
        return {}
    src = Path(audio)
    info: dict[str, Any] = {"audio": relative_location(src, out)}
    if not src.is_file():
        return info
    cache_dir = out / ".opsis-run"
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        dest = cache_dir / ("audio" + src.suffix.lower())
        if src.resolve() != dest.resolve():
            if not dest.is_file() or dest.stat().st_size != src.stat().st_size or sha256_file(dest) != sha256_file(src):
                shutil.copy2(src, dest)
        for old in cache_dir.glob("audio.*"):
            if old != dest and old.is_file():
                old.unlink()
        info["audio_cache"] = dest.relative_to(out).as_posix()
    except OSError as exc:
        print(f"[opsis] warning: could not cache soundtrack: {exc.__class__.__name__}", file=sys.stderr)
    return info


def _audio_refs(board: dict[str, Any]) -> list[str]:
    refs: list[str] = []
    audio = board.get("audio")
    if isinstance(audio, str) and audio.strip():
        refs.append(audio.strip())
    source = board.get("source")
    if isinstance(source, dict):
        path = source.get("path")
        kind = source.get("kind")
        if isinstance(path, str) and path.strip():
            suffix = Path(path).suffix.lower()
            if kind == "audio" or suffix in AUDIO_SUFFIXES:
                if path.strip() not in refs:
                    refs.append(path.strip())
    return refs


def storyboard_declares_audio(board: dict[str, Any]) -> bool:
    if _audio_refs(board):
        return True
    digest = board.get("audio_sha256")
    return isinstance(digest, str) and bool(digest.strip())


def find_storyboard_media(value: str, storyboard_path: str | Path) -> Path | None:
    """Resolve a storyboard-relative media path.

    Tries the path as given when absolute, then relative to the storyboard
    directory, then each parent directory so a repo-root-relative path such as
    ``tracks/<track>/audio/<file>.mp3`` still resolves when shots.json lives in
    a nested folder.
    """
    raw = Path(value).expanduser()
    if raw.is_absolute():
        return raw.resolve() if raw.is_file() else None
    start = Path(storyboard_path).resolve()
    here = start.parent if start.suffix or start.is_file() else start
    seen: set[Path] = set()
    for base in [here, *here.parents, Path.cwd()]:
        resolved_base = base.resolve()
        if resolved_base in seen:
            continue
        seen.add(resolved_base)
        candidate = resolved_base / raw
        if candidate.is_file():
            return candidate.resolve()
    return None


def resolve_storyboard_audio(board: dict[str, Any], storyboard_path: str | Path) -> Path | None:
    """Find the soundtrack declared on the storyboard, verifying audio_sha256 when present."""
    found: Path | None = None
    for ref in _audio_refs(board):
        found = find_storyboard_media(ref, storyboard_path)
        if found is not None:
            break
    digest = board.get("audio_sha256")
    expected = digest.strip().lower() if isinstance(digest, str) and digest.strip() else None
    if found is None:
        return None
    if expected and sha256_file(found) != expected:
        raise AudioResolveError(
            f"storyboard audio_sha256 does not match {found.name}; "
            "refusing to assemble with a different soundtrack"
        )
    return found


def require_assembly_audio(
    board: dict[str, Any],
    storyboard_path: str | Path,
    *,
    explicit: str | Path | None = None,
    no_audio: bool = False,
    previous: dict[str, Any] | None = None,
    out_dir: str | Path | None = None,
) -> Path | None:
    """Pick the soundtrack for assemble/produce.

    ``--audio`` wins. ``--no-audio`` forces a silent export. Otherwise the
    storyboard audio is required when the storyboard declares it; a missing
    declared file is an error, never a silent video.
    """
    if no_audio:
        return None
    if explicit is not None:
        path = Path(explicit).expanduser()
        if not path.is_file():
            raise AudioResolveError(f"audio file not found: {path}")
        digest = board.get("audio_sha256")
        expected = digest.strip().lower() if isinstance(digest, str) and digest.strip() else None
        if expected and sha256_file(path) != expected:
            raise AudioResolveError(
                f"storyboard audio_sha256 does not match {path.name}; "
                "refusing to assemble with a different soundtrack"
            )
        return path.resolve()
    declared = storyboard_declares_audio(board)
    found = resolve_storyboard_audio(board, storyboard_path)
    if found is not None:
        return found
    if declared:
        refs = ", ".join(_audio_refs(board)) or "audio_sha256"
        raise AudioResolveError(
            f"storyboard declares audio ({refs}) but the file was not found; "
            "pass --audio with the soundtrack, or --no-audio to export a silent video"
        )
    if previous is not None and out_dir is not None:
        restored, _ = restore_audio(previous, board, Path(storyboard_path), Path(out_dir))
        return restored
    return None


def restore_audio(
    previous: dict[str, Any],
    board: dict[str, Any],
    board_path: Path,
    out: Path,
) -> tuple[Path | None, bool]:
    """Recover the soundtrack for an incremental run.

    Returns (audio, already_sliced). already_sliced is only true for a legacy
    preview whose audio had to be extracted from its previous final video.
    """
    settings = previous.get("run_settings")
    if isinstance(settings, dict):
        for key in ("audio", "audio_cache"):
            found = resolve_location(settings.get(key), out)
            if found is not None:
                return found, False
        if not settings.get("audio") and not settings.get("audio_cache"):
            return None, False

    found = resolve_storyboard_audio(board, board_path)
    if found is not None:
        return found, False
    base = board_path.resolve().parent
    candidates: list[Any] = [board.get("audio")]
    source = board.get("source")
    if isinstance(source, dict) and source.get("kind") == "audio":
        candidates.append(source.get("path"))
    for candidate in candidates:
        located = resolve_location(candidate, base)
        if located is not None:
            return located, False

    final = out / "final.mp4"
    if final.is_file() and has_audio(final):
        dest = out / ".opsis-run" / "audio.wav"
        dest.parent.mkdir(parents=True, exist_ok=True)
        proc = subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", str(final), "-vn", "-c:a", "pcm_s16le", str(dest)],
            check=False, capture_output=True, text=True, timeout=600,
        )
        if proc.returncode == 0 and dest.is_file():
            print(
                "[opsis] recovered soundtrack from the previous final.mp4; pass --audio to use the original song",
                file=sys.stderr, flush=True,
            )
            return dest, previous.get("preview") is not None
    return None, False


def last_attempt_number(previous: dict[str, Any], shots_dir: Path, sid: str) -> int:
    numbers = [n for n, _ in clip_files(shots_dir, sid)]
    for key in ("attempts", "previous_attempts"):
        for a in previous.get(key) or []:
            if isinstance(a, dict) and a.get("shot_id") == sid:
                try:
                    numbers.append(int(a.get("attempt") or 0))
                except (TypeError, ValueError):
                    pass
    return max(numbers, default=0)


def _request_expectations(
    shot: dict[str, Any],
    board: dict[str, Any],
    previous: dict[str, Any] | None = None,
    quality: str | None = None,
    backend: str | None = None,
) -> dict[str, Any]:
    previous = previous or {}
    backend_name = backend or str(previous.get("backend") or "")
    quality_name = quality if quality is not None else previous.get("quality")
    from opsis.scenes import scene_for_shot

    scene = scene_for_shot(board, str(shot["id"]))
    duration_s = float(scene["duration_s"]) if scene and scene.get("chained") else float(shot["duration_s"])
    if is_real_backend(backend_name):
        from opsis.backends import wangp_qa_expectations

        expected = wangp_qa_expectations(shot, board, quality_name if isinstance(quality_name, str) else None)
        if scene and scene.get("chained"):
            expected["expected_duration_s"] = duration_s
        fps = expected.get("expected_fps")
        duration = expected.get("expected_duration_s")
        frames = None
        if fps and duration:
            frames = int(round(float(duration) * float(fps)))
        expected["expected_frames"] = frames
        return expected
    fps = float(board["fps"])
    return {
        "expected_duration_s": duration_s,
        "expected_width": int(board["width"]),
        "expected_height": int(board["height"]),
        "expected_fps": fps,
        "expected_frames": int(round(duration_s * fps)),
    }


def existing_clip(
    previous: dict[str, Any],
    out: Path,
    shot: dict[str, Any],
    board: dict[str, Any],
    *,
    quality: str | None = None,
    backend: str | None = None,
) -> tuple[Path | None, str]:
    """Find a reusable clip and its QA status."""
    from opsis.qa import clip_matches_request, evaluate_shot, probe_video

    sid = str(shot["id"])
    shots_dir = out / "shots"
    clip, status = recorded_clip(previous, sid, out, shots_dir)
    expectations = _request_expectations(shot, board, previous, quality=quality, backend=backend)

    def _matches(path: Path) -> bool:
        return clip_matches_request(
            path,
            expected_duration_s=expectations.get("expected_duration_s"),
            expected_fps=expectations.get("expected_fps"),
            expected_frames=expectations.get("expected_frames"),
        )

    # An interrupted run may have written a newer clip after the last checkpoint.
    # Checkpoints are written after every shot, so normally the manifest is current.
    if clip is not None and status in {"passed", "failed"}:
        if not probe_video(clip).get("ok"):
            return None, "missing"
        if not _matches(clip):
            # A leftover take from another quality preset or an earlier run
            # must not be trusted just because the attempt filename matches.
            return None, "missing"
        expected_hash = None
        selected = (previous.get("selected_clips") or {}).get(sid) if isinstance(previous.get("selected_clips"), dict) else None
        if isinstance(selected, dict):
            expected_hash = selected.get("sha256")
        if not expected_hash:
            for a in previous.get("attempts") or []:
                if isinstance(a, dict) and a.get("shot_id") == sid and a.get("output") and Path(str(a["output"])).name == clip.name:
                    expected_hash = a.get("sha256")
        if expected_hash and sha256_file(clip) != expected_hash:
            found, found_status = _evaluate_disk(clip, shot, board)
            if found is not None and not _matches(found):
                return None, "missing"
            return found, found_status
        return clip, status

    # If the manifest recorded a winner that was deleted, don't silently reuse an older failed take.
    if status == "missing":
        recorded = any(
            isinstance(a, dict) and a.get("shot_id") == sid
            for a in previous.get("attempts") or []
        ) or (isinstance(previous.get("selected_clips"), dict) and sid in previous["selected_clips"])
        if recorded:
            return None, "missing"

    files = [p for _, p in clip_files(shots_dir, sid) if p.stat().st_size > 0]
    for candidate in reversed(files):
        if not _matches(candidate):
            continue
        found, found_status = _evaluate_disk(candidate, shot, board)
        if found is not None:
            return found, found_status
    return None, "missing"


def _evaluate_disk(clip: Path, shot: dict[str, Any], board: dict[str, Any]) -> tuple[Path | None, str]:
    from opsis.qa import evaluate_shot

    qa = evaluate_shot(clip, shot=shot)
    if "INVALID_VIDEO" in (qa.get("failure_codes") or []):
        return None, "missing"
    return clip, "passed" if qa.get("ok") else "failed"
