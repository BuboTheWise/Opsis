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
            "-vf", f"scale={width}:{height},fps={fps},format=yuv420p",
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

    cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(silent)]
    if audio is not None:
        cmd.extend(["-i", str(audio), "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-shortest"])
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
        extra={"assembled": True, "audio_muxed": audio is not None},
    )
    mpath = Path(manifest_path) if manifest_path else out.with_name("manifest.json")
    write_manifest(manifest, mpath)
    manifest["manifest_path"] = safe_relpath(mpath, base)
    return manifest
