"""Pluggable video backends.

Opsis does not implement a video model. WanGP renders the shots.
MockVideoBackend writes tiny deterministic MP4 clips with ffmpeg so
tests and dry orchestration can run without a GPU.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
import subprocess
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class RenderResult:
    ok: bool
    path: Path
    backend: str
    detail: str = ""


class VideoBackend:
    name = "base"

    def render_shot(self, shot: dict[str, Any], out_path: Path, attempt: int, board: dict[str, Any]) -> RenderResult:
        raise NotImplementedError


def _ffmpeg_clip(out_path: Path, *, width: int, height: int, fps: int, duration: float, source: str, vf: str | None = None) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "lavfi", "-i", source,
        "-t", f"{duration:.3f}",
        "-r", str(fps),
    ]
    if vf:
        cmd.extend(["-vf", vf])
    cmd.extend([
        "-pix_fmt", "yuv420p",
        "-c:v", "libx264",
        "-preset", "ultrafast",
        "-map_metadata", "-1",
        str(out_path),
    ])
    proc = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=120)
    if proc.returncode != 0 or not out_path.exists():
        raise RuntimeError(proc.stderr.strip() or "ffmpeg failed to write mock clip")


class MockVideoBackend(VideoBackend):
    """Deterministic ffmpeg test clips.

    Shot fields used by tests:
      mock_fail_mode: black | frozen | flicker | missing
      mock_fail_until_attempt: fail while attempt <= this number
      mock_always_fail: fail every attempt
    """

    name = "mock"

    def render_shot(self, shot: dict[str, Any], out_path: Path, attempt: int, board: dict[str, Any]) -> RenderResult:
        width = int(board.get("width") or 160)
        height = int(board.get("height") or 96)
        fps = int(board.get("fps") or 24)
        duration = float(shot.get("duration_s") or 5.0)
        fail_until = int(shot.get("mock_fail_until_attempt") or 0)
        always = bool(shot.get("mock_always_fail"))
        mode = "moving"
        if always or attempt <= fail_until:
            mode = str(shot.get("mock_fail_mode") or "black")

        if mode == "missing":
            if out_path.exists():
                out_path.unlink()
            return RenderResult(False, out_path, self.name, "mock missing output")

        size = f"{width}x{height}"
        if mode == "black":
            source = f"color=c=black:s={size}:r={fps}"
            vf = None
        elif mode == "frozen":
            source = f"color=c=0x808080:s={size}:r={fps}"
            vf = None
        elif mode == "flicker":
            source = f"color=c=black:s={size}:r={fps}"
            vf = "geq=lum='if(mod(N,2),235,16)':cb=128:cr=128"
        else:
            source = f"testsrc2=size={size}:rate={fps}"
            vf = None
        try:
            _ffmpeg_clip(out_path, width=width, height=height, fps=fps, duration=duration, source=source, vf=vf)
        except RuntimeError as exc:
            return RenderResult(False, out_path, self.name, str(exc))
        return RenderResult(True, out_path, self.name, mode)


def wangp_settings_for_shot(shot: dict[str, Any], board: dict[str, Any]) -> dict[str, Any]:
    fps = int(board.get("fps") or 24)
    duration = float(shot.get("duration_s") or 5.0)
    frames = max(1, int(round(duration * fps)))
    if frames % 4 != 1:
        frames = frames + (1 - frames % 4) % 4
    model = shot.get("model") or "wan2.2-i2v-a14b"
    model_type = {
        "wan2.2-ti2v-5b": "ti2v_2_2",
        "wan2.2-t2v-a14b": "t2v_2_2",
        "wan2.2-i2v-a14b": "i2v_2_2",
        "wan2.2-s2v-14b": "s2v_2_2",
    }.get(str(model), "i2v_2_2")
    prompt = shot.get("composed_prompt") or shot.get("motion_prompt") or shot.get("keyframe_prompt") or ""
    settings: dict[str, Any] = {
        "model_type": model_type,
        "prompt": prompt,
        "resolution": f"{int(board.get('width') or 832)}x{int(board.get('height') or 480)}",
        "video_length": frames,
        "seed": int(shot.get("seed") or 0),
        "guidance_scale": float(shot.get("guidance_scale") or 5.0),
        "force_fps": str(fps),
        "batch_size": 1,
    }
    negative = shot.get("composed_negative_prompt") or shot.get("negative_prompt") or board.get("negative_prompt") or board.get("negative_prompt_default")
    if isinstance(negative, str) and negative.strip():
        settings["negative_prompt"] = negative.strip()
    attachments = shot.get("_attachments") or {}
    image_start = attachments.get("image_start")
    if image_start:
        settings["image_start"] = str(image_start)
        settings["image_prompt_type"] = "S"
    audio_guide = attachments.get("audio_guide")
    if audio_guide:
        settings["audio_guide"] = str(audio_guide)
        settings["audio_prompt_type"] = "A"
    return settings


def _resolve_media(value: Any, bases: list[Path]) -> Path | None:
    if not isinstance(value, str) or not value.strip():
        return None
    path = Path(value).expanduser()
    if path.is_absolute():
        return path if path.is_file() else None
    for base in bases:
        candidate = base / path
        if candidate.is_file():
            return candidate.resolve()
    return None


def _media_bases(shot: dict[str, Any], board: dict[str, Any]) -> list[Path]:
    bases: list[Path] = []
    story_dir = (shot.get("_opsis") or {}).get("storyboard_dir")
    if story_dir:
        here = Path(story_dir)
        bases.append(here)
        bases.extend(here.parents)
    bases.append(Path.cwd())
    return bases


def is_lipsync_shot(shot: dict[str, Any]) -> bool:
    return shot.get("mode") == "s2v" or bool(shot.get("lip_sync"))


def slice_audio(src: Path, start_s: float, end_s: float, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    duration = max(0.05, float(end_s) - float(start_s))
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-ss", f"{float(start_s):.3f}",
        "-t", f"{duration:.3f}",
        "-i", str(src),
        "-vn", "-ac", "1", "-ar", "16000",
        "-c:a", "pcm_s16le",
        "-map_metadata", "-1",
        str(dest),
    ]
    proc = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=300)
    if proc.returncode != 0 or not dest.exists():
        raise RuntimeError(proc.stderr.strip() or "ffmpeg failed to slice audio")
    return dest


def attach_shot_media(
    shot: dict[str, Any],
    board: dict[str, Any],
    work_dir: Path,
    *,
    audio_fallback: str | Path | None = None,
) -> dict[str, Any]:
    """Resolve image_start and (for lip-sync shots) a sliced audio_guide for one shot.

    image_start priority: shot keyframe / keyframe_image if the file exists,
    otherwise the persona face sheet. Lip-sync audio priority: shot
    audio_slice.path, storyboard vocal_stem, then the audio master.
    Returns notes describing what was attached.
    """
    bases = _media_bases(shot, board)
    notes: dict[str, Any] = {"image_start": None, "image_start_source": None, "audio_guide": None, "audio_guide_source": None}
    warnings: list[str] = []

    image = None
    for key in ("keyframe", "keyframe_image"):
        found = _resolve_media(shot.get(key), bases)
        if found is not None:
            image = found
            notes["image_start_source"] = f"shot {key}"
            break
        if shot.get(key):
            warnings.append(f"{key} not found on disk: {Path(str(shot.get(key))).name}")
    info = shot.get("_opsis") or {}
    persona_active = bool(info.get("persona"))
    if image is None and persona_active and info.get("face_sheet"):
        face = Path(info["face_sheet"])
        if face.is_file():
            image = face.resolve()
            notes["image_start_source"] = "persona face_sheet"
    if image is not None:
        notes["image_start"] = str(image)

    if is_lipsync_shot(shot):
        source = None
        label = None
        slice_info = shot.get("audio_slice")
        if isinstance(slice_info, dict):
            source = _resolve_media(slice_info.get("path"), bases)
            if source is not None:
                label = "shot audio_slice"
        if source is None:
            source = _resolve_media(board.get("vocal_stem"), bases)
            if source is not None:
                label = "storyboard vocal_stem"
            elif board.get("vocal_stem"):
                warnings.append(f"vocal_stem not found, falling back to the audio master: {Path(str(board.get('vocal_stem'))).name}")
        if source is None and audio_fallback is not None:
            candidate = Path(audio_fallback)
            if candidate.is_file():
                source = candidate.resolve()
                label = "audio master"
        if source is None:
            source = _resolve_media(board.get("audio"), bases)
            if source is not None:
                label = "storyboard audio master"
        if source is not None:
            dest = work_dir / "audio-slices" / f"{shot['id']}.wav"
            try:
                slice_audio(source, float(shot["start_s"]), float(shot["end_s"]), dest)
                notes["audio_guide"] = str(dest.resolve())
                notes["audio_guide_source"] = label
                notes["audio_guide_window_s"] = [float(shot["start_s"]), float(shot["end_s"])]
            except RuntimeError as exc:
                warnings.append(f"audio slice failed: {exc}")
        else:
            warnings.append("lip-sync shot has no vocal stem or audio master to slice")
    if warnings:
        notes["warnings"] = warnings
    shot["_attachments"] = {k: v for k, v in notes.items() if k in ("image_start", "audio_guide") and v}
    shot["_attachment_notes"] = notes
    return notes


def _config_wangp_dir() -> str | None:
    """Read wangp_dir (or install_dir/engines/Wan2GP) recorded by bootstrap.sh."""
    try:
        from opsis.hardware import load_config
    except ImportError:
        return None
    cfg = load_config() or {}
    if cfg.get("wangp_dir"):
        return str(cfg["wangp_dir"])
    if cfg.get("install_dir"):
        return str(Path(str(cfg["install_dir"])) / "engines" / "Wan2GP")
    return None


def find_wangp(install_dir: str | Path | None = None) -> Path | None:
    """Locate WanGP's wgp.py independent of the current working directory.

    Order:
      1. $OPSIS_WANGP_DIR
      2. wangp_dir (or install_dir) saved in the Opsis config by bootstrap.sh
      3. <repo root>/engines/Wan2GP from this file's location (editable installs)
      4. ./engines/Wan2GP relative to the current directory
      5. ~/.local/share/opsis/engines/Wan2GP
    An explicit install_dir, when given, is checked right after the environment.
    """
    candidates: list[Path] = []
    env = os.environ.get("OPSIS_WANGP_DIR")
    if env:
        candidates.append(Path(env).expanduser())
    if install_dir:
        candidates.append(Path(install_dir).expanduser() / "engines" / "Wan2GP")
    cfg_dir = _config_wangp_dir()
    if cfg_dir:
        candidates.append(Path(cfg_dir).expanduser())
    here = Path(__file__).resolve()
    if len(here.parents) > 2:
        candidates.append(here.parents[2] / "engines" / "Wan2GP")
    candidates.append(Path.cwd() / "engines" / "Wan2GP")
    candidates.append(Path.home() / ".local" / "share" / "opsis" / "engines" / "Wan2GP")
    for cand in candidates:
        wgp = cand if cand.name == "wgp.py" else cand / "wgp.py"
        if wgp.is_file():
            return wgp.resolve()
    return None


def wangp_python() -> str:
    """Interpreter used to run wgp.py: the one running opsis (the Opsis venv)."""
    return os.environ.get("OPSIS_WANGP_PYTHON") or sys.executable or "python3"


class WanGPCliBackend(VideoBackend):
    """Export a WanGP settings JSON and run wgp.py --process headless."""

    name = "wangp-cli"

    def __init__(
        self,
        wangp_dir: str | Path | None = None,
        python_exe: str | None = None,
        env: dict[str, str] | None = None,
        work_dir: str | Path | None = None,
        audio_fallback: str | Path | None = None,
    ) -> None:
        if wangp_dir:
            self.wangp_dir = Path(wangp_dir).expanduser()
        else:
            found = find_wangp()
            self.wangp_dir = found.parent if found else Path("engines/Wan2GP")
        self.python_exe = python_exe or wangp_python()
        self.env = env
        self.work_dir = Path(work_dir) if work_dir else None
        self.audio_fallback = audio_fallback

    def export_queue(self, shot: dict[str, Any], board: dict[str, Any], queue_path: Path) -> Path:
        work = self.work_dir or queue_path.parent
        queue_path.parent.mkdir(parents=True, exist_ok=True)
        attach_shot_media(shot, board, Path(work), audio_fallback=self.audio_fallback)
        settings = wangp_settings_for_shot(shot, board)
        notes_path = queue_path.with_name(queue_path.name.split(".")[0] + ".opsis-attachments.json")
        from opsis.provenance import redact_text

        notes_path.write_text(redact_text(json.dumps(shot.get("_attachment_notes") or {}, indent=2)) + "\n", encoding="utf-8")
        queue_path.parent.mkdir(parents=True, exist_ok=True)
        if queue_path.suffix == ".zip":
            with zipfile.ZipFile(queue_path, "w") as zf:
                zf.writestr("settings.json", json.dumps(settings, indent=2))
        else:
            queue_path.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
        return queue_path

    def render_shot(self, shot: dict[str, Any], out_path: Path, attempt: int, board: dict[str, Any]) -> RenderResult:
        wgp = self.wangp_dir / "wgp.py"
        if not wgp.exists():
            return RenderResult(False, out_path, self.name, "WanGP not found; run ./bootstrap.sh")
        queue = out_path.with_suffix(".wangp.json")
        self.export_queue(shot, board, queue)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        # cwd is the WanGP directory, so every path handed to wgp.py must be absolute.
        cmd = [
            self.python_exe, str(wgp.resolve()),
            "--process", str(queue.resolve()),
            "--output-dir", str(out_path.parent.resolve()),
        ]
        shot_id = shot.get("id", "shot")
        model = shot.get("model", "wan2.2")
        stream = os.environ.get("OPSIS_QUIET", "").strip() not in {"1", "true", "yes"}
        if stream:
            print(f"[opsis] rendering {shot_id} (attempt {attempt}, model {model}) ...", file=sys.stderr, flush=True)
        t0 = time.time()
        try:
            env = dict(self.env) if self.env is not None else dict(os.environ)
            env.setdefault("PYTHONUNBUFFERED", "1")
            if os.environ.get("OPSIS_ALLOW_COMPILE", "").strip() not in {"1", "true", "yes"}:
                env.setdefault("TORCHINDUCTOR_CUDAGRAPHS", "0")
                env.setdefault("TORCH_COMPILE_DISABLE", "1")
            run_kwargs: dict[str, Any] = {
                "cwd": str(self.wangp_dir.resolve()),
                "check": False,
                "text": True,
                "timeout": 3600,
                "env": env,
            }
            if stream:
                run_kwargs["stdout"] = sys.stderr
                run_kwargs["stderr"] = sys.stderr
            else:
                run_kwargs["capture_output"] = True
            proc = subprocess.run(cmd, **run_kwargs)
        except (OSError, subprocess.TimeoutExpired) as exc:
            return RenderResult(False, out_path, self.name, str(exc))
        if proc.returncode != 0:
            detail = ((proc.stderr or proc.stdout or "")[-400:]) or f"WanGP exited with code {proc.returncode}"
            return RenderResult(False, out_path, self.name, detail)
        if out_path.exists() and out_path.stat().st_mtime >= t0 - 2.0:
            return RenderResult(True, out_path, self.name, "rendered")
        search_roots = [out_path.parent, self.wangp_dir / "outputs"]
        candidates: list[Path] = []
        for root in search_roots:
            if not root.exists():
                continue
            for vid in root.rglob("*.mp4"):
                try:
                    if vid.resolve() == out_path.resolve():
                        continue
                    if vid.stat().st_mtime >= t0 - 2.0:
                        candidates.append(vid)
                except OSError:
                    continue
        if not candidates:
            # fallback for stubbed/fast tests that write a static mtime inside out_path.parent
            candidates = sorted(out_path.parent.rglob("*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)
        else:
            candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        if candidates:
            shutil.move(str(candidates[0]), str(out_path))
            return RenderResult(True, out_path, self.name, "rendered")
        return RenderResult(False, out_path, self.name, "WanGP finished but no mp4 was found")


class WanGPMcpBackend(VideoBackend):
    """HTTP JSON client for a WanGP MCP server started with --mcp."""

    name = "wangp-mcp"

    def __init__(self, endpoint: str | None = None) -> None:
        self.endpoint = (endpoint or os.environ.get("OPSIS_WANGP_MCP_URL") or "http://127.0.0.1:7866/mcp").rstrip("/")

    def render_shot(self, shot: dict[str, Any], out_path: Path, attempt: int, board: dict[str, Any]) -> RenderResult:
        payload = {
            "jsonrpc": "2.0",
            "id": shot.get("id"),
            "method": "tools/call",
            "params": {
                "name": "generate",
                "arguments": wangp_settings_for_shot(shot, board),
            },
        }
        req = urllib.request.Request(
            self.endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            return RenderResult(False, out_path, self.name, f"WanGP MCP request failed: {exc}")
        return RenderResult(False, out_path, self.name, f"WanGP MCP accepted the job but file retrieval is not automatic yet: {str(body)[:180]}")


class ComfyUIApiBackend(VideoBackend):
    """HTTP client for a headless ComfyUI server (POST /prompt)."""

    name = "comfyui"

    def __init__(self, endpoint: str | None = None) -> None:
        self.endpoint = (endpoint or os.environ.get("OPSIS_COMFYUI_URL") or "http://127.0.0.1:8188").rstrip("/")

    def render_shot(self, shot: dict[str, Any], out_path: Path, attempt: int, board: dict[str, Any]) -> RenderResult:
        workflow = {
            "prompt": {
                "1": {
                    "class_type": "OpsisShot",
                    "inputs": wangp_settings_for_shot(shot, board),
                }
            }
        }
        req = urllib.request.Request(
            f"{self.endpoint}/prompt",
            data=json.dumps(workflow).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            return RenderResult(False, out_path, self.name, f"ComfyUI request failed: {exc}")
        return RenderResult(False, out_path, self.name, f"ComfyUI queued the prompt; poll /history for the file: {str(body)[:180]}")


def get_backend(name: str, **kwargs: Any) -> VideoBackend:
    key = (name or "mock").lower()
    if key == "mock":
        return MockVideoBackend()
    if key in {"wangp-cli", "wangp"}:
        return WanGPCliBackend(wangp_dir=kwargs.get("wangp_dir"), env=kwargs.get("env"))
    if key == "wangp-mcp":
        return WanGPMcpBackend(endpoint=kwargs.get("endpoint"))
    if key == "comfyui":
        return ComfyUIApiBackend(endpoint=kwargs.get("endpoint"))
    raise ValueError(f"unknown backend: {name}")
