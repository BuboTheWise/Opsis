"""Pluggable video backends.

Opsis does not implement a video model. WanGP renders the shots.
MockVideoBackend writes tiny deterministic MP4 clips with ffmpeg so
tests and dry orchestration can run without a GPU.
"""

from __future__ import annotations

import json
import os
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
    prompt = shot.get("motion_prompt") or shot.get("keyframe_prompt") or ""
    return {
        "model_type": model_type,
        "prompt": prompt,
        "resolution": f"{int(board.get('width') or 832)}x{int(board.get('height') or 480)}",
        "video_length": frames,
        "seed": int(shot.get("seed") or 0),
        "guidance_scale": float(shot.get("guidance_scale") or 5.0),
        "force_fps": str(fps),
        "batch_size": 1,
    }


class WanGPCliBackend(VideoBackend):
    """Export a WanGP settings JSON and run wgp.py --process headless."""

    name = "wangp-cli"

    def __init__(
        self,
        wangp_dir: str | Path | None = None,
        python_exe: str | None = None,
        env: dict[str, str] | None = None,
    ) -> None:
        self.wangp_dir = Path(wangp_dir or os.environ.get("OPSIS_WANGP_DIR") or "engines/Wan2GP")
        self.python_exe = python_exe or os.environ.get("OPSIS_WANGP_PYTHON") or "python3"
        self.env = env

    def export_queue(self, shot: dict[str, Any], board: dict[str, Any], queue_path: Path) -> Path:
        settings = wangp_settings_for_shot(shot, board)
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
        cmd = [
            self.python_exe, str(wgp),
            "--process", str(queue),
            "--output-dir", str(out_path.parent),
        ]
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(self.wangp_dir),
                check=False,
                capture_output=True,
                text=True,
                timeout=3600,
                env=self.env,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            return RenderResult(False, out_path, self.name, str(exc))
        if proc.returncode != 0:
            return RenderResult(False, out_path, self.name, (proc.stderr or proc.stdout)[-400:])
        if out_path.exists():
            return RenderResult(True, out_path, self.name, "rendered")
        videos = sorted(out_path.parent.glob("*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)
        if videos:
            videos[0].replace(out_path)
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
