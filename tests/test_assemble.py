"""Assembly, audio mux, and metadata stripping."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from opsis.assemble import assemble_video
from opsis.backends import MockVideoBackend


def _probe(path: Path) -> dict:
    proc = subprocess.run(
        ["ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", str(path)],
        capture_output=True, text=True, check=True,
    )
    return json.loads(proc.stdout)


def test_assemble_concat_mux_and_strip_metadata(tmp_path: Path) -> None:
    board = {
        "schema": "opsis-storyboard/1",
        "duration_s": 4.0,
        "fps": 24,
        "width": 160,
        "height": 96,
        "shots": [
            {"id": "shot-001", "index": 0, "start_s": 0.0, "end_s": 2.0, "duration_s": 2.0, "seed": 1, "mode": "i2v"},
            {"id": "shot-002", "index": 1, "start_s": 2.0, "end_s": 4.0, "duration_s": 2.0, "seed": 2, "mode": "i2v"},
        ],
    }
    clips = {}
    backend = MockVideoBackend()
    for shot in board["shots"]:
        dest = tmp_path / f"{shot['id']}.mp4"
        result = backend.render_shot(shot, dest, 1, board)
        assert result.ok, result.detail
        clips[shot["id"]] = dest

    audio = tmp_path / "tone.wav"
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=4", str(audio)],
        check=True,
    )
    out = tmp_path / "final.mp4"
    manifest = assemble_video(board, clips, out, audio=audio, manifest_path=tmp_path / "manifest.json")
    assert out.exists()
    info = _probe(out)
    kinds = {s["codec_type"] for s in info["streams"]}
    assert "video" in kinds
    assert "audio" in kinds
    tags = {}
    tags.update((info.get("format") or {}).get("tags") or {})
    for stream in info["streams"]:
        tags.update(stream.get("tags") or {})
    lowered = {k.lower(): str(v) for k, v in tags.items()}
    assert "encoder" not in lowered, lowered
    assert manifest["schema"] == "opsis-manifest/1"
    assert manifest["outputs"]
    assert manifest["watermark"] == "none"
