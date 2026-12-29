"""Assemble progress, atomic publish, CLI summary, and storyboard audio."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from opsis.assemble import assemble_video, probe_duration_s
from opsis.backends import MockVideoBackend
from opsis.cli import main
from opsis.provenance import sha256_file
from opsis.reuse import has_audio, require_assembly_audio


def _board(tmp_path: Path, *, audio: str | None = None, audio_sha256: str | None = None, nested: bool = False) -> Path:
    shots_dir = tmp_path / "video" / "v1" if nested else tmp_path
    shots_dir.mkdir(parents=True, exist_ok=True)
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
    if audio:
        board["audio"] = audio
        board["source"] = {"kind": "audio", "path": audio}
    if audio_sha256:
        board["audio_sha256"] = audio_sha256
    path = shots_dir / "shots.json"
    path.write_text(json.dumps(board), encoding="utf-8")
    return path


def _clips(tmp_path: Path, board_path: Path) -> Path:
    board = json.loads(board_path.read_text(encoding="utf-8"))
    clips = tmp_path / "clips"
    clips.mkdir(exist_ok=True)
    backend = MockVideoBackend()
    for shot in board["shots"]:
        dest = clips / f"{shot['id']}.mp4"
        result = backend.render_shot(shot, dest, 1, board)
        assert result.ok, result.detail
    return clips


def _tone(path: Path, seconds: float = 4.0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}", str(path)],
        check=True,
    )
    return path


def test_assemble_cli_prints_progress_and_summary(tmp_path: Path, capsys) -> None:
    board = _board(tmp_path)
    clips = _clips(tmp_path, board)
    audio = _tone(tmp_path / "tone.wav")
    out = tmp_path / "final.mp4"
    events = tmp_path / "assemble.events.jsonl"
    code = main([
        "assemble", "--storyboard", str(board), "--clips-dir", str(clips),
        "--audio", str(audio), "--out", str(out), "--progress-jsonl", str(events),
    ])
    captured = capsys.readouterr()
    assert code == 0, captured.err
    assert "Assembling 1/2" in captured.err
    assert "retiming shot-001" in captured.err
    assert "concatenating" in captured.err
    assert "muxing audio" in captured.err
    assert "stripping metadata" in captured.err
    assert "verifying final.mp4" in captured.err
    assert "Assemble complete:" in captured.out
    assert "audio muxed" in captured.out
    assert "audio stream present" in captured.out
    assert out.is_file()
    assert has_audio(out)
    payload = [json.loads(line) for line in events.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert payload[0]["type"] == "run_started"
    assert payload[-1]["type"] == "run_finished"
    messages = [e.get("message") or "" for e in payload]
    assert any("Assembling 1/2" in msg for msg in messages)
    assert any(e.get("percent") is not None for e in payload)
    phases = {e.get("phase") for e in payload}
    assert {"retime", "concat", "audio mux", "metadata strip", "final verify"} <= phases


def test_assemble_cli_json_includes_summary(tmp_path: Path, capsys) -> None:
    board = _board(tmp_path)
    clips = _clips(tmp_path, board)
    audio = _tone(tmp_path / "tone.wav")
    out = tmp_path / "final.mp4"
    code = main([
        "assemble", "--storyboard", str(board), "--clips-dir", str(clips),
        "--audio", str(audio), "--out", str(out), "--json",
    ])
    captured = capsys.readouterr()
    assert code == 0, captured.err
    payload = json.loads(captured.out)
    assert payload["summary"].startswith("Assemble complete:")
    assert payload["assemble_summary"]["audio_muxed"] is True
    assert payload["assemble_summary"]["probe"]["has_audio"] is True
    assert "Assembling 1/2" in captured.err


def test_assemble_resolves_repo_relative_storyboard_audio(tmp_path: Path, capsys) -> None:
    audio = _tone(tmp_path / "tracks" / "demo" / "audio" / "song.wav")
    board = _board(
        tmp_path,
        audio="tracks/demo/audio/song.wav",
        audio_sha256=sha256_file(audio),
        nested=True,
    )
    clips = _clips(tmp_path, board)
    out = tmp_path / "final.mp4"
    code = main([
        "assemble", "--storyboard", str(board), "--clips-dir", str(clips),
        "--out", str(out), "--json",
    ])
    captured = capsys.readouterr()
    assert code == 0, captured.err + captured.out
    payload = json.loads(captured.out)
    assert payload["audio_muxed"] is True
    assert has_audio(out)
    assert abs(probe_duration_s(out) - 4.0) < 0.35


def test_assemble_fails_when_declared_audio_missing(tmp_path: Path, capsys) -> None:
    board = _board(tmp_path, audio="tracks/missing/audio/song.wav")
    clips = _clips(tmp_path, board)
    out = tmp_path / "final.mp4"
    code = main([
        "assemble", "--storyboard", str(board), "--clips-dir", str(clips),
        "--out", str(out), "--json",
    ])
    captured = capsys.readouterr()
    assert code == 2
    payload = json.loads(captured.out)
    assert payload["ok"] is False
    assert "declares audio" in payload["error"]
    assert not out.exists()


def test_assemble_no_audio_allows_silent_export(tmp_path: Path, capsys) -> None:
    board = _board(tmp_path, audio="tracks/missing/audio/song.wav")
    clips = _clips(tmp_path, board)
    out = tmp_path / "silent.mp4"
    code = main([
        "assemble", "--storyboard", str(board), "--clips-dir", str(clips),
        "--out", str(out), "--no-audio", "--json",
    ])
    captured = capsys.readouterr()
    assert code == 0, captured.err
    payload = json.loads(captured.out)
    assert payload["audio_muxed"] is False
    assert out.is_file()
    assert not has_audio(out)


def test_assemble_audio_sha256_mismatch_fails(tmp_path: Path) -> None:
    audio = _tone(tmp_path / "song.wav")
    board = _board(tmp_path, audio="song.wav", audio_sha256="0" * 64)
    doc = json.loads(board.read_text(encoding="utf-8"))
    try:
        require_assembly_audio(doc, board)
        raise AssertionError("hash mismatch should fail")
    except ValueError as exc:
        assert "audio_sha256" in str(exc)
    assert audio.is_file()


def test_assemble_writes_temp_then_renames(tmp_path: Path, monkeypatch) -> None:
    board_path = _board(tmp_path)
    board = json.loads(board_path.read_text(encoding="utf-8"))
    clips_dir = _clips(tmp_path, board_path)
    clips = {shot["id"]: clips_dir / f"{shot['id']}.mp4" for shot in board["shots"]}
    out = tmp_path / "final.mp4"
    out.write_bytes(b"previous-final")

    def boom(*_args, **_kwargs):
        raise RuntimeError("probe exploded")

    monkeypatch.setattr("opsis.assemble.verify_assembled_file", boom)
    try:
        assemble_video(board, clips, out, print_progress=False, contact_sheet=False)
        raise AssertionError("verify failure should abort assemble")
    except RuntimeError:
        pass
    assert out.read_bytes() == b"previous-final"
    leftovers = list(tmp_path.glob(".final.mp4.*.tmp.mp4"))
    assert leftovers == []
