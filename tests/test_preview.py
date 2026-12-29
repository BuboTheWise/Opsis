"""Shot-subset preview flags for opsis produce."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from opsis.cli import main
from opsis.qa_loop import produce


def _shot(index: int, start: float, end: float) -> dict:
    return {
        "id": f"shot-{index:03d}",
        "index": index - 1,
        "start_s": start,
        "end_s": end,
        "duration_s": round(end - start, 3),
        "seed": 100 + index,
        "keyframe_prompt": "original scene",
        "motion_prompt": "slow camera move",
        "mode": "i2v",
        "lip_sync": False,
        "model": "wan2.2-ti2v-5b",
    }


def _board() -> dict:
    shots = [
        _shot(1, 0.0, 2.0),
        _shot(2, 2.0, 4.0),
        _shot(3, 4.0, 6.0),
        _shot(4, 6.0, 8.0),
        _shot(5, 8.0, 10.0),
    ]
    return {
        "schema": "opsis-storyboard/1",
        "duration_s": 10.0,
        "fps": 24,
        "width": 160,
        "height": 96,
        "aspect": "16:9",
        "profile": "24gb-3090",
        "shots": shots,
    }


def _audio(path: Path, duration: float = 10.0) -> Path:
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"sine=frequency=440:duration={duration}", str(path)],
        check=True,
    )
    return path


def _probe_duration(path: Path) -> float:
    proc = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
        capture_output=True,
        text=True,
        check=True,
    )
    return float(proc.stdout.strip())


def _streams(path: Path) -> set[str]:
    proc = subprocess.run(
        ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(path)],
        capture_output=True,
        text=True,
        check=True,
    )
    return {s["codec_type"] for s in json.loads(proc.stdout)["streams"]}


def test_bare_test_renders_first_three_shots(tmp_path: Path) -> None:
    board = tmp_path / "shots.json"
    board.write_text(json.dumps(_board()), encoding="utf-8")
    out = tmp_path / "run"
    code = main(["produce", str(board), "--out-dir", str(out), "--backend", "mock", "--test", "--no-unload-ollama", "--json", "--allow-t2v-fallback"])
    assert code == 0
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    ids = sorted({a["shot_id"] for a in manifest["attempts"]})
    assert ids == ["shot-001", "shot-002", "shot-003"]
    assert manifest["preview"]["mode"] == "test"
    assert (out / "final.mp4").exists()


def test_test_one_renders_first_shot(tmp_path: Path) -> None:
    board = tmp_path / "shots.json"
    board.write_text(json.dumps(_board()), encoding="utf-8")
    out = tmp_path / "run"
    code = main(["produce", str(board), "--out-dir", str(out), "--backend", "mock", "--test", "1", "--no-unload-ollama", "--json", "--allow-t2v-fallback"])
    assert code == 0
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    ids = sorted({a["shot_id"] for a in manifest["attempts"]})
    assert ids == ["shot-001"]


def test_shots_flag_selects_named_ids(tmp_path: Path) -> None:
    board = tmp_path / "shots.json"
    board.write_text(json.dumps(_board()), encoding="utf-8")
    out = tmp_path / "run"
    code = main([
        "produce", str(board), "--out-dir", str(out), "--backend", "mock",
        "--shots", "001,004", "--no-unload-ollama", "--json", "--allow-t2v-fallback",
    ])
    assert code == 0
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    ids = sorted({a["shot_id"] for a in manifest["attempts"]})
    assert ids == ["shot-001", "shot-004"]
    assert manifest["preview"]["shot_ids"] == ["shot-001", "shot-004"]


def test_test_and_shots_are_mutually_exclusive(tmp_path: Path, capsys) -> None:
    board = tmp_path / "shots.json"
    board.write_text(json.dumps(_board()), encoding="utf-8")
    code = main([
        "produce", str(board), "--out-dir", str(tmp_path / "run"), "--backend", "mock",
        "--test", "--shots", "001", "--json", "--allow-t2v-fallback",
    ])
    assert code == 2
    payload = json.loads(capsys.readouterr().out)
    assert "cannot be used together" in payload["error"]


def test_unknown_shot_id_errors(tmp_path: Path, capsys) -> None:
    board = tmp_path / "shots.json"
    board.write_text(json.dumps(_board()), encoding="utf-8")
    code = main([
        "produce", str(board), "--out-dir", str(tmp_path / "run"), "--backend", "mock",
        "--shots", "001,099", "--json", "--allow-t2v-fallback",
    ])
    assert code == 2
    payload = json.loads(capsys.readouterr().out)
    assert "unknown shot id" in payload["error"]
    assert "099" in payload["error"]


def test_non_positive_test_is_rejected(tmp_path: Path) -> None:
    board = tmp_path / "shots.json"
    board.write_text(json.dumps(_board()), encoding="utf-8")
    try:
        main(["produce", str(board), "--out-dir", str(tmp_path / "run"), "--test", "0", "--allow-t2v-fallback"])
    except SystemExit as exc:
        assert exc.code == 2
    else:
        raise AssertionError("expected --test 0 to be rejected")


def test_preview_assembly_trims_contiguous_audio(tmp_path: Path) -> None:
    board = tmp_path / "shots.json"
    board.write_text(json.dumps(_board()), encoding="utf-8")
    audio = _audio(tmp_path / "tone.wav", 10.0)
    out = tmp_path / "run"
    manifest, code = produce(
        board,
        out,
        backend_name="mock",
        unload_ollama=False,
        audio=audio,
        test_count=3,
        allow_t2v_fallback=True,
    )
    assert code == 0, manifest
    final = out / "final.mp4"
    assert final.exists()
    assert "audio" in _streams(final)
    assert "video" in _streams(final)
    duration = _probe_duration(final)
    assert 5.4 <= duration <= 6.8, duration


def test_preview_assembly_concats_noncontiguous_audio(tmp_path: Path) -> None:
    board = tmp_path / "shots.json"
    board.write_text(json.dumps(_board()), encoding="utf-8")
    audio = _audio(tmp_path / "tone.wav", 10.0)
    out = tmp_path / "run"
    manifest, code = produce(
        board,
        out,
        backend_name="mock",
        unload_ollama=False,
        audio=audio,
        shot_ids="001,004",
        allow_t2v_fallback=True,
    )
    assert code == 0, manifest
    final = out / "final.mp4"
    assert final.exists()
    assert "audio" in _streams(final)
    duration = _probe_duration(final)
    assert 3.4 <= duration <= 4.8, duration
