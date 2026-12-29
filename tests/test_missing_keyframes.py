"""Produce refuses i2v shots that have no keyframe unless fallback is explicit."""

from __future__ import annotations

import json
from pathlib import Path

from opsis.cli import main
from opsis.continuity import lint_storyboard
from opsis.doctor import run_doctor
from opsis.qa_loop import MissingKeyframeError, produce
from opsis.tui import _fallback_text
from opsis.ui_manifest import load_state

PNG = bytes.fromhex(
    "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
    "0000000d4944415478da63fcffff3f0300050001a5f645400000000049454e44ae426082"
)


def _board(tmp_path: Path) -> Path:
    board = {
        "schema": "opsis-storyboard/1",
        "duration_s": 2.0,
        "fps": 24,
        "width": 160,
        "height": 96,
        "profile": "cpu-orchestrator",
        "shots": [{
            "id": "shot-001",
            "start_s": 0.0,
            "end_s": 2.0,
            "duration_s": 2.0,
            "seed": 1,
            "mode": "i2v",
            "model": "wan2.2-i2v-a14b",
            "keyframe_prompt": "a quiet window",
            "motion_prompt": "slow push-in",
        }],
    }
    path = tmp_path / "shots.json"
    path.write_text(json.dumps(board), encoding="utf-8")
    return path


def test_produce_refuses_missing_keyframes(tmp_path: Path, capsys) -> None:
    path = _board(tmp_path)
    try:
        produce(path, tmp_path / "run", backend_name="mock", unload_ollama=False, no_audio=True)
    except MissingKeyframeError as exc:
        assert "shot-001" in str(exc)
        assert "opsis keyframes shots.json --backend wangp-cli --shots 001" in str(exc)
    else:
        raise AssertionError("produce should refuse missing keyframes")

    code = main([
        "produce", str(path), "--out-dir", str(tmp_path / "cli"),
        "--backend", "mock", "--no-audio", "--no-unload-ollama", "--json",
    ])
    assert code == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False
    assert payload["missing_keyframes"] == ["shot-001"]
    assert payload["human_command"] == "opsis keyframes shots.json --backend wangp-cli --shots 001"
    assert "opsis keyframes shots.json" in payload["error"]


def test_allow_t2v_fallback_records_manifest_and_inspect(tmp_path: Path) -> None:
    path = _board(tmp_path)
    out = tmp_path / "run"
    manifest, code = produce(
        path, out, backend_name="mock", unload_ollama=False, no_audio=True,
        allow_t2v_fallback=True,
    )
    assert code == 0, manifest
    attempt = manifest["attempts"][0]
    assert attempt["model_fallback"]["reason"] == "no image_start"
    state = load_state(path, out, backend="mock")
    item = state["items"][0]
    assert item["model_fallback"]["reason"] == "no image_start"
    assert "no image_start" in _fallback_text(item["model_fallback"])


def test_lint_and_doctor_report_missing_keyframes(tmp_path: Path) -> None:
    path = _board(tmp_path)
    errors = lint_storyboard(json.loads(path.read_text()), storyboard_dir=tmp_path)
    assert any("missing keyframes" in err and "opsis keyframes" in err for err in errors)
    report = run_doctor(install_dir=tmp_path, storyboard=path)
    assert report["checks"]["keyframes"]["ok"] is False
    assert report["checks"]["keyframes"]["missing"] == ["shot-001"]
    assert "opsis keyframes shots.json" in report["checks"]["keyframes"]["fix"]

    (tmp_path / "keyframes").mkdir()
    (tmp_path / "keyframes" / "shot-001.png").write_bytes(PNG)
    assert lint_storyboard(json.loads(path.read_text()), storyboard_dir=tmp_path) == []
    manifest, code = produce(path, tmp_path / "ok", backend_name="mock", unload_ollama=False, no_audio=True)
    assert code == 0, manifest
