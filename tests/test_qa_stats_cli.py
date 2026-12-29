"""Recompute QA stats for clips already on disk."""

from __future__ import annotations

import json
from pathlib import Path

from opsis.cli import main
from opsis.qa_loop import produce


def _board(tmp_path: Path, *, fail: bool = False) -> Path:
    shot = {
        "id": "shot-001",
        "index": 0,
        "start_s": 0.0,
        "end_s": 2.0,
        "duration_s": 2.0,
        "seed": 11,
        "keyframe_prompt": "original scene",
        "motion_prompt": "slow camera move",
        "mode": "i2v",
        "lip_sync": False,
        "model": "wan2.2-ti2v-5b",
    }
    if fail:
        shot["mock_always_fail"] = True
        shot["mock_fail_mode"] = "frozen"
    board = {
        "schema": "opsis-storyboard/1",
        "duration_s": 2.0,
        "fps": 24,
        "width": 160,
        "height": 96,
        "aspect": "16:9",
        "profile": "24gb-3090",
        "shots": [shot],
    }
    path = tmp_path / "shots.json"
    path.write_text(json.dumps(board), encoding="utf-8")
    return path


def test_qa_stats_cli_json_and_text(tmp_path: Path, capsys) -> None:
    shots = _board(tmp_path, fail=True)
    out = tmp_path / "renders"
    produce(shots, out, backend_name="mock", max_attempts=1, unload_ollama=False, allow_t2v_fallback=True)
    code = main(["qa-stats", str(shots), "--out-dir", str(out), "--json"])
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert code == 1
    assert payload["ok"] is False
    stats = payload["shots"][0]["qa_stats"]
    assert stats["motion"] is not None
    assert stats["frozen_threshold"] == 0.3
    assert stats["frame_count"]
    assert "FROZEN_CLIP" in payload["shots"][0]["failure_codes"]

    code = main(["qa-stats", str(shots), "--out-dir", str(out), "--shot", "001"])
    captured = capsys.readouterr()
    assert code == 1
    assert "shot-001" in captured.out
    assert "motion " in captured.out
    assert "frozen below 0.30" in captured.out


def test_qa_stats_unknown_shot(tmp_path: Path, capsys) -> None:
    shots = _board(tmp_path)
    code = main(["qa-stats", str(shots), "--out-dir", str(tmp_path / "renders"), "--shot", "999", "--json"])
    captured = capsys.readouterr()
    assert code == 2
    payload = json.loads(captured.out)
    assert payload["ok"] is False
