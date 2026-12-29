"""Optional --progress-jsonl emission from the CLI."""

from __future__ import annotations

import json
from pathlib import Path

from opsis.cli import main


def _board(tmp_path: Path) -> Path:
    board = {
        "schema": "opsis-storyboard/1",
        "duration_s": 2.0,
        "fps": 24,
        "width": 160,
        "height": 96,
        "profile": "24gb-3090",
        "shots": [
            {
                "id": "shot-001",
                "start_s": 0.0,
                "end_s": 2.0,
                "duration_s": 2.0,
                "seed": 11,
                "mode": "i2v",
                "keyframe_prompt": "scene",
                "motion_prompt": "slow camera move",
            }
        ],
    }
    path = tmp_path / "shots.json"
    path.write_text(json.dumps(board), encoding="utf-8")
    return path


def _events(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_produce_and_resume_emit_events(tmp_path: Path, capsys) -> None:
    shots = _board(tmp_path)
    events = tmp_path / "produce.events.jsonl"
    code = main([
        "produce", str(shots), "--out-dir", str(tmp_path / "renders"),
        "--backend", "mock", "--json", "--progress-jsonl", str(events),
        "--no-unload-ollama", "--no-restore-ollama",
        "--allow-t2v-fallback",
    ])
    captured = capsys.readouterr()
    assert code == 0, captured.err
    json.loads(captured.out)
    payload = _events(events)
    assert payload[0]["type"] == "run_started"
    assert payload[-1]["type"] == "run_finished"
    assert payload[-1]["exit_code"] == 0
    statuses = [e["item"]["status"] for e in payload if e["type"] == "item"]
    assert "running" in statuses
    assert "passed" in statuses
    finished = [e["item"] for e in payload if e["type"] == "item" and e["item"]["status"] == "passed"]
    assert finished
    assert finished[0].get("render_s") is not None
    manifest = json.loads((tmp_path / "renders" / "manifest.json").read_text(encoding="utf-8"))
    attempt = manifest["attempts"][0]
    assert attempt.get("wall_s") is not None
    assert (attempt.get("qa_probe") or {}).get("duration_s") is not None

    events2 = tmp_path / "resume.events.jsonl"
    code = main([
        "produce", str(shots), "--out-dir", str(tmp_path / "renders"),
        "--backend", "mock", "--json", "--resume", "--progress-jsonl", str(events2),
        "--no-unload-ollama", "--no-restore-ollama",
        "--allow-t2v-fallback",
    ])
    captured = capsys.readouterr()
    json.loads(captured.out)
    assert code == 0
    resume_events = _events(events2)
    reused = [e for e in resume_events if e["type"] == "item" and e["item"]["status"] == "reused"]
    assert reused


def test_keyframes_emit_events(tmp_path: Path, capsys) -> None:
    shots = _board(tmp_path)
    events = tmp_path / "kf.events.jsonl"
    code = main([
        "keyframes", str(shots), "--out-dir", str(tmp_path / "keyframes"),
        "--backend", "mock", "--json", "--progress-jsonl", str(events),
        "--no-unload-ollama", "--no-restore-ollama",
    ])
    captured = capsys.readouterr()
    assert code == 0, captured.err
    json.loads(captured.out)
    payload = _events(events)
    assert payload[0]["type"] == "run_started"
    assert any(e["type"] == "item" for e in payload)
    assert payload[-1]["type"] == "run_finished"


def test_progress_path_collision_and_omit_flag(tmp_path: Path, capsys) -> None:
    shots = _board(tmp_path)
    code = main([
        "produce", str(shots), "--out-dir", str(tmp_path / "renders"),
        "--backend", "mock", "--progress-jsonl", str(shots),
        "--no-unload-ollama",
        "--allow-t2v-fallback",
    ])
    captured = capsys.readouterr()
    assert code == 2
    assert "--progress-jsonl must name a separate event file" in captured.err
    code = main([
        "produce", str(shots), "--out-dir", str(tmp_path / "renders2"),
        "--backend", "mock", "--json",
        "--no-unload-ollama", "--no-restore-ollama",
        "--allow-t2v-fallback",
    ])
    assert code == 0
    assert not (tmp_path / "renders2" / "produce.events.jsonl").exists()
