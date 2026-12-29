"""Status, clean, notify, doctor preflight, and version reporting."""

from __future__ import annotations

import json
from pathlib import Path

from opsis.clean import apply_clean, plan_clean
from opsis.cli import main
from opsis.job_status import job_status
from opsis.notify import fire_notification, load_notify_config
from opsis.paths import check_cli_version
from opsis.qa_loop import produce


def _board(tmp_path: Path) -> Path:
    board = {
        "schema": "opsis-storyboard/1",
        "duration_s": 2.0,
        "fps": 24,
        "width": 160,
        "height": 96,
        "aspect": "16:9",
        "profile": "cpu-orchestrator",
        "shots": [{
            "id": "shot-001",
            "index": 0,
            "start_s": 0.0,
            "end_s": 2.0,
            "duration_s": 2.0,
            "seed": 3,
            "keyframe_prompt": "original scene",
            "motion_prompt": "slow camera move",
            "mode": "i2v",
            "lip_sync": False,
            "model": "wan2.2-ti2v-5b",
        }],
    }
    path = tmp_path / "shots.json"
    path.write_text(json.dumps(board), encoding="utf-8")
    return path


def test_status_after_mock_produce(tmp_path: Path, capsys) -> None:
    shots = _board(tmp_path)
    out = tmp_path / "renders"
    produce(shots, out, backend_name="mock", unload_ollama=False, quality="draft", allow_t2v_fallback=True)
    payload = job_status(shots, out)
    assert payload["progress"]["passed"] == 1
    assert payload["progress"]["pending"] == 0
    code = main(["status", str(shots), "--out-dir", str(out)])
    text = capsys.readouterr().out
    assert code == 0
    assert "Step 1/3" in text
    assert "next:" in text
    code_json = main(["status", str(shots), "--out-dir", str(out), "--json"])
    doc = json.loads(capsys.readouterr().out)
    assert code_json == 0
    assert doc["human_command"].startswith("opsis status")
    assert doc["reattach_command"].startswith("opsis tui ")


def test_clean_dry_run_keeps_passed_clip(tmp_path: Path) -> None:
    shots = _board(tmp_path)
    out = tmp_path / "renders"
    produce(shots, out, backend_name="mock", unload_ollama=False, quality="draft", allow_t2v_fallback=True)
    passed = out / "shots" / "shot-001-a1.mp4"
    stale = out / "shots" / "shot-001-a0.mp4"
    stale.write_bytes(b"stale")
    plan = plan_clean(out)
    names = {Path(item["path"]).name for item in plan["files"]}
    assert "shot-001-a0.mp4" in names
    assert "shot-001-a1.mp4" not in names
    assert passed.is_file()
    assert (out / "manifest.json").is_file()
    applied = apply_clean(plan)
    assert applied["removed"] >= 1
    assert passed.is_file()
    assert not stale.exists()
    assert (out / "manifest.json").is_file()


def test_notify_off_by_default(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    cfg = load_notify_config()
    assert cfg["enabled"] is False
    result = fire_notification("job_done", {"status": "passed"})
    assert result["fired"] is False


def test_doctor_human_preflight(capsys) -> None:
    code = main(["doctor"])
    text = capsys.readouterr().out
    assert "Step 1/3" in text
    assert "ffmpeg" in text
    assert "next:" in text
    assert code in {0, 1}


def test_where_reports_cli_version(tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("OPSIS_HOME", str(Path(__file__).resolve().parent.parent))
    code = main(["where", "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert code == 0
    assert payload["cli_version"]
    assert payload["skill_min_cli_version"] == "0.1.1"
    report = check_cli_version(Path(__file__).resolve().parent.parent)
    assert report["ok"] is True
