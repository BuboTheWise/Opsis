"""Grader and stubbed agent-test runner."""

from __future__ import annotations

import json
from pathlib import Path

from opsis.agent_test import (
    format_report,
    grade_workspace,
    hermes_argv,
    load_expected,
    run_scenario,
    write_tone,
)
from opsis.cli import main
from opsis.qa_loop import produce


def test_hermes_argv_matches_upstream_noninteractive_skill_load() -> None:
    argv = hermes_argv(model="qwen2.5:9b", skills=["opsis", "melos"], query_file=Path("prompt.txt"))
    assert argv[:3] == ["hermes", "chat", "--oneshot"]
    assert "--quiet" in argv
    assert "--yolo" in argv
    assert argv[argv.index("--query-file") + 1] == "prompt.txt"
    assert argv.count("-s") == 2
    assert "opsis" in argv and "melos" in argv
    assert "--provider" in argv and "ollama" in argv


def test_grader_fails_missing_final(tmp_path: Path) -> None:
    expected = load_expected("draft-assemble")
    report = grade_workspace(tmp_path, expected, backend="mock")
    assert report["ok"] is False
    names = {c["name"] for c in report["failed"]}
    assert "final_exists" in names
    text = format_report({"ok": False, "scenario": "draft-assemble", "backend": "mock", "model": "stub", "grade": report})
    assert "FAIL" in text
    assert "hint:" in text


def test_grader_accepts_mock_produce(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parent.parent
    shots = tmp_path / "shots.json"
    shots.write_text((root / "agent-tests" / "fixtures" / "two-shot.json").read_text(encoding="utf-8"), encoding="utf-8")
    write_tone(tmp_path / "tone.wav", duration_s=10.0)
    out = tmp_path / "renders"
    manifest, code = produce(shots, out, backend_name="mock", audio=tmp_path / "tone.wav", unload_ollama=False, quality="draft", allow_t2v_fallback=True)
    assert code == 0
    assert manifest["status"] == "passed"
    expected = load_expected("draft-assemble")
    report = grade_workspace(tmp_path, expected, backend="mock")
    assert report["ok"] is True, report["failed"]


def test_stub_runner_draft_assemble(tmp_path: Path) -> None:
    result = run_scenario(
        "draft-assemble",
        backend="mock",
        model="stub",
        agent="stub",
        workspace=tmp_path,
        keep_workspace=True,
    )
    assert result["ok"] is True, result
    assert (tmp_path / "renders" / "final.mp4").is_file()


def test_stub_runner_reroll_preserves_passed_clip(tmp_path: Path) -> None:
    result = run_scenario(
        "reroll-failed",
        backend="mock",
        model="stub",
        agent="stub",
        workspace=tmp_path,
        keep_workspace=True,
    )
    assert result["ok"] is True, result.get("grade")
    first = tmp_path / "renders" / "shots" / "shot-001-a1.mp4"
    assert first.is_file()
    assert not (tmp_path / "renders" / "shots" / "shot-001-a2.mp4").exists()
    assert (tmp_path / "renders" / "shots" / "shot-002-a2.mp4").is_file()


def test_stub_runner_resume_does_not_redo_shot_one(tmp_path: Path) -> None:
    result = run_scenario(
        "resume-interrupted",
        backend="mock",
        model="stub",
        agent="stub",
        workspace=tmp_path,
        keep_workspace=True,
    )
    assert result["ok"] is True, result
    assert (tmp_path / "renders" / "shots" / "shot-001-a1.mp4").is_file()
    assert not (tmp_path / "renders" / "shots" / "shot-001-a2.mp4").exists()


def test_stub_runner_e2e_song_to_video(tmp_path: Path) -> None:
    result = run_scenario(
        "e2e-song-to-video",
        backend="mock",
        model="stub",
        agent="stub",
        workspace=tmp_path,
        keep_workspace=True,
    )
    assert result["ok"] is True, result.get("grade") or result
    assert (tmp_path / "renders" / "final.mp4").is_file()
    song_dir = tmp_path / "song"
    assert (song_dir / "release.mp3").is_file() or (song_dir / "release.wav").is_file()
    assert (song_dir / "manifest.json").is_file()


def test_cli_agent_test_stub_draft(tmp_path: Path, capsys, monkeypatch) -> None:
    monkeypatch.setenv("OPSIS_AGENT_TEST_STUB", "1")
    code = main(["agent-test", "--scenario", "draft-assemble", "--backend", "mock", "--agent", "stub", "--model", "stub"])
    captured = capsys.readouterr()
    assert code == 0, captured.out + captured.err
    assert "Step 1/3" in captured.out
    assert "PASS" in captured.out
    assert "next:" in captured.out
    prompt = None
    # Discovery is graded from the stub transcript; prompts themselves are path-free.
    from opsis.agent_test import prompt_has_absolute_path
    assert prompt_has_absolute_path("run opsis where --json") is False
    assert prompt_has_absolute_path("Workspace: /tmp/secret") is True
    results = list((Path(__file__).resolve().parent.parent / "agent-tests" / "results").glob("*-stub.json"))
    assert results


def test_parse_melos_battery_payload_uses_status_and_song_fields() -> None:
    from opsis.agent_test import parse_melos_battery_payload

    rows = parse_melos_battery_payload({
        "ok": True,
        "status": "pass",
        "scenarios": [
            {
                "scenario": "01-instrumental-clip",
                "status": "pass",
                "song_path": "out/release.mp3",
                "song_sha256": "abc123",
            },
            {"scenario": "02-lyrics-clip", "status": "fail"},
        ],
    })
    assert rows[0]["status"] == "PASS"
    assert rows[0]["scenario"] == "01-instrumental-clip"
    assert "sha256=abc123" in rows[0]["detail"]
    assert rows[1]["status"] == "FAIL"


def test_melos_battery_skips_when_verb_missing(monkeypatch, capsys) -> None:
    from opsis import agent_test

    monkeypatch.setattr(agent_test, "melos_agent_test_available", lambda _cmd: False)
    monkeypatch.setattr(agent_test, "find_melos_bin", lambda _repo: ["melos"])
    code = main([
        "agent-test", "--all", "--with-melos", "--backend", "mock",
        "--agent", "stub", "--model", "stub", "--scenario", "draft-assemble",
    ])
    captured = capsys.readouterr()
    # --scenario wins over --all, so with-melos still attempts the Melos battery first.
    assert "SKIP" in captured.out
    assert code == 0
