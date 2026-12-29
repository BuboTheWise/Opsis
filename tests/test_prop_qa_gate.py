"""Keyframe prop QA gate, re-rolls, and atomic attempt checkpoints."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from opsis.keyframes import generate_keyframes

PNG = bytes.fromhex(
    "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
    "0000000d4944415478da63fcffff3f0300050001a5f645400000000049454e44ae426082"
)


def _project(tmp_path: Path, *, role: str = "hero") -> Path:
    story = tmp_path / "story"
    refs = story / "props" / "references"
    refs.mkdir(parents=True)
    (refs / "lantern.png").write_bytes(PNG)
    (story / "props" / "props.json").write_text(json.dumps({
        "schema": "opsis-props/2",
        "props": {
            "lantern": {
                "name": "lantern",
                "tier": role,
                "canonical_refs": ["references/lantern.png"],
                "states": {"resting": {"prompt": "a lantern on the table"}},
            }
        },
    }), encoding="utf-8")
    board = {
        "schema": "opsis-storyboard/1",
        "duration_s": 5.0,
        "fps": 24,
        "width": 160,
        "height": 96,
        "props_bible": "props/props.json",
        "shots": [{
            "id": "shot-001",
            "start_s": 0.0,
            "end_s": 5.0,
            "duration_s": 5.0,
            "seed": 7,
            "mode": "i2v",
            "keyframe_prompt": "a lantern on the table",
            "motion_prompt": "slow camera move",
            "props": [{"id": "lantern", "state": "resting", "role": role}],
        }],
    }
    (story / "shots.json").write_text(json.dumps(board), encoding="utf-8")
    return story


def _result(status: str, similarity: float | None, reason: str) -> dict:
    return {
        "prop_id": "lantern",
        "state": "resting",
        "status": status,
        "confidence": 0.9,
        "similarity": similarity,
        "bbox": [0, 0, 1, 1],
        "reason": reason,
    }


def test_hero_shot_rerolls_until_pass(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    story = _project(tmp_path)
    calls = {"n": 0}

    def fake_check(*_a, **_k):
        calls["n"] += 1
        if calls["n"] == 1:
            return _result("failed", 0.2, "PROP_OFF_MODEL")
        return _result("passed", 0.9, "OK")

    monkeypatch.setattr("opsis.prop_qa.check_prop", fake_check)
    out = tmp_path / "keyframes"
    manifest, code = generate_keyframes(story / "shots.json", out, backend_name="mock", unload_ollama=False)
    assert code == 0
    gate = manifest["keyframes"]["shot-001"]["prop_qa"]
    assert gate["status"] == "passed"
    assert gate["attempts"] == 2
    assert gate["best_attempt"] == 2
    first = json.loads((out / "prop-qa" / "shot-001" / "attempt-1.json").read_text())
    second = json.loads((out / "prop-qa" / "shot-001" / "attempt-2.json").read_text())
    assert second["seed"] == first["seed"] + 1


def test_three_failures_keep_best_similarity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    story = _project(tmp_path)
    scores = iter([0.1, 0.4, 0.2])

    def fake_check(*_a, **_k):
        return _result("failed", next(scores), "PROP_OFF_MODEL")

    monkeypatch.setattr("opsis.prop_qa.check_prop", fake_check)
    out = tmp_path / "keyframes"
    manifest, code = generate_keyframes(story / "shots.json", out, backend_name="mock", unload_ollama=False)
    assert code == 0
    gate = manifest["keyframes"]["shot-001"]["prop_qa"]
    assert gate["status"] == "failed"
    assert gate["attempts"] == 3
    assert gate["best_attempt"] == 2


def test_non_hero_not_gated_by_default(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    story = _project(tmp_path, role="supporting")
    monkeypatch.setattr("opsis.prop_qa.check_prop", lambda *_a, **_k: _result("failed", 0.1, "PROP_MISSING"))
    out = tmp_path / "keyframes"
    manifest, _code = generate_keyframes(story / "shots.json", out, backend_name="mock", unload_ollama=False)
    assert "prop_qa" not in manifest["keyframes"]["shot-001"]


def test_prop_qa_flag_gates_non_hero(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    story = _project(tmp_path, role="supporting")
    monkeypatch.setattr("opsis.prop_qa.check_prop", lambda *_a, **_k: _result("passed", 0.9, "OK"))
    out = tmp_path / "keyframes"
    manifest, _code = generate_keyframes(
        story / "shots.json", out, backend_name="mock", unload_ollama=False, prop_qa=True
    )
    assert manifest["keyframes"]["shot-001"]["prop_qa"]["status"] == "passed"


def test_no_prop_qa_disables_gate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    story = _project(tmp_path)
    monkeypatch.setattr("opsis.prop_qa.check_prop", lambda *_a, **_k: _result("failed", 0.1, "PROP_MISSING"))
    out = tmp_path / "keyframes"
    manifest, _code = generate_keyframes(
        story / "shots.json", out, backend_name="mock", unload_ollama=False, prop_qa=False
    )
    assert "prop_qa" not in manifest["keyframes"]["shot-001"]


def test_unavailable_qa_is_skipped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    story = _project(tmp_path)
    monkeypatch.setattr(
        "opsis.prop_qa.check_prop",
        lambda *_a, **_k: _result("skipped", None, "PROP_QA_UNAVAILABLE"),
    )
    out = tmp_path / "keyframes"
    manifest, code = generate_keyframes(story / "shots.json", out, backend_name="mock", unload_ollama=False)
    assert code == 0
    assert manifest["keyframes"]["shot-001"]["prop_qa"]["status"] == "skipped"


def test_resume_continues_at_next_attempt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    story = _project(tmp_path)
    out = tmp_path / "keyframes"
    calls = {"n": 0}

    def fake_check(*_a, **_k):
        calls["n"] += 1
        if calls["n"] == 1:
            return _result("failed", 0.2, "PROP_OFF_MODEL")
        return _result("passed", 0.8, "OK")

    monkeypatch.setattr("opsis.prop_qa.check_prop", fake_check)
    original = generate_keyframes.__globals__["_run_prop_qa_gate"]

    def stop_after_first(*args, **kwargs):
        original(*args, **kwargs)
        raise RuntimeError("simulated interruption")

    # Write attempt 1 only by failing the second check path through a partial gate.
    monkeypatch.setattr("opsis.keyframes._run_prop_qa_gate", lambda *a, **k: None)
    generate_keyframes(story / "shots.json", out, backend_name="mock", unload_ollama=False)
    shot_dir = out / "prop-qa" / "shot-001"
    shot_dir.mkdir(parents=True)
    (shot_dir / "attempt-1.png").write_bytes((out / "shot-001.png").read_bytes())
    (shot_dir / "attempt-1.json").write_text(json.dumps({
        "attempt": 1,
        "seed": 7,
        "passed": False,
        "results": [_result("failed", 0.2, "PROP_OFF_MODEL")],
    }), encoding="utf-8")
    before = (shot_dir / "attempt-1.png").read_bytes()
    monkeypatch.setattr("opsis.keyframes._run_prop_qa_gate", original)
    calls["n"] = 1
    manifest, _code = generate_keyframes(story / "shots.json", out, backend_name="mock", unload_ollama=False)
    assert (shot_dir / "attempt-1.png").read_bytes() == before
    assert (shot_dir / "attempt-2.json").is_file()
    assert manifest["keyframes"]["shot-001"]["prop_qa"]["best_attempt"] == 2


def test_attempt_files_use_temp_and_replace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    story = _project(tmp_path)
    monkeypatch.setattr("opsis.prop_qa.check_prop", lambda *_a, **_k: _result("passed", 0.9, "OK"))
    seen: list[str] = []
    real_replace = __import__("os").replace

    def spy(src, dst):
        seen.append(Path(src).name)
        return real_replace(src, dst)

    monkeypatch.setattr("opsis.keyframes.os.replace", spy)
    generate_keyframes(story / "shots.json", tmp_path / "keyframes", backend_name="mock", unload_ollama=False)
    assert any(name.endswith(".tmp") for name in seen)
