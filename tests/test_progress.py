"""Batch progress logging for keyframes and video production."""

from __future__ import annotations

import builtins
import json
import re
import shutil
import sys
from pathlib import Path

import pytest

from opsis import distributed, keyframes, progress
from opsis.backends import MockVideoBackend
from opsis.cli import main


@pytest.mark.parametrize("seconds, expected", [
    (-1, "0s"),
    (0, "0s"),
    (42, "42s"),
    (59.6, "1m 00s"),
    (60, "1m 00s"),
    (112, "1m 52s"),
    (3599, "59m 59s"),
    (3600, "1h 0m"),
    (6060, "1h 41m"),
])
def test_format_duration(seconds, expected):
    assert progress.format_duration(seconds) == expected


def test_format_eta_and_progress_tag():
    assert progress.format_eta(42) == "42s"
    assert progress.format_eta(46 * 60) == "46m"
    assert progress.format_eta(3599) == "1h 0m"
    assert progress.format_eta(3 * 3600 + 52 * 60) == "3h 52m"
    assert progress.progress_tag(14, 39) == "[14/39 · 36%]"
    assert progress.progress_tag(14, 46) == "[14/46 · 30%]"
    assert progress.progress_tag(1, 1) == "[1/1 · 100%]"
    assert progress.progress_tag(0, 0) == "[0/0 · 0%]"


def test_rolling_eta_excludes_reused_shots(capsys):
    now = [0.0]
    ids = ["a", "b", "c", "d", "e"]
    tracker = progress.BatchProgress("render", ids, ["b", "c", "e"], clock=lambda: now[0])

    tracker.begin("a")
    tracker.finish("a", "reused")
    assert tracker.rendered == 0
    assert tracker.eta("a") is None

    tracker.begin("b")
    now[0] += 100
    tracker.finish("b", "passed")
    assert tracker.remaining_after("b") == 2
    assert tracker.eta("b") == 200

    tracker.begin("c")
    now[0] += 200
    tracker.finish("c", "failed", "render error")
    assert tracker.eta("c") == 150

    tracker.begin("d")
    tracker.finish("d", "reused")
    assert tracker.rendered == 2
    assert tracker.render_seconds == 300
    assert tracker.eta("d") == 150

    tracker.begin("e")
    now[0] += 150
    tracker.finish("e", "passed")

    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.splitlines() == [
        "[opsis] [1/5 · 20%] render a reused (elapsed 0s)",
        "[opsis] [2/5 · 40%] render b passed in 1m 40s (elapsed 1m 40s · ~3m left)",
        "[opsis] [3/5 · 60%] render c failed in 3m 20s: render error (elapsed 5m 00s · ~2m left)",
        "[opsis] [4/5 · 80%] render d reused (elapsed 5m 00s · ~2m left)",
        "[opsis] [5/5 · 100%] render e passed in 2m 30s (elapsed 7m 30s)",
    ]


def test_pre_render_failure_does_not_affect_average(capsys):
    now = [0.0]
    tracker = progress.BatchProgress("keyframe", ["a", "b", "c"], clock=lambda: now[0])
    tracker.begin("a")
    tracker.finish("a", "failed", "missing prop", rendered=False)
    tracker.begin("b")
    now[0] += 30
    tracker.finish("b", "done")
    assert tracker.rendered == 1
    assert "keyframe b done in 30s (elapsed 30s · ~30s left)" in capsys.readouterr().err


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("OPSIS_CONFIG", str(tmp_path / "config.json"))
    monkeypatch.setenv("OPSIS_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("OPSIS_METRICS", "0")
    monkeypatch.delenv("OPSIS_PROFILE", raising=False)
    monkeypatch.delenv("OPSIS_GPU", raising=False)
    clock = [0.0]
    monkeypatch.setattr(progress, "_now", lambda: clock[0])
    return tmp_path, clock


def write_board(root: Path, count: int = 5, overrides: dict | None = None) -> Path:
    shots = []
    for i in range(count):
        shot = {
            "id": f"shot-{i + 1:03d}",
            "start_s": float(i),
            "end_s": float(i + 1),
            "duration_s": 1.0,
            "seed": 10 + i,
            "mode": "t2v",
            "model": "wan2.2-ti2v-5b",
            "keyframe_prompt": "a paper lantern in a quiet courtyard",
            "motion_prompt": "slow camera move",
        }
        shot.update((overrides or {}).get(i, {}))
        shots.append(shot)
    path = root / "shots.json"
    path.write_text(json.dumps({
        "schema": "opsis-storyboard/1",
        "fps": 12,
        "width": 160,
        "height": 96,
        "shots": shots,
    }), encoding="utf-8")
    return path


def lines(err: str) -> list[str]:
    return [line for line in err.splitlines() if re.search(r"\[\d+/\d+ · \d+%\]", line)]


def run_json(capsys, args: list[str], expected: int = 0) -> list[str]:
    capsys.readouterr()
    code = main(args + ["--json"])
    captured = capsys.readouterr()
    assert code == expected, captured.err
    assert isinstance(json.loads(captured.out), dict)
    assert "[opsis]" not in captured.out
    return lines(captured.err)


def test_keyframes_progress_retries_failures_and_reuse(env, monkeypatch, capsys):
    root, clock = env
    board = write_board(root)
    out = root / "keyframes"
    original = keyframes._mock_image
    sample = original(root / "sample.png", {"resolution": "160x96"})
    calls: list[int] = []
    failing = {"enabled": False}

    def fake(dest, settings):
        calls.append(1)
        clock[0] += 60
        if failing["enabled"] and len(calls) == 2:
            raise RuntimeError("temporary failure")
        if failing["enabled"] and len(calls) == 4:
            raise RuntimeError("permanent failure")
        if failing["enabled"] and len(calls) == 5:
            raise RuntimeError("permanent failure")
        shutil.copyfile(sample, dest)
        return dest

    monkeypatch.setattr(keyframes, "_mock_image", fake)
    base = ["keyframes", str(board), "--backend", "mock", "--out-dir", str(out), "--no-unload-ollama"]

    # Pre-create shots 1 and 3, which the next run will reuse.
    run_json(capsys, base + ["--shots", "001,003"])
    calls.clear()
    failing["enabled"] = True
    clock[0] = 0

    result = run_json(capsys, base, expected=3)
    assert result == [
        "[opsis] [2/5 · 40%] keyframe shot-002 (attempt 1, mock) ...",
        "[opsis] [2/5 · 40%] keyframe shot-002 done in 1m 00s (elapsed 1m 00s · ~2m left)",
        "[opsis] [4/5 · 80%] keyframe shot-004 (attempt 1, mock) ...",
        "[opsis] [4/5 · 80%] keyframe shot-004 (attempt 2, mock) ...",
        "[opsis] [4/5 · 80%] keyframe shot-004 done in 2m 00s (elapsed 3m 00s · ~2m left)",
        "[opsis] [5/5 · 100%] keyframe shot-005 (attempt 1, mock) ...",
        "[opsis] [5/5 · 100%] keyframe shot-005 (attempt 2, mock) ...",
        "[opsis] [5/5 · 100%] keyframe shot-005 failed in 2m 00s: permanent failure (elapsed 5m 00s)",
    ]

    # A subset counts only the selected shots.
    failing["enabled"] = False
    clock[0] = 0
    subset = run_json(capsys, base + ["--shots", "003,004", "--overwrite"])
    assert subset == [
        "[opsis] [1/2 · 50%] keyframe shot-003 (attempt 1, mock) ...",
        "[opsis] [1/2 · 50%] keyframe shot-003 done in 1m 00s (elapsed 1m 00s · ~1m left)",
        "[opsis] [2/2 · 100%] keyframe shot-004 (attempt 1, mock) ...",
        "[opsis] [2/2 · 100%] keyframe shot-004 done in 1m 00s (elapsed 2m 00s)",
    ]


def test_keyframes_failure_before_rendering(env, capsys):
    root, _ = env
    board = write_board(root, count=1, overrides={0: {"prop_images": ["missing.png"]}})
    result = run_json(capsys, [
        "keyframes", str(board), "--backend", "mock", "--out-dir", str(root / "out"),
        "--no-unload-ollama",
    ], expected=3)
    assert len(result) == 1
    assert result[0].startswith("[opsis] [1/1 · 100%] keyframe shot-001 failed in 0s: prop reference image not found")


def test_produce_progress_resume_and_json(env, monkeypatch, capsys):
    root, clock = env
    board = write_board(root)
    out = root / "renders"
    original = MockVideoBackend.render_shot
    cache: dict[str, Path] = {}
    active = {"fail": set()}

    def fake(self, shot, clip, attempt, board_doc):
        sid = str(shot["id"])
        clock[0] += 120
        if sid in active["fail"]:
            from opsis.backends import RenderResult
            return RenderResult(False, clip, self.name, "mock render failed")
        if "clip" not in cache:
            result = original(self, shot, clip, attempt, board_doc)
            cache["clip"] = root / "cached.mp4"
            shutil.copyfile(clip, cache["clip"])
            return result
        clip.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(cache["clip"], clip)
        from opsis.backends import RenderResult
        return RenderResult(True, clip, self.name, "rendered")

    monkeypatch.setattr(MockVideoBackend, "render_shot", fake)
    base = [
        "produce", str(board), "--backend", "mock", "--out-dir", str(out),
        "--no-unload-ollama", "--max-attempts", "1",
        "--allow-t2v-fallback",
    ]

    active["fail"] = {"shot-002", "shot-004"}
    first = run_json(capsys, base + ["--shots", "001,002,003,004"], expected=3)
    assert first[0] == "[opsis] [1/4 · 25%] render shot-001 (attempt 1, mock, wan2.2-ti2v-5b) ..."
    assert first[1] == "[opsis] [1/4 · 25%] render shot-001 passed in 2m 00s (elapsed 2m 00s · ~6m left)"
    assert first[3] == (
        "[opsis] [2/4 · 50%] render shot-002 failed in 2m 00s: INVALID_VIDEO (mock render failed) "
        "(elapsed 4m 00s · ~4m left)"
    )
    assert first[-1].startswith("[opsis] [4/4 · 100%] render shot-004 failed in 2m 00s")
    assert "left" not in first[-1]

    active["fail"] = set()
    clock[0] = 0
    resumed = run_json(capsys, base + ["--resume"])
    assert resumed == [
        "[opsis] [2/4 · 50%] render shot-002 (attempt 2, mock, wan2.2-ti2v-5b) ...",
        "[opsis] [2/4 · 50%] render shot-002 passed in 2m 00s (elapsed 2m 00s · ~2m left)",
        "[opsis] [4/4 · 100%] render shot-004 (attempt 2, mock, wan2.2-ti2v-5b) ...",
        "[opsis] [4/4 · 100%] render shot-004 passed in 2m 00s (elapsed 4m 00s)",
    ]


def test_produce_retry_and_exception_progress(env, monkeypatch, capsys):
    root, clock = env
    board = write_board(root, count=1, overrides={0: {"mock_fail_until_attempt": 1, "mock_fail_mode": "missing"}})
    from opsis.qa_loop import produce

    manifest, code = produce(
        board, root / "run", backend_name="mock", max_attempts=2,
        unload_ollama=False, assemble=False, allow_t2v_fallback=True,
    )
    assert code == 0, manifest
    result = lines(capsys.readouterr().err)
    assert result == [
        "[opsis] [1/1 · 100%] render shot-001 (attempt 1, mock, wan2.2-ti2v-5b) ...",
        "[opsis] [1/1 · 100%] render shot-001 (attempt 2, mock, wan2.2-ti2v-5b) ...",
        "[opsis] [1/1 · 100%] render shot-001 passed in 0s (elapsed 0s)",
    ]

    class Broken(MockVideoBackend):
        def render_shot(self, *args, **kwargs):
            clock[0] += 5
            raise RuntimeError("backend stopped")

    with pytest.raises(RuntimeError, match="backend stopped"):
        produce(board, root / "broken", backend=Broken(), unload_ollama=False, assemble=False, allow_t2v_fallback=True)
    result = lines(capsys.readouterr().err)
    assert result[-1] == (
        "[opsis] [1/1 · 100%] render shot-001 failed in 5s: RuntimeError: backend stopped (elapsed 5s)"
    )


@pytest.mark.parametrize("stage", ["video", "keyframes"])
def test_distributed_worker_reports_queue_progress(env, capsys, stage):
    root, _ = env
    board = write_board(root, count=2)
    queue = root / "queue"
    distributed.init_queue(board, queue, stage=stage, backend="mock")
    report, code = distributed.run_worker(queue, backend_name="mock", unload_ollama=False)
    assert code == 0, report
    captured = capsys.readouterr()
    result = lines(captured.err)
    assert captured.out == ""
    assert len(result) == 4, captured.err
    assert "[1/2 · 50%]" in result[0] and "[1/2 · 50%]" in result[1]
    assert "[2/2 · 100%]" in result[2] and "[2/2 · 100%]" in result[3]
    assert all(line.startswith("[opsis] worker-") for line in result)
    assert progress.batch_progress("render", [], []).label == ""


def test_progress_is_flushed_to_stderr(monkeypatch):
    calls = []

    def record(*args, **kwargs):
        calls.append((args, kwargs))

    monkeypatch.setattr(builtins, "print", record)
    tracker = progress.BatchProgress("keyframe", ["shot-001"], clock=lambda: 0.0)
    tracker.begin("shot-001")
    tracker.start("shot-001", 1, "wangp-cli", "qwen_image_edit_plus2_20B")
    tracker.finish("shot-001", "done")
    assert len(calls) == 2
    assert calls[0][0][0] == (
        "[opsis] [1/1 · 100%] keyframe shot-001 (attempt 1, wangp-cli, model qwen_image_edit_plus2_20B) ..."
    )
    assert all(kwargs == {"file": sys.stderr, "flush": True} for _, kwargs in calls)
