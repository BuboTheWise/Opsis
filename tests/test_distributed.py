"""Distributed rendering: capabilities, shards, shared queues, and local multi-GPU."""

from __future__ import annotations

import getpass
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from opsis import distributed as d
from opsis.assemble import probe_duration_s
from opsis.backends import MockVideoBackend
from opsis.cli import main
from opsis.schema import STORYBOARD_SCHEMA


@pytest.fixture(autouse=True)
def isolated_config(tmp_path, monkeypatch):
    monkeypatch.setenv("OPSIS_CONFIG", str(tmp_path / "config.json"))
    monkeypatch.setenv("OPSIS_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv("OPSIS_PROFILE", raising=False)
    monkeypatch.delenv("OPSIS_GPU", raising=False)
    fixture = tmp_path / "hardware.json"
    fixture.write_text(json.dumps({"gpus": []}), encoding="utf-8")
    monkeypatch.setenv("OPSIS_HARDWARE_FIXTURE", str(fixture))


def read(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def make_board(tmp_path: Path, count: int = 4, *, mixed: bool = True, name: str = "shots.json") -> Path:
    shots = []
    for i in range(count):
        lip = mixed and i % 4 == 3
        shots.append({
            "id": f"shot-{i + 1:03d}",
            "start_s": round(i * 0.5, 3),
            "end_s": round((i + 1) * 0.5, 3),
            "duration_s": 0.5,
            "seed": 10 + i,
            "mode": "s2v" if lip else "t2v",
            "lip_sync": lip,
            "model": "wan2.2-s2v-14b" if lip else "wan2.2-ti2v-5b",
            "motion_prompt": "A paper lantern drifts across a quiet courtyard.",
        })
    path = tmp_path / name
    path.write_text(json.dumps({
        "schema": STORYBOARD_SCHEMA,
        "fps": 12,
        "width": 160,
        "height": 96,
        "shots": shots,
    }), encoding="utf-8")
    return path


def worker(queue: Path, profile: str, *extra: str) -> int:
    return main([
        "worker", str(queue), "--backend", "mock", "--profile", profile,
        "--no-unload-ollama", *extra,
    ])


def make_audio(path: Path, duration: float = 2.0) -> Path:
    subprocess.run([
        "ffmpeg", "-y", "-v", "error", "-f", "lavfi",
        "-i", f"sine=frequency=440:duration={duration}", str(path),
    ], check=True)
    return path


@pytest.mark.parametrize("bad", ["0/3", "4/3", "1/0", "-1/3", "1", "a/b", "1/2/3", ""])
def test_parse_shard_rejects_invalid(bad):
    with pytest.raises(ValueError):
        d.parse_shard(bad)


def test_shards_are_balanced_disjoint_and_complete():
    assert d.parse_shard("1/3") == (1, 3)
    assert d.parse_shard("3/3") == (3, 3)
    shots = [{"id": f"shot-{i + 1:03d}"} for i in range(46)]
    parts = [[s["id"] for s in d.shard_shots(shots, f"{k}/3")] for k in (1, 2, 3)]
    sets = [set(p) for p in parts]
    assert set.union(*sets) == {s["id"] for s in shots}
    assert sum(len(p) for p in parts) == 46
    assert max(map(len, parts)) - min(map(len, parts)) <= 1
    assert parts == [[s["id"] for s in d.shard_shots(list(shots), f"{k}/3")] for k in (1, 2, 3)]


def test_capabilities_cli(capsys):
    reports = {}
    for profile in ("bc250-16g", "nvidia-24g", "cpu-orchestrator"):
        assert main(["capabilities", "--profile", profile, "--json"]) == 0
        reports[profile] = json.loads(capsys.readouterr().out)

    def core(r):
        return {k: r[k] for k in ("tier", "video_models", "keyframes", "lip_sync_14b", "assemble")}

    assert core(reports["bc250-16g"]) == {
        "tier": "16gb", "video_models": ["wan2.2-ti2v-5b"],
        "keyframes": True, "lip_sync_14b": False, "assemble": True,
    }
    assert core(reports["nvidia-24g"]) == {
        "tier": "24gb",
        "video_models": ["wan2.2-ti2v-5b", "wan2.2-i2v-a14b", "wan2.2-t2v-a14b", "wan2.2-s2v-14b"],
        "keyframes": True, "lip_sync_14b": True, "assemble": True,
    }
    assert core(reports["cpu-orchestrator"]) == {
        "tier": "cpu", "video_models": [],
        "keyframes": False, "lip_sync_14b": False, "assemble": True,
    }
    for alias in ("amd-rocm-16g", "nvidia-16g", "nvidia-12g"):
        assert d.profile_capabilities(alias) == d.profile_capabilities("bc250-16g")
    for alias in ("24gb-3090", "amd-rocm-24g"):
        assert d.profile_capabilities(alias) == d.profile_capabilities("nvidia-24g")
    assert d.node_capabilities("plan-only")["tier"] == "cpu"


def test_sharded_produce_and_combine(tmp_path, capsys):
    board = make_board(tmp_path, 4)
    combined = tmp_path / "combined"
    (combined / "shots").mkdir(parents=True)
    for k in (1, 2):
        out = tmp_path / f"s{k}"
        code = main([
            "produce", str(board), "--out-dir", str(out), "--backend", "mock",
            "--profile", "bc250-16g", "--allow-5b-fallback",
            "--shard", f"{k}/2", "--no-unload-ollama", "--json",
            "--allow-t2v-fallback",
        ])
        assert code == 0
        assert f"shard {k}/2 complete (2 shots)" in capsys.readouterr().err
        assert not (out / "final.mp4").exists()
        receipt = read(out / f"shard-{k}-of-2.json")
        expected = ["shot-001", "shot-003"] if k == 1 else ["shot-002", "shot-004"]
        assert receipt["shard"]["shot_ids"] == expected
        assert (out / f"shard-{k}-of-2.metrics.json").is_file()
        for clip in (out / "shots").glob("*.mp4"):
            shutil.copy2(clip, combined / "shots" / clip.name)
        shutil.copy2(out / f"shard-{k}-of-2.json", combined / f"shard-{k}-of-2.json")
    assert main([
        "assemble", "--storyboard", str(board), "--clips-dir", str(combined / "shots"),
        "--out", str(combined / "final.mp4"), "--json",
    ]) == 0
    assert abs(probe_duration_s(combined / "final.mp4") - 2.0) < 0.15


def test_sharded_keyframes(tmp_path):
    board = make_board(tmp_path, 4)
    out = tmp_path / "keyframes"
    assert main(["keyframes", str(board), "--out-dir", str(out), "--backend", "mock", "--shard", "2/2"]) == 0
    assert sorted(p.name for p in out.glob("shot-*.png")) == ["shot-002.png", "shot-004.png"]
    assert (out / "contact-sheet-shard-2-of-2.jpg").is_file()
    assert (out / "shard-2-of-2.json").is_file()


def test_capable_only_produce_skips_heavy_shots(tmp_path):
    board = make_board(tmp_path, 4)
    out = tmp_path / "renders"
    assert main([
        "produce", str(board), "--out-dir", str(out), "--backend", "mock",
        "--profile", "bc250-16g", "--capable-only", "--no-unload-ollama", "--json",
        "--allow-t2v-fallback",
    ]) == 0
    manifest = read(out / "manifest.json")
    assert manifest["capability_skipped"] == ["shot-004"]
    assert set(manifest["selected_clips"]) == {"shot-001", "shot-002", "shot-003"}
    assert not (out / "final.mp4").exists()


def test_hybrid_queue_routes_by_capability_and_finishes(tmp_path, capsys):
    board = make_board(tmp_path, 4)
    audio = make_audio(tmp_path / "song.wav")
    queue = tmp_path / "queue"
    assert main([
        "queue", "init", str(board), "--dir", str(queue), "--audio", str(audio), "--quality", "draft",
    ]) == 0
    for folder in ("claims", "done", "failed", "renders/shots", "keyframes"):
        assert (queue / folder).is_dir()

    rendered: list[tuple[str, str]] = []
    lock = threading.Lock()
    barrier = threading.Barrier(2)

    class Recording(MockVideoBackend):
        def __init__(self, profile):
            self.profile = profile
            self.first = True

        def render_shot(self, shot, out_path, attempt, board):
            with lock:
                rendered.append((self.profile, str(shot["id"])))
            if self.first:
                self.first = False
                barrier.wait(timeout=20)
            return super().render_shot(shot, out_path, attempt, board)

    results = {}

    def run(profile):
        results[profile] = d.run_worker(
            queue, backend_name="mock", backend=Recording(profile), profile=profile,
            capable_only=True, unload_ollama=False,
        )

    threads = [threading.Thread(target=run, args=(p,)) for p in ("bc250-16g", "nvidia-24g")]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)
    assert not any(t.is_alive() for t in threads)
    assert all(code == 0 for _, code in results.values())

    ids = [sid for _, sid in rendered]
    assert sorted(ids) == ["shot-001", "shot-002", "shot-003", "shot-004"]
    assert ("nvidia-24g", "shot-004") in rendered
    assert ("bc250-16g", "shot-001") in rendered
    assert all(profile == "nvidia-24g" for profile, sid in rendered if sid == "shot-004")

    capsys.readouterr()
    assert main(["queue", "status", str(queue), "--json"]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["done"] == 4 and status["ready"] is True
    assert not list((queue / "claims").iterdir())

    assert main(["queue", "finish", str(queue)]) == 0
    final = queue / "renders" / "final.mp4"
    assert final.is_file()
    assert abs(probe_duration_s(final) - 2.0) < 0.15
    assert (queue / "renders" / "contact-sheet.jpg").is_file()
    manifest = read(queue / "renders" / "manifest.json")
    assert manifest["shipped"] is True
    assert manifest["audio_muxed"] is True
    assert list(manifest["selected_clips"]) == ["shot-001", "shot-002", "shot-003", "shot-004"]
    assert len(read(queue / "renders" / "metrics.json")["shots"]) == 4


def test_hybrid_small_worker_leaves_heavy_shots(tmp_path):
    board = make_board(tmp_path, 4)
    queue = tmp_path / "queue"
    d.init_queue(board, queue)
    assert worker(queue, "bc250-16g", "--capable-only") == 0
    status = d.queue_status(queue)
    assert status["shots"]["pending"] == ["shot-004"]
    assert main(["queue", "finish", str(queue)]) == 3
    assert not (queue / "renders" / "final.mp4").exists()

    report, code = d.run_worker(queue, backend_name="mock", profile="cpu-orchestrator", unload_ollama=False)
    assert code == 0 and report["completed"] == []
    report, code = d.run_worker(
        queue, backend_name="mock", profile="nvidia-24g", capable_only=True, once=True, unload_ollama=False,
    )
    assert code == 0 and report["completed"] == ["shot-004"]


def test_pure_bc250_swarm_with_fallback(tmp_path):
    board = make_board(tmp_path, 4)
    data = read(board)
    data["shots"][0]["model"] = "wan2.2-i2v-a14b"
    data["shots"][1]["model"] = "wan2.2-t2v-a14b"
    board.write_text(json.dumps(data), encoding="utf-8")
    queue = tmp_path / "queue"
    d.init_queue(board, queue)

    seen: list[dict] = []
    lock = threading.Lock()

    class Recording(MockVideoBackend):
        def render_shot(self, shot, out_path, attempt, board):
            with lock:
                seen.append({"id": shot["id"], "model": shot.get("model"), "lip_sync": shot.get("lip_sync")})
            return super().render_shot(shot, out_path, attempt, board)

    reports = []

    def run():
        reports.append(d.run_worker(
            queue, backend_name="mock", backend=Recording(), profile="bc250-16g",
            allow_5b_fallback=True, unload_ollama=False,
        ))

    threads = [threading.Thread(target=run) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)
    assert len(reports) == 2
    assert all(code == 0 for _, code in reports)
    assert sorted(s["id"] for s in seen) == ["shot-001", "shot-002", "shot-003", "shot-004"]
    assert all(s["model"] == "wan2.2-ti2v-5b" and not s["lip_sync"] for s in seen)
    assert read(queue / "done" / "shot-004.json")["fallback_5b"] is True
    assert main(["queue", "finish", str(queue)]) == 0
    assert (queue / "renders" / "final.mp4").is_file()
    assert (queue / "renders" / "contact-sheet.jpg").is_file()


def test_stale_claim_recovery(tmp_path):
    board = make_board(tmp_path, 2, mixed=False)
    queue = tmp_path / "queue"
    d.init_queue(board, queue)
    old = d.claim_shot(queue, "shot-001", "worker-bc250-16g-000001", "bc250-16g")
    assert old is not None
    assert d.claim_shot(queue, "shot-001", "worker-bc250-16g-000002", "bc250-16g") is None

    status = d.queue_status(queue)
    assert status["claimed"] == 1
    assert status["shots"]["claimed"][0]["profile"] == "bc250-16g"

    expired = dict(old)
    expired["claimed_at"] = expired["heartbeat_at"] = time.time() - 46 * 60
    (queue / "claims" / "shot-001.lock").write_text(json.dumps(expired), encoding="utf-8")
    assert d.queue_status(queue)["shots"]["claimed"][0]["stale"] is True

    new = d.claim_shot(queue, "shot-001", "worker-bc250-16g-000003", "bc250-16g")
    assert new is not None and new["token"] != old["token"]
    # The expired worker cannot release the replacement worker's claim.
    d.release_claim(queue, "shot-001", old)
    assert (queue / "claims" / "shot-001.lock").is_file()

    expired = dict(new)
    expired["heartbeat_at"] = time.time() - 120
    (queue / "claims" / "shot-001.lock").write_text(json.dumps(expired), encoding="utf-8")
    assert worker(queue, "bc250-16g", "--stale-minutes", "1") == 0
    assert d.queue_status(queue)["ready"] is True
    assert not list((queue / "claims").iterdir())


def test_failed_shot_retry_and_best_effort(tmp_path):
    board = make_board(tmp_path, 2, mixed=False)
    data = read(board)
    data["shots"][1]["mock_always_fail"] = True
    board.write_text(json.dumps(data), encoding="utf-8")
    queue = tmp_path / "queue"
    d.init_queue(board, queue, max_attempts=1)
    assert worker(queue, "bc250-16g") == 3
    assert (queue / "failed" / "shot-002.json").is_file()
    assert (queue / "done" / "shot-001.json").is_file()
    assert main(["queue", "finish", str(queue)]) == 3
    assert main(["queue", "finish", str(queue), "--allow-best-effort"]) == 0
    assert read(queue / "renders" / "manifest.json")["status"] == "best_effort"

    assert worker(queue, "bc250-16g") == 3
    assert (queue / "failed" / "shot-002.json").is_file()


def test_keyframe_queue(tmp_path):
    board = make_board(tmp_path, 2)
    queue = tmp_path / "kq"
    assert main(["queue", "init", str(board), "--dir", str(queue), "--stage", "keyframes"]) == 0
    assert worker(queue, "bc250-16g", "--max-shots", "1") == 0
    assert d.queue_status(queue)["done"] == 1
    assert worker(queue, "nvidia-24g") == 0
    assert main(["queue", "finish", str(queue)]) == 0
    assert (queue / "keyframes" / "shot-001.png").is_file()
    assert (queue / "keyframes" / "shot-002.png").is_file()
    assert (queue / "keyframes" / "contact-sheet.jpg").is_file()


def test_multi_gpu_produce_spawns_parallel_workers(tmp_path, monkeypatch):
    board = make_board(tmp_path, 4)
    out = tmp_path / "renders"
    spawned = []
    real_popen = subprocess.Popen

    def tracking(cmd, *args, **kwargs):
        proc = real_popen(cmd, *args, **kwargs)
        if isinstance(cmd, list) and "worker" in cmd and "opsis" in cmd:
            spawned.append((list(cmd), proc, kwargs.get("start_new_session")))
        return proc

    monkeypatch.setattr(d.subprocess, "Popen", tracking)
    assert main([
        "produce", str(board), "--out-dir", str(out), "--backend", "mock",
        "--profile", "nvidia-24g", "--gpus", "0,1", "--no-unload-ollama", "--json",
        "--allow-t2v-fallback",
    ]) == 0
    assert len(spawned) == 2
    assert [cmd[cmd.index("--gpu") + 1] for cmd, _, _ in spawned] == ["0", "1"]
    assert len({proc.pid for _, proc, _ in spawned}) == 2
    if os.name == "posix":
        assert all(new_session for _, _, new_session in spawned)
    assert all(proc.returncode == 0 for _, proc, _ in spawned)
    assert (out / ".multi-gpu-queue" / "queue.json").is_file()
    assert (out / "final.mp4").is_file()
    assert (out / "contact-sheet.jpg").is_file()
    assert len(list((out / "shots").glob("*.mp4"))) == 4
    assert abs(probe_duration_s(out / "final.mp4") - 2.0) < 0.15

    # Resume reuses every passing clip.
    assert main([
        "produce", str(board), "--out-dir", str(out), "--gpus", "0,1",
        "--resume", "--no-unload-ollama", "--json",
        "--allow-t2v-fallback",
    ]) == 0
    receipts = [read(p) for p in (out / ".multi-gpu-queue" / "done").glob("*.json")]
    assert len(receipts) == 4 and all(r.get("reused") for r in receipts)


def test_multi_gpu_keyframes(tmp_path):
    board = make_board(tmp_path, 3, mixed=False)
    out = tmp_path / "keyframes"
    assert main([
        "keyframes", str(board), "--out-dir", str(out), "--backend", "mock", "--gpus", "0,1",
    ]) == 0
    assert sorted(p.name for p in out.glob("shot-*.png")) == [
        "shot-001.png", "shot-002.png", "shot-003.png",
    ]
    assert (out / "contact-sheet.jpg").is_file()


@pytest.mark.skipif(os.name != "posix", reason="POSIX process groups")
def test_multi_gpu_interrupt_stops_children(tmp_path, monkeypatch):
    board = make_board(tmp_path, 2, mixed=False)
    out = tmp_path / "renders"
    real_popen = subprocess.Popen
    children = []

    def sleeping(cmd, *args, **kwargs):
        if isinstance(cmd, list) and "worker" in cmd and "opsis" in cmd:
            proc = real_popen([sys.executable, "-c", "import time; time.sleep(60)"], *args, **kwargs)
            children.append(proc)
            return proc
        return real_popen(cmd, *args, **kwargs)

    real_sleep = time.sleep

    interrupted = []

    def interrupt(seconds):
        if len(children) == 2 and not interrupted:
            interrupted.append(True)
            raise KeyboardInterrupt
        real_sleep(seconds)

    monkeypatch.setattr(d.subprocess, "Popen", sleeping)
    monkeypatch.setattr(d.time, "sleep", interrupt)
    _, code = d.run_multi_gpu(board, out, "0,1", backend_name="mock", profile="nvidia-24g", unload_ollama=False)
    assert code == 130
    assert len(children) == 2
    assert all(proc.poll() is not None for proc in children)
    assert not (out / ".multi-gpu.lock").exists()


def test_queue_files_are_opsec_clean(tmp_path, monkeypatch):
    hostname = "private-render-host"
    username = "privateperson"
    monkeypatch.setattr(socket, "gethostname", lambda: hostname)
    monkeypatch.setattr(socket, "getfqdn", lambda: hostname + ".local")
    monkeypatch.setattr(getpass, "getuser", lambda: username)
    monkeypatch.setenv("USER", username)
    monkeypatch.setenv("LOGNAME", username)

    private = tmp_path / username
    private.mkdir()
    board = make_board(private, 2)
    data = read(board)
    home = "/" + "home" + "/" + username
    image = private / "frame.png"
    subprocess.run([
        "ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=160x96:rate=1",
        "-frames:v", "1", str(image),
    ], check=True)
    data["shots"][0]["keyframe"] = str(image)
    address = ".".join(["192", "168", "1", "20"])
    data["shots"][0]["motion_prompt"] = f"Lantern near {home}/notes on {hostname} by {username} at {address}"
    data["shots"][1]["mock_always_fail"] = True
    board.write_text(json.dumps(data), encoding="utf-8")
    audio = make_audio(private / "song.wav", 1.0)

    queue = private / "queue"
    d.init_queue(board, queue, audio=audio, max_attempts=1)
    claim = d.claim_shot(queue, "shot-001", d.anonymous_worker_id("nvidia-24g"), "nvidia-24g")
    assert claim is not None
    captured = [(queue / "claims" / "shot-001.lock").read_text(encoding="utf-8")]
    d.release_claim(queue, "shot-001", claim)

    report, code = d.run_worker(queue, backend_name="mock", profile="nvidia-24g", unload_ollama=False)
    assert code == 3
    assert report["worker_id"].startswith("worker-nvidia-24g-")
    assert main(["queue", "finish", str(queue), "--allow-best-effort"]) == 0

    captured.extend(
        p.read_text(encoding="utf-8")
        for p in queue.rglob("*")
        if p.is_file() and p.suffix in {".json", ".lock", ".txt", ".log"}
    )
    assert captured
    for text in captured:
        assert hostname not in text
        assert username not in text
        assert home not in text
        assert str(tmp_path) not in text
        assert ".".join(["192", "168", "1", "20"]) not in text

    snapshot = read(queue / "shots.json")
    assert snapshot["shots"][0]["keyframe"].startswith("inputs/")
    assert (queue / snapshot["shots"][0]["keyframe"]).is_file()


def test_queue_refuses_to_overwrite_existing(tmp_path):
    board = make_board(tmp_path, 1)
    queue = tmp_path / "queue"
    d.init_queue(board, queue)
    with pytest.raises(ValueError):
        d.init_queue(board, queue)


@pytest.mark.parametrize("bad", ["", "0,0", "0,a", "-1,1", "0,"])
def test_parse_gpus_rejects_invalid(bad):
    with pytest.raises(ValueError):
        d.parse_gpus(bad)
