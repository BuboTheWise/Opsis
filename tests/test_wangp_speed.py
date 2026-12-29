"""WanGP speed presets, MMGP profile pass-through, and process-group cleanup."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from opsis.backends import WanGPCliBackend, wangp_settings_for_shot
from opsis.cli import main
from opsis.qa_loop import produce

BOARD = {"width": 1280, "height": 704, "fps": 24, "shots": []}


def _shot(duration: float = 7.0) -> dict:
    return {"id": "shot-001", "duration_s": duration, "motion_prompt": "slow push-in", "model": "wan2.2-i2v-a14b"}


def _stub_wangp(tmp_path: Path) -> Path:
    wangp = tmp_path / "Wan2GP"
    wangp.mkdir()
    (wangp / "wgp.py").write_text("# stub\n", encoding="utf-8")
    return wangp


def test_profile_3_passed_to_wgp(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPSIS_QUIET", "1")
    wangp = _stub_wangp(tmp_path)
    seen: dict = {}

    class FakePopen:
        def __init__(self, cmd, **kwargs):
            seen["cmd"] = list(cmd)
            out = Path(cmd[cmd.index("--output-dir") + 1])
            (out / "clip.mp4").write_bytes(b"\x00")
            self.returncode = 0
            self.pid = os.getpid()

        def communicate(self, timeout=None):
            return "", ""

        def poll(self):
            return 0

    monkeypatch.setattr(subprocess, "Popen", FakePopen)
    backend = WanGPCliBackend(wangp_dir=wangp, env={"OPSIS_WANGP_MMGP": "3", "OPSIS_HARDWARE_PROFILE": "nvidia-24g"})
    result = backend.render_shot(_shot(), tmp_path / "renders" / "shot.mp4", 1, BOARD)
    assert result.ok, result.detail
    cmd = seen["cmd"]
    assert "--profile" in cmd
    assert cmd[cmd.index("--profile") + 1] == "3"
    assert cmd.index("--profile") < cmd.index("--process")


def test_profile_defaults_to_3_for_24g_and_skips_non_numeric(monkeypatch) -> None:
    from opsis.backends import mmgp_profile_for

    monkeypatch.delenv("OPSIS_WANGP_MMGP", raising=False)
    monkeypatch.delenv("OPSIS_HARDWARE_PROFILE", raising=False)
    assert mmgp_profile_for({"OPSIS_HARDWARE_PROFILE": "nvidia-24g"}) == "3"
    assert mmgp_profile_for({"OPSIS_HARDWARE_PROFILE": "amd-rocm-24g"}) == "3"
    assert mmgp_profile_for({"OPSIS_WANGP_MMGP": "4", "OPSIS_HARDWARE_PROFILE": "nvidia-16g"}) == "4"
    assert mmgp_profile_for({"OPSIS_WANGP_MMGP": "low-vram", "OPSIS_HARDWARE_PROFILE": "bc250-16g"}) is None
    assert mmgp_profile_for({"OPSIS_HARDWARE_PROFILE": "nvidia-16g"}) is None


EXPECTED = {
    "draft": {"resolution": "832x480", "num_inference_steps": 12, "max_len": 81},
    "fast": {"resolution": "832x480", "num_inference_steps": 20, "max_len": 129},
    "final": {"resolution": "1280x704", "num_inference_steps": 25, "max_len": 129},
}


@pytest.mark.parametrize("quality", ["draft", "fast", "final"])
@pytest.mark.parametrize("duration", [5.0, 7.0, 8.0])
def test_quality_presets(quality: str, duration: float) -> None:
    settings = wangp_settings_for_shot(_shot(duration), BOARD, quality=quality)
    want = EXPECTED[quality]
    assert settings["resolution"] == want["resolution"]
    assert settings["num_inference_steps"] == want["num_inference_steps"]
    assert settings["fps"] == 16
    assert settings["force_fps"] == "16"
    length = settings["video_length"]
    assert length % 4 == 1
    assert 17 <= length <= want["max_len"] <= 129
    if quality != "draft":
        # 5 s -> 81, 7 s -> 113, 8 s -> 129 frames at 16 fps: one 129-frame window.
        assert length == {5.0: 81, 7.0: 113, 8.0: 129}[duration]


def test_default_quality_is_final() -> None:
    assert wangp_settings_for_shot(_shot(), BOARD) == wangp_settings_for_shot(_shot(), BOARD, quality="final")


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    stat = Path(f"/proc/{pid}/stat")
    if stat.exists():
        # Zombies are dead.
        return stat.read_text().split(")")[-1].split()[0] != "Z"
    return True


@pytest.mark.skipif(os.name != "posix", reason="process groups are POSIX")
def test_timeout_kills_whole_process_group(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPSIS_QUIET", "1")
    monkeypatch.setenv("OPSIS_SHOT_TIMEOUT_S", "2")
    wangp = tmp_path / "Wan2GP"
    wangp.mkdir()
    child_pid_file = tmp_path / "child.pid"
    (wangp / "wgp.py").write_text(
        "import subprocess, sys, time\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'])\n"
        f"open({str(child_pid_file)!r}, 'w').write(str(child.pid))\n"
        "time.sleep(120)\n",
        encoding="utf-8",
    )
    backend = WanGPCliBackend(wangp_dir=wangp, env=dict(os.environ))
    started = time.time()
    result = backend.render_shot(_shot(), tmp_path / "renders" / "shot.mp4", 1, BOARD)
    assert not result.ok
    assert "timed out" in result.detail
    assert time.time() - started < 30
    child_pid = int(child_pid_file.read_text())
    deadline = time.time() + 5
    while _alive(child_pid) and time.time() < deadline:
        time.sleep(0.1)
    assert not _alive(child_pid), "orphaned WanGP worker survived the timeout"


@pytest.mark.skipif(os.name != "posix", reason="process groups are POSIX")
def test_keyboard_interrupt_kills_process_group(tmp_path: Path) -> None:
    from opsis.backends import run_in_process_group

    pid_file = tmp_path / "pids.txt"
    script = (
        "import os, subprocess, sys, time\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'])\n"
        + ("open(%r, 'w').write(str(os.getpid()) + ' ' + str(child.pid))\n" % str(pid_file))
        + "time.sleep(120)\n"
    )
    runner = (
        "import os, signal, sys\n"
        "from opsis.backends import run_in_process_group\n"
        f"signal.signal(signal.SIGINT, signal.default_int_handler)\n"
        "try:\n"
        f"    run_in_process_group([sys.executable, '-c', {script!r}], cwd={str(tmp_path)!r}, env=dict(os.environ), timeout=60, stream=True)\n"
        "except KeyboardInterrupt:\n"
        "    sys.exit(130)\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parent.parent / "src")
    proc = subprocess.Popen([sys.executable, "-c", runner], env=env, stderr=subprocess.DEVNULL)
    deadline = time.time() + 15
    while not pid_file.exists() and time.time() < deadline:
        time.sleep(0.1)
    time.sleep(0.3)
    proc.send_signal(signal.SIGINT)
    assert proc.wait(timeout=20) == 130
    leader, child = (int(x) for x in pid_file.read_text().split())
    deadline = time.time() + 5
    while (_alive(leader) or _alive(child)) and time.time() < deadline:
        time.sleep(0.1)
    assert not _alive(leader)
    assert not _alive(child)


def _write_board(tmp_path: Path) -> Path:
    board = {
        "schema": "opsis-storyboard/1",
        "duration_s": 2.0,
        "fps": 24,
        "width": 160,
        "height": 96,
        "aspect": "16:9",
        "profile": "24gb-3090",
        "shots": [{
            "id": "shot-001", "start_s": 0.0, "end_s": 2.0, "duration_s": 2.0, "seed": 101,
            "keyframe_prompt": "original scene", "motion_prompt": "slow pan",
            "mode": "i2v", "lip_sync": False, "model": "wan2.2-ti2v-5b",
        }],
    }
    path = tmp_path / "shots.json"
    path.write_text(json.dumps(board), encoding="utf-8")
    return path


def test_manifest_records_quality(tmp_path: Path) -> None:
    board = _write_board(tmp_path)
    manifest, _ = produce(board, tmp_path / "out", backend_name="mock", unload_ollama=False, quality="draft", allow_t2v_fallback=True)
    assert manifest["quality"] == "draft"
    manifest, _ = produce(board, tmp_path / "out2", backend_name="mock", unload_ollama=False, allow_t2v_fallback=True)
    assert manifest["quality"] == "final"


def test_cli_quality_flag(tmp_path: Path, capsys) -> None:
    board = _write_board(tmp_path)
    code = main(["produce", str(board), "--backend", "mock", "--quality", "draft", "--no-unload-ollama", "--out-dir", str(tmp_path / "o"), "--json", "--allow-t2v-fallback"])
    assert code == 0
    manifest = json.loads((tmp_path / "o" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["quality"] == "draft"
    with pytest.raises(SystemExit):
        main(["produce", str(board), "--quality", "ultra", "--allow-t2v-fallback"])
