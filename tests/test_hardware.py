"""GPU autodetection, profile selection, and config."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from opsis.cli import main
from opsis.hardware import (
    detect_gpus,
    load_config,
    resolve_selection,
    save_config,
)

ROOT = Path(__file__).resolve().parent.parent


def _write_fixture(tmp_path: Path, doc: dict) -> Path:
    path = tmp_path / "hardware.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def test_single_nvidia_24g(tmp_path: Path, monkeypatch) -> None:
    fixture = _write_fixture(tmp_path, {
        "nvidia_smi": "0, NVIDIA GeForce RTX 3090, 24576\n",
    })
    monkeypatch.setenv("OPSIS_HARDWARE_FIXTURE", str(fixture))
    gpus = detect_gpus()
    assert len(gpus) == 1
    assert gpus[0]["vendor"] == "nvidia"
    assert gpus[0]["memory_gb"] >= 22
    selection = resolve_selection()
    assert selection["profile"] == "nvidia-24g"
    assert selection["gpu_index"] == 0
    assert selection["backend"] == "cuda"
    assert selection["device_env"]["CUDA_VISIBLE_DEVICES"] == "0"


def test_multi_gpu_autopick_and_overrides(tmp_path: Path, monkeypatch) -> None:
    fixture = _write_fixture(tmp_path, {
        "nvidia_smi": "0, NVIDIA GeForce RTX 3060, 12288\n1, NVIDIA GeForce RTX 3090, 24576\n",
        "drm": [
            {"card": "card0", "vendor": "0x8086", "device": "0x9a49", "label": "Intel integrated GPU"},
        ],
    })
    monkeypatch.setenv("OPSIS_HARDWARE_FIXTURE", str(fixture))
    monkeypatch.delenv("OPSIS_PROFILE", raising=False)
    monkeypatch.delenv("OPSIS_GPU", raising=False)
    gpus = detect_gpus()
    assert len(gpus) == 3
    auto = resolve_selection()
    assert auto["profile"] == "nvidia-24g"
    chosen = next(g for g in gpus if g["index"] == auto["gpu_index"])
    assert "3090" in chosen["name"]
    assert auto["multiple_gpus"] is True
    assert auto["override_hint"]

    small = next(g for g in gpus if "3060" in g["name"])
    by_gpu = resolve_selection(gpu=small["index"])
    assert by_gpu["gpu_index"] == small["index"]
    assert by_gpu["profile"] == "nvidia-12g"
    assert by_gpu["device_env"]["CUDA_VISIBLE_DEVICES"] == str(small["vendor_index"])

    forced = resolve_selection(profile="nvidia-16g", gpu=small["index"])
    assert forced["profile"] == "nvidia-16g"
    assert forced["gpu_index"] == small["index"]

    intel = next(g for g in gpus if g["vendor"] == "intel")
    assert intel["supported"] is False
    igpu = resolve_selection(gpu=intel["index"])
    assert igpu["profile"] == "cpu-orchestrator"


def test_bc250_unified_memory(tmp_path: Path, monkeypatch) -> None:
    fixture = _write_fixture(tmp_path, {
        "rocminfo": "Agent 2\n  Name:                    gfx1013\n  Marketing Name:          AMD Cyan Skillfish\n",
        "lspci": "01:00.0 VGA compatible controller [0300]: AMD Cyan Skillfish [1002:13fe]\n",
        "meminfo": "MemTotal:       15728640 kB\n",
        "drm": [
            {
                "card": "card0",
                "vendor": "0x1002",
                "device": "0x13fe",
                "vram_total": "536870912",
                "gtt_total": "16106127360",
                "uevent": "DRIVER=amdgpu\nPCI_ID=1002:13FE\n",
            }
        ],
    })
    monkeypatch.setenv("OPSIS_HARDWARE_FIXTURE", str(fixture))
    gpus = detect_gpus()
    assert len(gpus) == 1
    assert gpus[0]["kind"] == "bc250"
    assert gpus[0]["gfx"] == "gfx1013"
    assert gpus[0]["memory_gb"] >= 14
    selection = resolve_selection()
    assert selection["profile"] == "bc250-16g"
    assert selection["backend"] == "rocm"
    assert selection["strict_ollama_handoff"] is True
    assert selection["device_env"]["HIP_VISIBLE_DEVICES"] == "0"
    assert selection["device_env"]["ROCR_VISIBLE_DEVICES"] == "0"
    assert selection["device_env"]["PYTORCH_ROCM_ARCH"] == "gfx1013"


def test_discrete_amd_rocm_profiles(tmp_path: Path, monkeypatch) -> None:
    fixture16 = _write_fixture(tmp_path, {
        "drm": [
            {
                "card": "card0",
                "vendor": "0x1002",
                "device": "0x744c",
                "vram_total": str(16 * 1024 ** 3),
                "label": "AMD Radeon RX 7900 XT",
            }
        ],
    })
    monkeypatch.setenv("OPSIS_HARDWARE_FIXTURE", str(fixture16))
    assert resolve_selection()["profile"] == "amd-rocm-16g"

    fixture24 = tmp_path / "amd24.json"
    fixture24.write_text(json.dumps({
        "rocm_smi": "GPU[0] : Card series: AMD Radeon RX 7900 XTX\nGPU[0] : VRAM Total Memory (B): 25753026560\n",
    }), encoding="utf-8")
    monkeypatch.setenv("OPSIS_HARDWARE_FIXTURE", str(fixture24))
    selection = resolve_selection()
    assert selection["profile"] == "amd-rocm-24g"
    assert selection["backend"] == "rocm"
    assert selection["device_env"]["HIP_VISIBLE_DEVICES"] == "0"


def test_cpu_orchestrator_fallback(tmp_path: Path, monkeypatch) -> None:
    fixture = _write_fixture(tmp_path, {
        "drm": [
            {"card": "card0", "vendor": "0x8086", "device": "0x46a8", "label": "Intel integrated GPU"},
        ],
    })
    monkeypatch.setenv("OPSIS_HARDWARE_FIXTURE", str(fixture))
    selection = resolve_selection()
    assert selection["profile"] == "cpu-orchestrator"
    assert selection["backend"] == "cpu"
    assert selection["install_torch"] is False
    assert selection["gpu_index"] is None


def test_config_save_load_and_env(tmp_path: Path, monkeypatch) -> None:
    fixture = _write_fixture(tmp_path, {
        "nvidia_smi": "0, NVIDIA GeForce RTX 3090, 24576\n",
    })
    monkeypatch.setenv("OPSIS_HARDWARE_FIXTURE", str(fixture))
    config = tmp_path / "cfg" / "config.json"
    monkeypatch.setenv("OPSIS_CONFIG", str(config))
    selection = resolve_selection(profile="nvidia-24g", gpu=0)
    saved = save_config(selection)
    assert saved == config
    loaded = load_config()
    assert loaded is not None
    assert loaded["profile"] == "nvidia-24g"
    assert loaded["gpu_index"] == 0
    assert loaded["backend"] == "cuda"
    assert loaded["device_env"]["CUDA_VISIBLE_DEVICES"] == "0"

    xdg = tmp_path / "xdg"
    monkeypatch.delenv("OPSIS_CONFIG", raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg))
    from opsis.hardware import config_path
    assert config_path() == xdg / "opsis" / "config.json"

    monkeypatch.setenv("OPSIS_CONFIG", str(config))
    monkeypatch.setenv("OPSIS_PROFILE", "cpu-orchestrator")
    env_sel = resolve_selection()
    assert env_sel["profile"] == "cpu-orchestrator"
    assert env_sel["source"] == "env"


def test_cli_profiles_and_doctor_json(tmp_path: Path, monkeypatch, capsys) -> None:
    fixture = _write_fixture(tmp_path, {
        "nvidia_smi": "0, NVIDIA GeForce RTX 3060, 12288\n1, NVIDIA GeForce RTX 4090, 24564\n",
    })
    monkeypatch.setenv("OPSIS_HARDWARE_FIXTURE", str(fixture))
    monkeypatch.setenv("OPSIS_CONFIG", str(tmp_path / "missing-config.json"))
    monkeypatch.delenv("OPSIS_PROFILE", raising=False)
    monkeypatch.delenv("OPSIS_GPU", raising=False)

    code = main(["profiles", "--json"])
    assert code == 0
    report = json.loads(capsys.readouterr().out)
    names = [p["name"] for p in report["profiles"]]
    assert names == [
        "nvidia-24g",
        "nvidia-16g",
        "nvidia-12g",
        "amd-rocm-24g",
        "amd-rocm-16g",
        "bc250-16g",
        "cpu-orchestrator",
    ]
    assert report["selected"]["profile"] == "nvidia-24g"
    assert len(report["gpus"]) == 2

    code = main(["profiles", "--json", "--gpu", "0"])
    assert code == 0
    overridden = json.loads(capsys.readouterr().out)
    assert overridden["selected"]["profile"] == "nvidia-12g"
    assert overridden["selected"]["gpu_index"] == 0

    code = main(["doctor", "--json", "--profile", "nvidia-24g", "--gpu", "1"])
    doctor = json.loads(capsys.readouterr().out)
    assert doctor["profile"] == "nvidia-24g"
    assert doctor["gpu_index"] == 1
    assert doctor["checks"]["hardware"]["device_env"]["CUDA_VISIBLE_DEVICES"] == "1"
    assert code in (0, 1)


def test_bootstrap_syntax_and_list_profiles(tmp_path: Path, monkeypatch) -> None:
    syntax = subprocess.run(["bash", "-n", str(ROOT / "bootstrap.sh")], capture_output=True, text=True)
    assert syntax.returncode == 0, syntax.stderr
    fixture = _write_fixture(tmp_path, {
        "nvidia_smi": "0, NVIDIA GeForce RTX 3090, 24576\n",
    })
    env = os.environ.copy()
    env["OPSIS_HARDWARE_FIXTURE"] = str(fixture)
    env["OPSIS_CONFIG"] = str(tmp_path / "bootstrap-config.json")
    proc = subprocess.run(
        ["bash", str(ROOT / "bootstrap.sh"), "--list-profiles"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        env=env,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "nvidia-24g" in proc.stdout
    assert "bc250-16g" in proc.stdout
    assert "cpu-orchestrator" in proc.stdout
    assert "RTX 3090" in proc.stdout
    assert not (tmp_path / "bootstrap-config.json").exists()

    dry = subprocess.run(
        ["bash", str(ROOT / "bootstrap.sh"), "--dry-run", "--skip-models", "--gpu", "0"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        env=env,
    )
    assert dry.returncode == 0, dry.stdout + dry.stderr
    assert "nvidia-24g" in dry.stdout
    assert "dry-run complete" in dry.stdout
    assert not (tmp_path / "bootstrap-config.json").exists()
