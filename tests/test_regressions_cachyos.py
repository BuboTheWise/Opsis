"""Regressions: lspci misclassification, WanGP discovery from another directory, bootstrap Python."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from opsis.backends import WanGPCliBackend, find_wangp
from opsis.hardware import detect_gpus, lspci_display_devices, resolve_selection

ROOT = Path(__file__).resolve().parent.parent

# Realistic `lspci -nn` from a desktop with one RTX 3090 and no AMD GPU.
DESKTOP_LSPCI = """\n00:00.0 Host bridge [0600]: Intel Corporation 8th/9th Gen Core 8-core Desktop Processor Host Bridge/DRAM Registers [Coffee Lake S] [8086:3e30] (rev 0a)
00:01.0 PCI bridge [0604]: Intel Corporation 6th-10th Gen Core Processor PCIe Controller (x16) [8086:1901] (rev 0a)
00:08.0 System peripheral [0880]: Intel Corporation Xeon E3-1200 v5/v6 / E3-1500 v5 / 6th/7th/8th Gen Core Processor Gaussian Mixture Model [8086:1911]
00:12.0 Signal processing controller [1180]: Intel Corporation 300/C240 Series Chipset Family Thermal Subsystem [8086:a379] (rev 10)
00:14.0 USB controller [0c03]: Intel Corporation 300/C240 Series Chipset Family USB 3.1 xHCI [8086:a36d] (rev 10)
00:14.2 RAM memory [0500]: Intel Corporation 300/C240 Series Chipset Family Shared SRAM [8086:a36f] (rev 10)
00:16.0 Communication controller [0780]: Intel Corporation 300/C240 Series Chipset Family HECI #1 [8086:a360] (rev 10)
00:17.0 RAID bus controller [0104]: Intel Corporation SATA Controller (RAID 0/1/5/10) In-box Compatible ID (Desktop RST) [8086:2822] (rev 10)
00:1b.0 PCI bridge [0604]: Intel Corporation 300/C240 Series Chipset Family PCIe Root Port #17 [8086:a340] (rev f0)
00:1b.2 PCI bridge [0604]: Intel Corporation 300/C240 Series Chipset Family PCIe Root Port #19 [8086:a342] (rev f0)
00:1d.0 PCI bridge [0604]: Intel Corporation 300/C240 Series Chipset Family PCIe Root Port #9 [8086:a330] (rev f0)
00:1f.0 ISA bridge [0601]: Intel Corporation Z390 Chipset LPC/eSPI Controller [8086:a305] (rev 10)
00:1f.3 Audio device [0403]: Intel Corporation 300/C240 Series Chipset Family HD Audio [8086:a348] (rev 10)
00:1f.4 SMBus [0c05]: Intel Corporation 300/C240 Series Chipset Family SMBus [8086:a323] (rev 10)
00:1f.5 Serial bus controller [0c80]: Intel Corporation 300/C240 Series Chipset Family SPI (Flash) Controller [8086:a324] (rev 10)
00:1f.6 Ethernet controller [0200]: Intel Corporation Ethernet Connection (7) I219-V [8086:15bc] (rev 10)
01:00.0 VGA compatible controller [0300]: NVIDIA Corporation GA102 [GeForce RTX 3090] [10de:2204] (rev a1)
01:00.1 Audio device [0403]: NVIDIA Corporation GA102 High Definition Audio Controller [10de:1aef] (rev a1)
03:00.0 Network controller [0280]: Intel Corporation Wi-Fi 7(802.11be) AX1775*/AX1790*/BE20*/BE401/BE1750* 2x2 [8086:272b] (rev 1a)
04:00.0 Non-Volatile memory controller [0108]: Samsung Electronics Co Ltd NVMe SSD Controller PM9C1a (DRAM-less) [144d:a80d]
"""

BC250_LSPCI = """\n00:00.0 Host bridge [0600]: Advanced Micro Devices, Inc. [AMD] Device [1022:1630]
00:01.1 PCI bridge [0604]: Advanced Micro Devices, Inc. [AMD] Device [1022:1633]
01:00.0 VGA compatible controller [0300]: Advanced Micro Devices, Inc. [AMD/ATI] Cyan Skillfish [1002:13fe] (rev 83)
01:00.1 Audio device [0403]: Advanced Micro Devices, Inc. [AMD/ATI] Device [1002:13e1]
02:00.0 Ethernet controller [0200]: Realtek Semiconductor Co., Ltd. RTL8111/8168/8411 [10ec:8168]
"""


def _fixture(tmp_path: Path, doc: dict, name: str = "hardware.json") -> Path:
    path = tmp_path / name
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def test_lspci_parser_keeps_only_display_devices() -> None:
    rows = lspci_display_devices(DESKTOP_LSPCI)
    assert len(rows) == 1
    assert rows[0]["vendor"] == "nvidia"
    assert rows[0]["device"] == "0x2204"
    amd = lspci_display_devices(BC250_LSPCI)
    assert [r["vendor"] for r in amd] == ["amd"]
    assert amd[0]["device"] == "0x13fe"


def test_single_rtx_3090_with_full_lspci_is_one_gpu(tmp_path: Path, monkeypatch) -> None:
    fixture = _fixture(tmp_path, {
        "nvidia_smi": "0, NVIDIA GeForce RTX 3090, 24576\n",
        "lspci": DESKTOP_LSPCI,
    })
    monkeypatch.setenv("OPSIS_HARDWARE_FIXTURE", str(fixture))
    monkeypatch.setenv("OPSIS_CONFIG", str(tmp_path / "missing-config.json"))
    monkeypatch.delenv("OPSIS_PROFILE", raising=False)
    monkeypatch.delenv("OPSIS_GPU", raising=False)
    gpus = detect_gpus()
    assert len(gpus) == 1
    assert gpus[0]["name"] == "NVIDIA GeForce RTX 3090"
    assert gpus[0]["vendor"] == "nvidia"
    assert gpus[0]["profile"] == "nvidia-24g"
    assert not [g for g in gpus if g["vendor"] == "amd"]
    selection = resolve_selection()
    assert selection["profile"] == "nvidia-24g"
    assert selection["multiple_gpus"] is False
    assert selection["override_hint"] is None


def test_lspci_only_desktop_does_not_invent_amd_gpus(tmp_path: Path, monkeypatch) -> None:
    fixture = _fixture(tmp_path, {"lspci": DESKTOP_LSPCI})
    monkeypatch.setenv("OPSIS_HARDWARE_FIXTURE", str(fixture))
    gpus = detect_gpus()
    assert not [g for g in gpus if g["vendor"] == "amd"]
    assert len([g for g in gpus if g["vendor"] == "nvidia"]) == 1


def test_bc250_from_lspci_display_controller(tmp_path: Path, monkeypatch) -> None:
    lspci = BC250_LSPCI.replace("VGA compatible controller [0300]", "Display controller [0380]")
    fixture = _fixture(tmp_path, {
        "lspci": lspci,
        "meminfo": "MemTotal:       15728640 kB\n",
    })
    monkeypatch.setenv("OPSIS_HARDWARE_FIXTURE", str(fixture))
    monkeypatch.setenv("OPSIS_CONFIG", str(tmp_path / "missing-config.json"))
    monkeypatch.delenv("OPSIS_PROFILE", raising=False)
    monkeypatch.delenv("OPSIS_GPU", raising=False)
    gpus = detect_gpus()
    assert len(gpus) == 1
    assert gpus[0]["kind"] == "bc250"
    assert gpus[0]["vendor"] == "amd"
    assert resolve_selection()["profile"] == "bc250-16g"


def test_bc250_vga_lspci_still_detected(tmp_path: Path, monkeypatch) -> None:
    fixture = _fixture(tmp_path, {"lspci": BC250_LSPCI, "meminfo": "MemTotal:       15728640 kB\n"})
    monkeypatch.setenv("OPSIS_HARDWARE_FIXTURE", str(fixture))
    gpus = detect_gpus()
    assert len(gpus) == 1
    assert resolve_selection()["profile"] == "bc250-16g"


def _isolate(tmp_path: Path, monkeypatch) -> Path:
    home = tmp_path / "home"
    home.mkdir()
    other = tmp_path / "other-project"
    other.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("OPSIS_CONFIG", str(home / ".config" / "opsis" / "config.json"))
    monkeypatch.delenv("OPSIS_WANGP_DIR", raising=False)
    monkeypatch.chdir(other)
    return other


def test_find_wangp_from_other_directory_via_repo_root(tmp_path: Path, monkeypatch) -> None:
    _isolate(tmp_path, monkeypatch)
    fake_repo = tmp_path / "Opsis"
    wgp = fake_repo / "engines" / "Wan2GP" / "wgp.py"
    wgp.parent.mkdir(parents=True)
    wgp.write_text("# stub\n", encoding="utf-8")
    import opsis.backends as backends

    monkeypatch.setattr(backends, "__file__", str(fake_repo / "src" / "opsis" / "backends.py"))
    found = find_wangp()
    assert found == wgp.resolve()
    backend = WanGPCliBackend()
    assert backend.wangp_dir.resolve() == wgp.parent.resolve()
    assert backend.python_exe == sys.executable


def test_find_wangp_from_config_install_dir(tmp_path: Path, monkeypatch) -> None:
    _isolate(tmp_path, monkeypatch)
    install = tmp_path / "elsewhere" / "Opsis"
    wgp = install / "engines" / "Wan2GP" / "wgp.py"
    wgp.parent.mkdir(parents=True)
    wgp.write_text("# stub\n", encoding="utf-8")
    cfg = Path(os.environ["OPSIS_CONFIG"])
    cfg.parent.mkdir(parents=True)
    cfg.write_text(json.dumps({"profile": "nvidia-24g", "install_dir": str(install), "wangp_dir": str(wgp.parent)}), encoding="utf-8")
    import opsis.backends as backends

    # Pretend the package lives in site-packages with no engines beside it.
    monkeypatch.setattr(backends, "__file__", str(tmp_path / "site" / "lib" / "opsis" / "backends.py"))
    assert find_wangp() == wgp.resolve()

    env_dir = tmp_path / "env-wangp"
    env_dir.mkdir()
    (env_dir / "wgp.py").write_text("# stub\n", encoding="utf-8")
    monkeypatch.setenv("OPSIS_WANGP_DIR", str(env_dir))
    assert find_wangp() == (env_dir / "wgp.py").resolve()


def test_wangp_cli_uses_absolute_paths_and_wangp_cwd(tmp_path: Path, monkeypatch) -> None:
    other = _isolate(tmp_path, monkeypatch)
    wangp = tmp_path / "Opsis" / "engines" / "Wan2GP"
    wangp.mkdir(parents=True)
    (wangp / "wgp.py").write_text("# stub\n", encoding="utf-8")
    seen: dict = {}

    class FakePopen:
        def __init__(self, cmd, **kwargs):
            seen["cmd"] = cmd
            seen["cwd"] = kwargs.get("cwd")
            seen["start_new_session"] = kwargs.get("start_new_session")
            out = Path(cmd[cmd.index("--output-dir") + 1])
            (out / "clip.mp4").write_bytes(b"\x00")
            self.returncode = 0
            self.pid = os.getpid()

        def communicate(self, timeout=None):
            return "", ""

        def wait(self, timeout=None):
            return 0

        def poll(self):
            return 0

    monkeypatch.setattr(subprocess, "Popen", FakePopen)
    backend = WanGPCliBackend(wangp_dir=wangp)
    out = Path("renders") / "shot.mp4"
    result = backend.render_shot({"id": "001", "prompt": "test"}, out, 1, {"shots": []})
    assert result.ok, result.detail
    assert seen["cmd"][0] == sys.executable
    assert Path(seen["cmd"][1]).is_absolute()
    assert Path(seen["cmd"][seen["cmd"].index("--process") + 1]).is_absolute()
    assert Path(seen["cmd"][seen["cmd"].index("--output-dir") + 1]).is_absolute()
    assert seen["start_new_session"] is True
    assert Path(seen["cwd"]) == wangp.resolve()
    assert (other / "renders" / "shot.mp4").exists()


def test_bootstrap_syntax_dry_run_and_list_profiles(tmp_path: Path) -> None:
    syntax = subprocess.run(["bash", "-n", str(ROOT / "bootstrap.sh")], capture_output=True, text=True)
    assert syntax.returncode == 0, syntax.stderr
    fixture = _fixture(tmp_path, {"nvidia_smi": "0, NVIDIA GeForce RTX 3090, 24576\n", "lspci": DESKTOP_LSPCI})
    env = os.environ.copy()
    env["OPSIS_HARDWARE_FIXTURE"] = str(fixture)
    env["OPSIS_CONFIG"] = str(tmp_path / "cfg.json")
    env.pop("OPSIS_PROFILE", None)
    env.pop("OPSIS_GPU", None)
    listed = subprocess.run(["bash", str(ROOT / "bootstrap.sh"), "--list-profiles"], cwd=ROOT, capture_output=True, text=True, env=env)
    assert listed.returncode == 0, listed.stdout + listed.stderr
    assert "amd-rocm-16g  ->" not in listed.stdout
    dry = subprocess.run(["bash", str(ROOT / "bootstrap.sh"), "--dry-run", "--skip-models"], cwd=ROOT, capture_output=True, text=True, env=env)
    assert dry.returncode == 0, dry.stdout + dry.stderr
    assert "dry-run complete" in dry.stdout
    assert "multiple GPUs detected" not in dry.stdout
    assert "venv" in dry.stdout
    assert not (tmp_path / "cfg.json").exists()
    text = (ROOT / "bootstrap.sh").read_text(encoding="utf-8")
    assert "huggingface_hub[cli]" not in text
    assert ".venv/bin/hf" in text
    assert "uv venv --python 3.11 --seed" in text
