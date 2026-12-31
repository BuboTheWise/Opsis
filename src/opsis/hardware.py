"""GPU detection and named hardware profiles for Opsis.

This module is the single source of truth for profile names, autodetection,
and the resolved device environment. bootstrap.sh calls it; the opsis CLI
uses the same resolver.

Detection never raises when a probe tool is missing. A machine with no
supported CUDA or ROCm GPU resolves to cpu-orchestrator.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from opsis.backends import is_real_backend

PROFILE_ORDER = (
    "nvidia-24g",
    "nvidia-16g",
    "nvidia-12g",
    "intel-xpu",  # Intel XPU added before AMD ROCm for priority ordering
    "amd-rocm-24g",
    "amd-rocm-16g",
    "bc250-16g",
    "cpu-orchestrator",
)

LEGACY_ALIASES = {
    "24gb-3090": "nvidia-24g",
    "16gb": "nvidia-16g",
    "plan-only": "plan-only",
}

BC250_DEVICE_IDS = {"0x13fe", "0x13f9", "0x13fa"}
AMD_VENDOR = "0x1002"
INTEL_VENDOR = "0x8086"

CUDA_TORCH_INDEX = "https://download.pytorch.org/whl/cu128"
ROCM_TORCH_INDEX = "https://download.pytorch.org/whl/rocm6.2"

PROFILES: dict[str, dict[str, Any]] = {
    "nvidia-24g": {
        "name": "nvidia-24g",
        "backend": "cuda",
        "summary": "NVIDIA with at least 22 GB VRAM, such as an RTX 3090 or 4090.",
        "models": "Wan 2.2 14B FP8, image-to-video, and S2V",
        "torch": "cuda",
        "torch_index": CUDA_TORCH_INDEX,
        "install_torch": True,
        "install_wangp": True,
        "prefetch_models": True,
        "mmgp": "3/4",
        "offload": "light",
        "resolution": "832x480",
        "strict_ollama_handoff": False,
        "env": {"OPSIS_HARDWARE_PROFILE": "nvidia-24g", "OPSIS_WANGP_MMGP": "3"},
    },
    "nvidia-16g": {
        "name": "nvidia-16g",
        "backend": "cuda",
        "summary": "NVIDIA with 14-21 GB VRAM.",
        "models": "Wan 2.2 14B quantized or TI2V-5B, heavier MMGP offload",
        "torch": "cuda",
        "torch_index": CUDA_TORCH_INDEX,
        "install_torch": True,
        "install_wangp": True,
        "prefetch_models": True,
        "mmgp": "4",
        "offload": "heavy",
        "resolution": "832x480",
        "strict_ollama_handoff": False,
        "env": {"OPSIS_HARDWARE_PROFILE": "nvidia-16g", "OPSIS_WANGP_MMGP": "4"},
    },
    "nvidia-12g": {
        "name": "nvidia-12g",
        "backend": "cuda",
        "summary": "NVIDIA with 8-13 GB VRAM.",
        "models": "Wan 2.2 TI2V-5B with aggressive offload",
        "torch": "cuda",
        "torch_index": CUDA_TORCH_INDEX,
        "install_torch": True,
        "install_wangp": True,
        "prefetch_models": True,
        "mmgp": "5",
        "offload": "aggressive",
        "resolution": "832x480",
        "strict_ollama_handoff": False,
        "env": {"OPSIS_HARDWARE_PROFILE": "nvidia-12g", "OPSIS_WANGP_MMGP": "5"},
    },
    "amd-rocm-24g": {
        "name": "amd-rocm-24g",
        "backend": "rocm",
        "summary": "Discrete AMD ROCm GPU with at least 20 GB VRAM.",
        "models": "Wan 2.2 14B or 5B",
        "torch": "rocm",
        "torch_index": ROCM_TORCH_INDEX,
        "install_torch": True,
        "install_wangp": True,
        "prefetch_models": True,
        "mmgp": "3/4",
        "offload": "light",
        "resolution": "832x480",
        "strict_ollama_handoff": False,
        "env": {"OPSIS_HARDWARE_PROFILE": "amd-rocm-24g", "OPSIS_WANGP_MMGP": "3"},
    },
    "amd-rocm-16g": {
        "name": "amd-rocm-16g",
        "backend": "rocm",
        "summary": "Discrete AMD ROCm GPU with 12-19 GB VRAM.",
        "models": "Wan 2.2 TI2V-5B or offloaded 14B",
        "torch": "rocm",
        "torch_index": ROCM_TORCH_INDEX,
        "install_torch": True,
        "install_wangp": True,
        "prefetch_models": True,
        "mmgp": "4",
        "offload": "heavy",
        "resolution": "832x480",
        "strict_ollama_handoff": False,
        "env": {"OPSIS_HARDWARE_PROFILE": "amd-rocm-16g", "OPSIS_WANGP_MMGP": "4"},
    },
    "bc250-16g": {
        "name": "bc250-16g",
        "backend": "rocm",
        "summary": "AMD BC-250 / Cyan Skillfish gfx1013 with 16 GB unified memory.",
        "models": "Wan 2.2 TI2V-5B at 480p-704p with a low-VRAM WanGP profile",
        "torch": "rocm",
        "torch_index": ROCM_TORCH_INDEX,
        "install_torch": True,
        "install_wangp": True,
        "prefetch_models": True,
        "mmgp": "low-vram",
        "offload": "conservative",
        "resolution": "832x480",
        "memory_budget_gb": 12,
        "strict_ollama_handoff": True,
        "env": {
            "OPSIS_HARDWARE_PROFILE": "bc250-16g",
            "OPSIS_BC250": "1",
            "PYTORCH_ROCM_ARCH": "gfx1013",
            "HSA_OVERRIDE_GFX_VERSION": "10.1.3",
            "OPSIS_WANGP_MMGP": "low-vram",
            "OPSIS_MEMORY_BUDGET_GB": "12",
        },
    },
    "intel-xpu": {
        "name": "intel-xpu",
        "backend": "xpu",
        "summary": "Intel Arc/Xe GPUs (Xe architecture) with Vulkan and Level Zero.",
        "models": "PyTorch XPU + stable-diffusion.cpp (sd-cli)",
        "torch": "xpu",
        "torch_index": "https://download.pytorch.org/whl/xpu",
        "install_torch": True,
        "install_wangp": False,  # Intel uses vllm.cpp engine
        "prefetch_models": True,
        "mmgp": None,
        "offload": True,
        "resolution": "832x480",
        "strict_ollama_handoff": False,
        "vulkan": True,
        "env": {
            "OPSIS_HARDWARE_PROFILE": "intel-xpu",
            "OPSIS_XPU": "1",
            "PYTORCH_XPU": "1",
            "VISIBLE_DEVICES_PATTERN": "*",
        },
    },
    "cpu-orchestrator": {
        "name": "cpu-orchestrator",
        "backend": "cpu",
        "summary": "No supported CUDA or ROCm GPU. Storyboard, QA, assemble, and remote handoff.",
        "models": "No local WanGP weights and no CUDA or ROCm PyTorch wheels",
        "torch": "skip",
        "torch_index": None,
        "install_torch": False,
        "install_wangp": False,
        "prefetch_models": False,
        "mmgp": None,
        "offload": None,
        "resolution": "832x480",
        "strict_ollama_handoff": False,
        "env": {"OPSIS_HARDWARE_PROFILE": "cpu-orchestrator"},
    },
}


class HardwareError(ValueError):
    """Invalid profile or GPU override."""


def canonical_profile(name: str | None) -> str | None:
    if name is None:
        return None
    key = name.strip()
    if not key or key == "auto":
        return None
    if key in PROFILES or key == "plan-only":
        return key
    if key in LEGACY_ALIASES:
        return LEGACY_ALIASES[key]
    raise HardwareError(
        "unknown profile: "
        + name
        + ". Known profiles: "
        + ", ".join(PROFILE_ORDER)
        + ", plus aliases 24gb-3090, 16gb, and plan-only."
    )


def config_path() -> Path:
    override = os.environ.get("OPSIS_CONFIG")
    if override:
        return Path(override)
    xdg = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg) if xdg else Path.home() / ".config"
    return base / "opsis" / "config.json"


def load_config(path: Path | None = None) -> dict[str, Any] | None:
    target = path or config_path()
    try:
        doc = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return doc if isinstance(doc, dict) else None


def save_config(selection: dict[str, Any], path: Path | None = None) -> Path:
    target = path or config_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": "opsis-config/1",
        "profile": selection.get("profile"),
        "gpu_index": selection.get("gpu_index"),
        "backend": selection.get("backend"),
        "device_env": selection.get("device_env") or {},
        "render_backend": selection.get("render_backend"),  # preserve across saves
    }
    # Keep install locations recorded by bootstrap.sh across config rewrites.
    previous = load_config(target) or {}
    for key in ("install_dir", "wangp_dir"):
        value = selection.get(key) or previous.get(key)
        if value:
            payload[key] = str(value)
    if isinstance(previous.get("qa"), dict):
        payload["qa"] = previous["qa"]
    target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return target


def _which(name: str) -> str | None:
    return shutil.which(name)


def _run(cmd: list[str], timeout: float = 12.0) -> str:
    if not cmd or not _which(cmd[0]):
        return ""
    try:
        proc = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return proc.stdout or ""


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="ignore").strip()
    except OSError:
        return ""


def _norm_hex(value: str) -> str:
    text = value.strip().lower()
    if not text:
        return ""
    if not text.startswith("0x"):
        text = "0x" + text
    return text


def _mib_to_gb(value: float) -> float:
    return round(value / 1024.0, 1)


def _bytes_to_gb(value: float) -> float:
    return round(value / (1024.0 ** 3), 1)


def memtotal_gb(meminfo_text: str) -> float | None:
    for line in meminfo_text.splitlines():
        if line.startswith("MemTotal:"):
            parts = line.split()
            if len(parts) >= 2:
                try:
                    return round(int(parts[1]) / (1024.0 * 1024.0), 1)
                except ValueError:
                    return None
    return None


def _looks_bc250(*parts: str) -> bool:
    blob = " ".join(p for p in parts if p).lower()
    return (
        "gfx1013" in blob
        or "bc-250" in blob
        or "bc250" in blob
        or "cyan skillfish" in blob
        or "cyan-skillfish" in blob
    )


def load_fixture(path: str | Path | None = None) -> dict[str, Any] | None:
    fixture = path or os.environ.get("OPSIS_HARDWARE_FIXTURE")
    if not fixture:
        return None
    try:
        doc = json.loads(Path(fixture).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return doc if isinstance(doc, dict) else None


def _probe_bundle(fixture: dict[str, Any] | None = None) -> dict[str, Any]:
    if fixture is None:
        fixture = load_fixture()
    if fixture is not None:
        return {
            "nvidia_smi": str(fixture.get("nvidia_smi") or ""),
            "rocminfo": str(fixture.get("rocminfo") or ""),
            "rocm_smi": str(fixture.get("rocm_smi") or ""),
            "lspci": str(fixture.get("lspci") or ""),
            "meminfo": str(fixture.get("meminfo") or ""),
            "drm": list(fixture.get("drm") or []),
        }

    drm: list[dict[str, str]] = []
    drm_root = Path("/sys/class/drm")
    if drm_root.is_dir():
        for card in sorted(drm_root.glob("card*")):
            if not re.fullmatch(r"card\d+", card.name):
                continue
            device = card / "device"
            drm.append({
                "card": card.name,
                "vendor": _read_text(device / "vendor"),
                "device": _read_text(device / "device"),
                "vram_total": _read_text(device / "mem_info_vram_total"),
                "gtt_total": _read_text(device / "mem_info_gtt_total"),
                "uevent": _read_text(device / "uevent"),
                "label": _read_text(device / "label"),
            })
    return {
        "nvidia_smi": _run([
            "nvidia-smi",
            "--query-gpu=index,name,memory.total",
            "--format=csv,noheader,nounits",
        ]),
        "rocminfo": _run(["rocminfo"]),
        "rocm_smi": _run(["rocm-smi"]),
        "lspci": _run(["lspci", "-nn"]),
        "meminfo": _read_text(Path("/proc/meminfo")),
        "drm": drm,
    }


def _parse_nvidia(text: str) -> list[dict[str, Any]]:
    gpus: list[dict[str, Any]] = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.lower().startswith("index"):
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            index = int(parts[0])
        except ValueError:
            continue
        try:
            mem_mib = float(parts[2].split()[0])
        except ValueError:
            mem_mib = 0.0
        gpus.append({
            "vendor_index": index,
            "name": parts[1],
            "vendor": "nvidia",
            "memory_gb": _mib_to_gb(mem_mib),
            "backend": "cuda",
            "kind": "discrete",
            "supported": True,
            "pci_id": None,
            "gfx": None,
            "source": "nvidia-smi",
        })
    return gpus


def _parse_int(value: str) -> int | None:
    text = str(value).strip()
    if not text:
        return None
    try:
        return int(text, 0)
    except ValueError:
        try:
            return int(float(text))
        except ValueError:
            return None


def _drm_cards(drm: list[dict[str, Any]], meminfo: str, rocminfo: str, lspci: str) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    unified = memtotal_gb(meminfo)
    amd_cards = []
    for card in drm:
        vendor = _norm_hex(str(card.get("vendor") or ""))
        if vendor in {AMD_VENDOR, INTEL_VENDOR}:
            amd_cards.append(card)
    amd_count = sum(1 for c in drm if _norm_hex(str(c.get("vendor") or "")) == AMD_VENDOR)
    global_bc250 = _looks_bc250(rocminfo, lspci)
    amd_local = 0
    for card in drm:
        vendor = _norm_hex(str(card.get("vendor") or ""))
        device = _norm_hex(str(card.get("device") or ""))
        local_text = " ".join([
            str(card.get("uevent") or ""),
            str(card.get("label") or ""),
        ])
        if vendor == INTEL_VENDOR:
            found.append({
                "vendor_index": None,
                "name": str(card.get("label") or "") or "Intel integrated GPU",
                "vendor": "intel",
                "memory_gb": 0.0,
                "backend": "none",
                "kind": "igpu",
                "supported": False,
                "pci_id": device or None,
                "gfx": None,
                "source": "sysfs",
            })
            continue
        if vendor != AMD_VENDOR:
            continue
        vram_bytes = _parse_int(str(card.get("vram_total") or "")) or 0
        gtt_bytes = _parse_int(str(card.get("gtt_total") or "")) or 0
        vram_gb = _bytes_to_gb(vram_bytes) if vram_bytes else 0.0
        bc250 = device in BC250_DEVICE_IDS or _looks_bc250(local_text)
        if not bc250 and global_bc250 and amd_count == 1:
            bc250 = True
        if bc250:
            if unified and unified >= 8:
                memory_gb = unified
            elif gtt_bytes > vram_bytes:
                memory_gb = _bytes_to_gb(gtt_bytes)
            else:
                memory_gb = 16.0
            found.append({
                "vendor_index": amd_local,
                "name": "AMD BC-250 Cyan Skillfish",
                "vendor": "amd",
                "memory_gb": round(float(memory_gb), 1),
                "backend": "rocm",
                "kind": "bc250",
                "supported": True,
                "pci_id": device or None,
                "gfx": "gfx1013",
                "source": "sysfs",
            })
        else:
            memory_gb = vram_gb
            found.append({
                "vendor_index": amd_local,
                "name": str(card.get("label") or "") or ("AMD GPU " + (device or "")).strip(),
                "vendor": "amd",
                "memory_gb": round(float(memory_gb), 1),
                "backend": "rocm",
                "kind": "discrete",
                "supported": True,
                "pci_id": device or None,
                "gfx": None,
                "source": "sysfs",
            })
        amd_local += 1
    return found


def _rocminfo_agents(text: str) -> list[dict[str, str]]:
    agents: list[dict[str, str]] = []
    current: dict[str, str] | None = None
    for raw in text.splitlines():
        line = raw.strip()
        if line.lower().startswith("agent "):
            if current and (current.get("name") or current.get("marketing")):
                agents.append(current)
            current = {"name": "", "marketing": ""}
            continue
        if current is None:
            continue
        low = line.lower()
        if low.startswith("name:"):
            current["name"] = line.split(":", 1)[1].strip()
        elif low.startswith("marketing name:"):
            current["marketing"] = line.split(":", 1)[1].strip()
    if current and (current.get("name") or current.get("marketing")):
        agents.append(current)
    return agents


def _rocm_smi_gpus(text: str) -> list[dict[str, Any]]:
    gpus: dict[int, dict[str, Any]] = {}
    for line in text.splitlines():
        match = re.search(r"GPU\[(\d+)\]", line)
        if not match:
            # also accept "GPU 0" style
            match = re.search(r"\bGPU\s+(\d+)\b", line)
        if not match:
            continue
        idx = int(match.group(1))
        slot = gpus.setdefault(idx, {"vendor_index": idx, "name": "", "memory_gb": 0.0})
        lower = line.lower()
        if any(token in lower for token in ("card series", "card model", "device name", "card vendor")):
            slot["name"] = line.split(":", 1)[-1].strip() or slot["name"]
        mem = re.search(r"vram total memory \(b\)\s*:\s*(\d+)", lower)
        if mem:
            slot["memory_gb"] = _bytes_to_gb(float(mem.group(1)))
        mem_mib = re.search(r"vram total memory \(mib\)\s*:\s*(\d+)", lower)
        if mem_mib:
            slot["memory_gb"] = _mib_to_gb(float(mem_mib.group(1)))
    return [gpus[k] for k in sorted(gpus)]


_LSPCI_DISPLAY_CLASS = re.compile(r"\[(0300|0302|0380)\]")
_LSPCI_DISPLAY_NAME = re.compile(r"vga compatible controller|3d controller|display controller", re.IGNORECASE)
_LSPCI_IDS = re.compile(r"\[([0-9a-fA-F]{4}):([0-9a-fA-F]{4})\]")
_PCI_VENDORS = {"1002": "amd", "10de": "nvidia", "8086": "intel"}


def lspci_display_devices(text: str) -> list[dict[str, str]]:
    """Return only real display/GPU lines from `lspci -nn` output.

    Every other PCI function (host bridges, USB, audio, Ethernet, Wi-Fi,
    NVMe, SMBus, ...) is rejected. The vendor comes from the PCI vendor ID
    ([1002: AMD, [10de: NVIDIA, [8086: Intel); a line with no known vendor
    ID is never assumed to be AMD.
    """
    rows: list[dict[str, str]] = []
    for line in text.splitlines():
        if not (_LSPCI_DISPLAY_CLASS.search(line) or _LSPCI_DISPLAY_NAME.search(line)):
            continue
        ids = _LSPCI_IDS.findall(line)
        vendor_id = ""
        device_id = ""
        vendor = ""
        for vid, did in ids:
            if vid.lower() in _PCI_VENDORS:
                vendor_id = vid.lower()
                device_id = did.lower()
                vendor = _PCI_VENDORS[vendor_id]
                break
        if not vendor:
            # No numeric vendor ID: fall back to an explicit vendor name on a display line only.
            if ids:
                continue
            low = line.lower()
            if re.search(r"\b(amd|ati)\b|advanced micro devices|cyan skillfish|bc-250", low):
                vendor = "amd"
            elif "nvidia" in low:
                vendor = "nvidia"
            elif "intel" in low:
                vendor = "intel"
            else:
                continue
        rows.append({
            "line": line.strip(),
            "vendor": vendor,
            "vendor_id": vendor_id,
            "device": ("0x" + device_id) if device_id else "",
        })
    return rows


def _lspci_amd(text: str) -> list[dict[str, str]]:
    return [
        {"line": row["line"], "device": row["device"]}
        for row in lspci_display_devices(text)
        if row["vendor"] == "amd"
    ]


def detect_gpus(fixture: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    probes = _probe_bundle(fixture)
    gpus: list[dict[str, Any]] = []
    nvidia = _parse_nvidia(str(probes.get("nvidia_smi") or ""))
    if not nvidia:
        # nvidia-smi missing or empty: fall back to NVIDIA display controllers from lspci.
        for i, row in enumerate(r for r in lspci_display_devices(str(probes.get("lspci") or "")) if r["vendor"] == "nvidia"):
            nvidia.append({
                "vendor_index": i,
                "name": row["line"],
                "vendor": "nvidia",
                "memory_gb": 0.0,
                "backend": "cuda",
                "kind": "discrete",
                "supported": False,
                "pci_id": row.get("device") or None,
                "gfx": None,
                "source": "lspci",
            })
    gpus.extend(nvidia)

    rocminfo = str(probes.get("rocminfo") or "")
    rocm_smi = str(probes.get("rocm_smi") or "")
    lspci = str(probes.get("lspci") or "")
    meminfo = str(probes.get("meminfo") or "")
    unified = memtotal_gb(meminfo)

    cards = _drm_cards(list(probes.get("drm") or []), meminfo, rocminfo, lspci)
    amd = [g for g in cards if g["vendor"] == "amd"]
    intel = [g for g in cards if g["vendor"] == "intel"]

    if not amd:
        agents = _rocminfo_agents(rocminfo)
        smi = _rocm_smi_gpus(rocm_smi)
        pci = _lspci_amd(lspci)
        blob = "\n".join([rocminfo, rocm_smi, lspci])
        bc250_signal = _looks_bc250(blob) or any(row.get("device") in BC250_DEVICE_IDS for row in pci)
        if bc250_signal:
            memory_gb = unified if unified and unified >= 8 else 16.0
            pci_id = next((row.get("device") for row in pci if row.get("device") in BC250_DEVICE_IDS), None)
            amd.append({
                "vendor_index": 0,
                "name": "AMD BC-250 Cyan Skillfish",
                "vendor": "amd",
                "memory_gb": round(float(memory_gb), 1),
                "backend": "rocm",
                "kind": "bc250",
                "supported": True,
                "pci_id": pci_id,
                "gfx": "gfx1013",
                "source": "rocminfo" if "gfx1013" in rocminfo.lower() else "lspci",
            })
        elif smi:
            for item in smi:
                amd.append({
                    "vendor_index": int(item["vendor_index"]),
                    "name": item.get("name") or "AMD ROCm GPU",
                    "vendor": "amd",
                    "memory_gb": float(item.get("memory_gb") or 0.0),
                    "backend": "rocm",
                    "kind": "discrete",
                    "supported": True,
                    "pci_id": None,
                    "gfx": None,
                    "source": "rocm-smi",
                })
        else:
            gpu_agents = [a for a in agents if str(a.get("name") or "").lower().startswith("gfx")]
            if gpu_agents:
                for i, agent in enumerate(gpu_agents):
                    amd.append({
                        "vendor_index": i,
                        "name": agent.get("marketing") or agent.get("name") or "AMD ROCm GPU",
                        "vendor": "amd",
                        "memory_gb": 0.0,
                        "backend": "rocm",
                        "kind": "discrete",
                        "supported": True,
                        "pci_id": None,
                        "gfx": agent.get("name"),
                        "source": "rocminfo",
                    })
            else:
                for i, row in enumerate(pci):
                    amd.append({
                        "vendor_index": i,
                        "name": row.get("line") or "AMD GPU",
                        "vendor": "amd",
                        "memory_gb": 0.0,
                        "backend": "rocm",
                        "kind": "discrete",
                        "supported": True,
                        "pci_id": row.get("device") or None,
                        "gfx": None,
                        "source": "lspci",
                    })

    gpus.extend(amd)
    gpus.extend(intel)
    for i, gpu in enumerate(gpus):
        gpu["index"] = i
        gpu["profile"] = profile_for_gpu(gpu)
        if gpu["profile"] is None:
            gpu["supported"] = False
    return gpus


def profile_for_gpu(gpu: dict[str, Any]) -> str | None:
    if gpu.get("kind") == "bc250":
        return "bc250-16g"
    vendor = gpu.get("vendor")
    mem = float(gpu.get("memory_gb") or 0.0)
    
    # Intel XPU detection (Xe architecture, Intel GPU)
    if vendor == "intel":
        # Check for Xe/LiveLabs devices and return intel-xpu profile
        if gpu.get("backend") == "xpu" or gpu.get("vulkan") is True:
            if any(token in str(gpu.get("name", "")).lower() for token in ("arc", "xe", "live labs")):
                return "intel-xpu"
            # Intel GPU detected with Vulkan driver
            return "intel-xpu"
        return None
    
    if vendor == "nvidia":
        if mem >= 22:
            return "nvidia-24g"
        if mem >= 14:
            return "nvidia-16g"
        if mem >= 8:
            return "nvidia-12g"
        return None
    if vendor == "amd" and gpu.get("kind") == "discrete":
        if mem >= 20:
            return "amd-rocm-24g"
        if mem >= 12:
            return "amd-rocm-16g"
        if mem <= 0:
            # Detected, but VRAM size was not readable. Use the smaller ROCm profile.
            return "amd-rocm-16g"
        if mem >= 8:
            return "amd-rocm-16g"
        return None
    return None


def device_env_for(profile: str, gpu: dict[str, Any] | None) -> dict[str, str]:
    spec = PROFILES.get(profile) or PROFILES["cpu-orchestrator"]
    env = {str(k): str(v) for k, v in (spec.get("env") or {}).items()}
    if gpu is None or profile == "cpu-orchestrator":
        return env
    vendor_index = gpu.get("vendor_index")
    if vendor_index is None:
        vendor_index = gpu.get("index", 0)
    idx = str(int(vendor_index))
    # Intel XPU device environment
    if profile == "intel-xpu":
        env["XPU_VISIBLE_DEVICES"] = idx or "0"
    elif gpu.get("vendor") == "nvidia" or spec.get("backend") == "cuda":
        env["CUDA_VISIBLE_DEVICES"] = idx
    elif gpu.get("vendor") == "amd" or spec.get("backend") == "rocm":
        env["HIP_VISIBLE_DEVICES"] = idx
        env["ROCR_VISIBLE_DEVICES"] = idx
    return env


def _pick_auto(gpus: list[dict[str, Any]]) -> dict[str, Any] | None:
    candidates = [g for g in gpus if g.get("profile")]
    if not candidates:
        return None
    candidates.sort(key=lambda g: (-float(g.get("memory_gb") or 0.0), int(g.get("index") or 0)))
    return candidates[0]


def _find_gpu(gpus: list[dict[str, Any]], gpu_index: int) -> dict[str, Any]:
    for gpu in gpus:
        if int(gpu.get("index")) == int(gpu_index):
            return gpu
    raise HardwareError(
        "gpu index " + str(gpu_index) + " was not detected. Run opsis profiles to list GPUs."
    )


def _parse_gpu_index(value: str | int | None) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise HardwareError("gpu index must be an integer, got " + repr(value)) from exc


# ------------------------------------------------------------------
# AMD ROCm profile fallback utility
def _fallback_amd_rocm(gpus, target_vram=24):
    """Select an appropriate AMD ROCm profile when auto-detecting.
    
    Args:
        gpus: List of detected GPU dicts with at least 'memory_gb' key
        target_vram: Target VRAM in GB (defaults to 24 for high-end cards)
    
    Returns:
        Profile name like 'amd-rocm-24g' or 'amd-rocm-16g'
    """
    if not gpus:
        return "amd-rocm-16g"  # Default fallback
    
    max_vram = max(g.get("memory_gb") or 0 for g in gpus)
    
    if max_vram >= 24:
        return "amd-rocm-24g"
    elif max_vram >= 16:
        return "amd-rocm-16g"
    else:
        # Low VRAM, return 16G with warning
        return "amd-rocm-16g"


def resolve_selection(
    *,
    profile: str | None = None,
    gpu: str | int | None = None,
    use_env: bool = True,
    use_config: bool = False,
    backend: str | None = None,  # new parameter for --backend flag
    fixture: dict[str, Any] | None = None,
    amrocm: bool = False,  # --rocm flag: force AMD ROCm profile selection
    xpu: bool = False,  # --xpu flag: force Intel XPU profile selection
) -> dict[str, Any]:
    gpus = detect_gpus(fixture)
    requested_profile = canonical_profile(profile) if profile else None
    requested_gpu = _parse_gpu_index(gpu)
    source = "flag" if (profile or gpu not in (None, "")) else "auto"

    if use_env:
        if requested_profile is None and os.environ.get("OPSIS_PROFILE"):
            requested_profile = canonical_profile(os.environ.get("OPSIS_PROFILE"))
            if source == "auto":
                source = "env"
        if requested_gpu is None and os.environ.get("OPSIS_GPU") not in (None, ""):
            requested_gpu = _parse_gpu_index(os.environ.get("OPSIS_GPU"))
            if source == "auto":
                source = "env"

    if use_config and requested_profile is None and requested_gpu is None:
        saved = load_config()
        if saved and (saved.get("profile") or saved.get("gpu_index") is not None):
            if saved.get("profile"):
                try:
                    requested_profile = canonical_profile(str(saved.get("profile")))
                except HardwareError:
                    requested_profile = None
            if saved.get("gpu_index") is not None:
                try:
                    requested_gpu = int(saved["gpu_index"])
                except (TypeError, ValueError):
                    requested_gpu = None
            if requested_profile or requested_gpu is not None:
                source = "config"

    if requested_profile == "plan-only":
        requested_profile = None

    chosen: dict[str, Any] | None = None
    if requested_gpu is not None:
        try:
            chosen = _find_gpu(gpus, requested_gpu)
        except HardwareError:
            if source == "config":
                chosen = _pick_auto(gpus)
                requested_gpu = None
            else:
                raise
    elif requested_profile and requested_profile != "cpu-orchestrator":
        matches = [g for g in gpus if g.get("profile") == requested_profile]
        if not matches and str(requested_profile).startswith("nvidia"):
            matches = [g for g in gpus if g.get("vendor") == "nvidia"]
        if not matches and str(requested_profile).startswith("amd-rocm"):
            matches = [g for g in gpus if g.get("vendor") == "amd" and g.get("kind") == "discrete"]
        if not matches and requested_profile == "bc250-16g":
            matches = [g for g in gpus if g.get("kind") == "bc250"]
        if matches:
            matches.sort(key=lambda g: (-float(g.get("memory_gb") or 0.0), int(g.get("index") or 0)))
            chosen = matches[0]
        else:
            chosen = _pick_auto(gpus)
    else:
        chosen = _pick_auto(gpus)

    if requested_profile == "cpu-orchestrator":
        chosen_profile = "cpu-orchestrator"
        if requested_gpu is None:
            chosen = None
    elif xpu:  # --xpu flag: force Intel XPU profile
        if not requested_profile:
            chosen_profile = "intel-xpu"
        else:
            # If user specified a conflicting profile with --xpu, prefer --xpu
            if str(requested_profile) != "intel-xpu":
                print("Warning: --xpu overrides explicit --profile", file=sys.stderr)
            chosen_profile = "intel-xpu"
    elif amrocm:  # --rocm flag: auto-select AMD ROCm profile based on VRAM
        if not requested_profile:
            # No explicit profile, determine by GPU memory
            if gpus:
                max_vram = max(g.get("memory_gb") or 0 for g in gpus)
                if max_vram >= 20:
                    chosen_profile = "amd-rocm-24g"
                else:
                    chosen_profile = "amd-rocm-16g"
            else:
                chosen_profile = "amd-rocm-16g"
        elif requested_profile.startswith("amd-rocm"):
            # Validate the specified amd-rocm profile exists
            if requested_profile in ["amd-rocm-24g", "amd-rocm-16g"]:
                chosen_profile = requested_profile
            else:
                # Profile doesn't exist, fall back to auto-detect
                chosen_profile = _fallback_amd_rocm(gpus)
        else:
            chosen_profile = requested_profile
    elif requested_profile:
        chosen_profile = requested_profile
    elif chosen is not None and chosen.get("profile"):
        chosen_profile = str(chosen.get("profile"))
    elif chosen is not None and requested_gpu is not None:
        chosen_profile = "cpu-orchestrator"
    else:
        chosen_profile = "cpu-orchestrator"

    if chosen_profile not in PROFILES:
        chosen_profile = "cpu-orchestrator"

    # If config named a GPU that is gone, source stays config but selection is fallback.
    spec = PROFILES[chosen_profile]
    gpu_index = int(chosen["index"]) if chosen is not None else None
    env = device_env_for(chosen_profile, chosen if chosen_profile != "cpu-orchestrator" else None)
    multi = len(gpus) > 1
    hint = None
    if multi:
        hint = (
            "Multiple GPUs detected. Override with --profile <name> and/or --gpu <index>, "
            "or OPSIS_PROFILE / OPSIS_GPU."
        )

    # render_backend precedence: manifest > config > defaults (mock/wangp-cli)
    # Read from config when use_config is enabled
    saved = load_config() or {}
    if use_config and isinstance(saved.get("render_backend"), str):
        render_backend_source = saved["render_backend"]
        source_for_backend = "config"
    elif backend:  # --backend flag override via new parameter
        render_backend_source = backend
        source_for_backend = "flag"
    else:
        # Default based on profile's backend: wangp-cli for CUDA/ROCm, mock for produce=mock or cpu-orchestrator
        if chosen_profile == "cpu-orchestrator":
            default_backend = "mock"
        elif is_real_backend(spec["backend"]):
            default_backend = spec["backend"]
        else:
            default_backend = "mock"
        render_backend_source = default_backend
        source_for_backend = "defaults"
    
    return {
        "ok": True,
        "profile": chosen_profile,
        "gpu_index": gpu_index,
        "backend": spec["backend"],
        "device_env": env,
        "source": source,
        "gpus": gpus,
        "multiple_gpus": multi,
        "override_hint": hint,
        "torch": spec["torch"],
        "torch_index": spec["torch_index"],
        "install_torch": bool(spec["install_torch"]),
        "install_wangp": bool(spec["install_wangp"]),
        "prefetch_models": bool(spec["prefetch_models"]),
        "strict_ollama_handoff": bool(spec.get("strict_ollama_handoff")),
        "mmgp": spec.get("mmgp"),
        "config_path": str(config_path()),
        "render_backend": render_backend_source,
    }


def profiles_report(
    *,
    profile: str | None = None,
    gpu: str | int | None = None,
    use_config: bool = True,
) -> dict[str, Any]:
    selection = resolve_selection(profile=profile, gpu=gpu, use_config=use_config, amrocm=args.rocm)
    catalog = []
    for name in PROFILE_ORDER:
        spec = PROFILES[name]
        catalog.append({
            "name": name,
            "backend": spec["backend"],
            "summary": spec["summary"],
            "models": spec["models"],
            "torch": spec["torch"],
            "mmgp": spec["mmgp"],
            "resolution": spec["resolution"],
        })
    return {
        "ok": True,
        "profiles": catalog,
        "aliases": dict(LEGACY_ALIASES),
        "gpus": selection["gpus"],
        "selected": {
            "profile": selection["profile"],
            "gpu_index": selection["gpu_index"],
            "backend": selection["backend"],
            "device_env": selection["device_env"],
            "source": selection["source"],
        },
        "override_hint": selection["override_hint"],
        "config_path": "config.json",
    }


def format_profiles(report: dict[str, Any]) -> str:
    lines = ["Opsis hardware profiles"]
    for spec in report["profiles"]:
        lines.append("  " + f"{spec['name']:<18}" + " " + f"{spec['backend']:<5}" + " " + spec["summary"])
    lines.append("Aliases: 24gb-3090 -> nvidia-24g, 16gb -> nvidia-16g, plan-only -> print the install plan")
    lines.append("Detected GPUs:")
    if not report["gpus"]:
        lines.append("  (none)")
    for gpu in report["gpus"]:
        mark = gpu.get("profile") or "unsupported"
        lines.append(
            "  [" + str(gpu["index"]) + "] " + str(gpu["name"])
            + "  " + str(gpu.get("memory_gb")) + " GB  "
            + str(gpu.get("vendor")) + "  " + str(gpu.get("kind"))
            + "  -> " + str(mark)
        )
    selected = report["selected"]
    lines.append(
        "Selected profile: " + str(selected["profile"])
        + "  gpu_index: " + str(selected["gpu_index"])
        + "  backend: " + str(selected["backend"])
        + "  source: " + str(selected["source"])
    )
    if selected.get("device_env"):
        env = " ".join(f"{k}={v}" for k, v in selected["device_env"].items())
        lines.append("Device env: " + env)
    if report.get("override_hint"):
        lines.append(str(report["override_hint"]))
    lines.append("Override: --profile <name> --gpu <index>   env: OPSIS_PROFILE OPSIS_GPU")
    return "\n".join(lines)


def shell_assignments(selection: dict[str, Any]) -> str:
    env = selection.get("device_env") or {}
    gpu_lines = []
    for gpu in selection.get("gpus") or []:
        gpu_lines.append(
            "[" + str(gpu["index"]) + "] " + str(gpu["name"])
            + " | " + str(gpu.get("memory_gb")) + " GB | " + str(gpu.get("vendor"))
            + " | " + str(gpu.get("kind"))
            + " | profile " + str(gpu.get("profile") or "unsupported")
        )
    lines = [
        "OPSIS_RESOLVED_PROFILE=" + shlex.quote(str(selection.get("profile") or "")),
        "OPSIS_RESOLVED_GPU=" + shlex.quote("" if selection.get("gpu_index") is None else str(selection.get("gpu_index"))),
        "OPSIS_RESOLVED_BACKEND=" + shlex.quote(str(selection.get("backend") or "")),
        "OPSIS_RESOLVED_TORCH=" + shlex.quote(str(selection.get("torch") or "")),
        "OPSIS_RESOLVED_TORCH_INDEX=" + shlex.quote(str(selection.get("torch_index") or "")),
        "OPSIS_RESOLVED_INSTALL_TORCH=" + shlex.quote("1" if selection.get("install_torch") else "0"),
        "OPSIS_RESOLVED_INSTALL_WANGP=" + shlex.quote("1" if selection.get("install_wangp") else "0"),
        "OPSIS_RESOLVED_PREFETCH=" + shlex.quote("1" if selection.get("prefetch_models") else "0"),
        "OPSIS_RESOLVED_MULTI=" + shlex.quote("1" if selection.get("multiple_gpus") else "0"),
        "OPSIS_RESOLVED_SOURCE=" + shlex.quote(str(selection.get("source") or "")),
        "OPSIS_RESOLVED_GPU_LINES=" + shlex.quote("\n".join(gpu_lines)),
        "OPSIS_RESOLVED_ENV=" + shlex.quote(" ".join(f"{k}={v}" for k, v in env.items())),
    ]
    return "\n".join(lines) + "\n"


def apply_device_env(selection: dict[str, Any], base: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(base if base is not None else os.environ)
    for key, value in (selection.get("device_env") or {}).items():
        env[str(key)] = str(value)
    return env


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m opsis.hardware")
    sub = parser.add_subparsers(dest="command", required=True)

    resolve = sub.add_parser("resolve")
    resolve.add_argument("--profile")
    resolve.add_argument("--gpu")
    resolve.add_argument("--json", action="store_true")
    resolve.add_argument("--shell", action="store_true")
    resolve.add_argument("--write-config", action="store_true")
    resolve.add_argument("--use-config", action="store_true")
    resolve.add_argument("--ignore-env", action="store_true")
    resolve.add_argument("--backend")  # new: --backend flag for render_backend
    resolve.add_argument("--rocm", action="store_true", help="Force AMD ROCm profile (amd-rocm-24g or amd-rocm-16g)")
    resolve.add_argument("--xpu", action="store_true", help="Force Intel XPU profile (PyTorch XPU + sd-cli)")

    listing = sub.add_parser("list-profiles")
    listing.add_argument("--json", action="store_true")
    listing.add_argument("--profile")
    listing.add_argument("--gpu")

    args = parser.parse_args(argv)
    try:
        if args.command == "list-profiles":
            report = profiles_report(profile=args.profile, gpu=args.gpu, use_config=False)
            if args.json:
                print(json.dumps(report, indent=2))
            else:
                print(format_profiles(report))
            return 0
        selection = resolve_selection(
            profile=args.profile,
            gpu=args.gpu,
            use_env=not args.ignore_env,
            use_config=args.use_config,
            backend=getattr(args, "backend", None),  # new: pass --backend flag value
            amrocm=getattr(args, "rocm", False),  # new: --rocm flag to force AMD ROCm profile
            xpu=getattr(args, "xpu", False),  # new: --xpu flag to force Intel XPU profile
        )
        if args.write_config:
            saved = save_config(selection)
            selection["wrote_config"] = saved.name
        if args.shell:
            sys.stdout.write(shell_assignments(selection))
        elif args.json:
            print(json.dumps(selection, indent=2))
        else:
            print(format_profiles(profiles_report(profile=args.profile, gpu=args.gpu, use_config=args.use_config)))
        return 0
    except HardwareError as exc:
        print(str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
