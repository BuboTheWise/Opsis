"""OPSEC-clean hardware metrics and benchmark scorecards for Opsis.

Mirrors the Polygraph scorecard conventions (docs/SCORECARD-SPEC.md in
BuboTheWise/Polygraph): one declarative JSON result per measurement in
``results/<slug>.json`` (schema ``opsis-scorecard/1``), a Markdown leaderboard
``SCORECARD.md`` rendered from those files, ``score validate`` /
``score leaderboard --write`` verbs, prescriptive ``hints``, and the same
OPSEC rules (generic hardware only; no hostnames, usernames, home paths,
email addresses, or IP addresses).

Every ``opsis produce`` run writes a local ``metrics.json``
(``opsis-metrics/1``) into its renders directory. ``opsis score record``
copies scrubbed per-shot records from it into the committable ledger.
"""

from __future__ import annotations

import getpass
import hashlib
import json
import os
import platform
import re
import socket
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA = "opsis-scorecard/1"
METRICS_SCHEMA = "opsis-metrics/1"

TOP_LEVEL = (
    "schema", "record_id", "generated_at", "source", "hardware", "software",
    "render", "timings", "status", "hints",
)
HARDWARE_KEYS = (
    "label", "vendor", "profile", "memory_kind", "vram_gb", "ram_gb", "cpu_cores", "os", "arch",
)
SOFTWARE_KEYS = ("opsis_version", "opsis_commit", "python", "torch", "cuda", "rocm", "backend")
RENDER_KEYS = (
    "model", "quality", "mmgp_profile", "resolution", "frames", "fps", "steps", "windows",
)
TIMING_KEYS = ("load_s", "denoise_s", "sec_per_it", "wall_s", "peak_vram_mb")
SOURCES = ("produce", "log", "manual")
STATUSES = ("passed", "failed")
FORBIDDEN_KEYS = {"host", "hostname", "username", "user", "home", "email", "ip", "path",
                  "prompt", "motion_prompt", "storyboard", "audio"}

_TS = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_IPV4 = re.compile(r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b")
_HOME = re.compile(r"(?:/home/|/Users/|[A-Za-z]:\\\\Users\\\\)(?!<user>)[^/\s\"']+")
_ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]|\x1b\][^\x07]*\x07")


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# --------------------------------------------------------------------------
# OPSEC scrubbing
# --------------------------------------------------------------------------

def _local_identifiers() -> list[str]:
    ids: set[str] = set()
    for getter in (
        lambda: socket.gethostname(),
        lambda: socket.getfqdn(),
        lambda: platform.node(),
        lambda: getpass.getuser(),
        lambda: os.environ.get("USER", ""),
        lambda: os.environ.get("LOGNAME", ""),
        lambda: Path.home().name,
    ):
        try:
            value = str(getter() or "").strip()
        except Exception:  # noqa: BLE001 - identifiers are best effort
            value = ""
        if len(value) >= 3:
            ids.add(value)
            ids.add(value.split(".")[0])
    return sorted((i for i in ids if len(i) >= 3), key=len, reverse=True)


def scrub_text(text: str, extra: list[str] | None = None) -> str:
    """Remove home paths, emails, IPs, and this machine's hostname/username."""
    out = _ANSI.sub("", str(text))
    out = _HOME.sub(lambda m: ("/Users/<user>" if m.group(0).startswith("/Users/") else "/home/<user>"), out)
    out = re.sub(r"/root\b", "/home/<user>", out)
    out = _EMAIL.sub("<redacted-email>", out)
    out = _IPV4.sub("<redacted-ip>", out)
    for ident in _local_identifiers() + [e for e in (extra or []) if e and len(e) >= 3]:
        out = re.sub(r"(?<![\w-])" + re.escape(ident) + r"(?![\w-])", "<redacted>", out, flags=re.IGNORECASE)
    return out


def scrub(value: Any, extra: list[str] | None = None) -> Any:
    if isinstance(value, str):
        return scrub_text(value, extra)
    if isinstance(value, dict):
        return {k: scrub(v, extra) for k, v in value.items()}
    if isinstance(value, list):
        return [scrub(v, extra) for v in value]
    return value


# --------------------------------------------------------------------------
# Hardware
# --------------------------------------------------------------------------

def _round_gb(value: Any) -> float | None:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    if v <= 0:
        return None
    return float(round(v))


def normalize_hardware_label(name: str | None, vendor: str | None, kind: str | None,
                            vram_gb: float | None, ram_gb: float | None = None) -> str:
    """Generic product label, e.g. 'NVIDIA GeForce RTX 3090 (24 GB)'."""
    raw = scrub_text(str(name or "")).strip()
    blob = raw.lower()
    if kind == "bc250" or "bc-250" in blob or "bc250" in blob or "cyan skillfish" in blob or "gfx1013" in blob:
        mem = _round_gb(ram_gb) or _round_gb(vram_gb) or 16.0
        return f"AMD Radeon BC-250 ({mem:g} GB UMA)"
    if not raw or vendor in (None, "", "cpu") or kind == "cpu":
        return "CPU only"
    # lspci fallback lines look like '01:00.0 VGA compatible controller [0300]: NVIDIA ... [10de:2204]'
    if "]:" in raw:
        raw = raw.split("]:", 1)[1]
    bracket = re.search(r"\[((?:GeForce|Radeon|RTX|Quadro|Tesla|Arc)[^\]]*)\]", raw)
    if bracket:
        raw = bracket.group(1)
        if vendor == "nvidia" and not raw.lower().startswith("nvidia"):
            raw = "NVIDIA " + raw
    raw = re.sub(r"\s*\[[0-9a-fA-F]{4}:[0-9a-fA-F]{4}\].*$", "", raw)
    raw = re.sub(r"\s*\((?:rev|VGA|Display)[^)]*\)", "", raw).strip()
    if vendor == "nvidia" and not raw.lower().startswith("nvidia"):
        raw = "NVIDIA " + raw
    if vendor == "amd" and not raw.lower().startswith("amd"):
        raw = "AMD " + raw
    raw = re.sub(r"\s+", " ", raw).strip() or "Unknown GPU"
    mem = _round_gb(vram_gb)
    if kind in ("unified", "apu", "igpu") and vendor == "amd":
        mem = mem or _round_gb(ram_gb)
        return f"{raw} ({mem:g} GB UMA)" if mem else raw
    return f"{raw} ({mem:g} GB)" if mem else raw


def polygraph_profile(vendor: str | None, kind: str | None, vram_gb: float | None, ram_gb: float | None) -> tuple[str, str]:
    """Polygraph hardware profile name and memory kind (SCORECARD-SPEC section 6)."""
    if kind == "bc250":
        mem = ram_gb or vram_gb or 16
        return ("apu-16gb-unified" if mem <= 16.5 else "apu-32gb-unified"), "unified"
    if vendor in ("nvidia", "amd") and kind not in ("igpu",):
        mem = float(vram_gb or 0)
        for limit, name in ((8, "gpu-8gb"), (12, "gpu-12gb"), (16, "gpu-16gb"), (24, "gpu-24gb")):
            if 0 < mem <= limit + 0.5:
                return name, "discrete"
        if mem > 24.5:
            return "gpu-48gb", "discrete"
        return "unknown", "discrete"
    if vendor in (None, "", "cpu") or kind == "cpu":
        return "cpu-only", "system"
    return "unknown", "unknown"


def _ram_gb() -> float | None:
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                return round(int(line.split()[1]) / (1024 * 1024), 1)
    except (OSError, ValueError):
        pass
    return None


def _torch_versions(python_exe: str | None = None) -> dict[str, str | None]:
    code = (
        "import json\n"
        "try:\n"
        "    import torch\n"
        "    print(json.dumps({'torch': torch.__version__, 'cuda': getattr(torch.version, 'cuda', None),"
        " 'rocm': getattr(torch.version, 'hip', None)}))\n"
        "except Exception:\n"
        "    print(json.dumps({'torch': None, 'cuda': None, 'rocm': None}))\n"
    )
    try:
        proc = subprocess.run([python_exe or sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
        data = json.loads((proc.stdout or "").strip().splitlines()[-1])
        return {k: (str(data.get(k)) if data.get(k) else None) for k in ("torch", "cuda", "rocm")}
    except Exception:  # noqa: BLE001
        return {"torch": None, "cuda": None, "rocm": None}


def _opsis_commit() -> str | None:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / ".git").exists() and (parent / "bootstrap.sh").exists():
            try:
                proc = subprocess.run(["git", "-C", str(parent), "rev-parse", "--short", "HEAD"],
                                      capture_output=True, text=True, timeout=10)
                value = (proc.stdout or "").strip()
                return value if re.fullmatch(r"[0-9a-f]{7,40}", value) else None
            except (OSError, subprocess.TimeoutExpired):
                return None
    return None


def hardware_snapshot(selection: dict[str, Any] | None = None, python_exe: str | None = None) -> dict[str, Any]:
    """OPSEC-clean hardware and software description of this machine."""
    from opsis import __version__ as opsis_version

    gpu: dict[str, Any] | None = None
    profile = None
    if selection:
        profile = selection.get("profile")
        idx = selection.get("gpu_index")
        for g in selection.get("gpus") or []:
            if idx is not None and g.get("index") == idx:
                gpu = g
                break
    if selection is None:
        try:
            from opsis.hardware import resolve_selection

            selection = resolve_selection(use_config=True)
            return hardware_snapshot(selection, python_exe)
        except Exception:  # noqa: BLE001
            selection = {}
    ram = _ram_gb()
    vendor = (gpu or {}).get("vendor") if gpu else None
    kind = (gpu or {}).get("kind") if gpu else "cpu"
    vram = (gpu or {}).get("memory_gb") if gpu else None
    if gpu and kind == "bc250":
        vram = None
    label = normalize_hardware_label((gpu or {}).get("name"), vendor, kind if gpu else "cpu", vram, ram)
    pg_profile, mem_kind = polygraph_profile(vendor, kind if gpu else "cpu", vram, ram)
    hw = {
        "label": label,
        "vendor": vendor or "cpu",
        "profile": pg_profile,
        "opsis_profile": profile,
        "memory_kind": mem_kind,
        "vram_gb": _round_gb(vram) if kind != "bc250" else None,
        "ram_gb": ram,
        "cpu_cores": os.cpu_count() or 1,
        "os": platform.system() or "unknown",
        "arch": platform.machine().lower() or "unknown",
    }
    sw = {
        "opsis_version": str(opsis_version),
        "opsis_commit": _opsis_commit(),
        "python": platform.python_version(),
        **_torch_versions(python_exe),
    }
    return scrub({"hardware": hw, "software": sw})


# --------------------------------------------------------------------------
# Peak VRAM sampler
# --------------------------------------------------------------------------

class PeakMemorySampler:
    """Poll nvidia-smi / rocm-smi (or sysfs) for peak GPU memory while a shot renders."""

    def __init__(self, vendor: str | None = None, interval_s: float = 2.0) -> None:
        self.vendor = vendor
        self.interval_s = interval_s
        self.peak_mb: float | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _sample(self) -> float | None:
        import shutil

        try:
            if shutil.which("nvidia-smi"):
                proc = subprocess.run(
                    ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=10)
                vals = [float(x) for x in (proc.stdout or "").split() if re.fullmatch(r"\d+(\.\d+)?", x)]
                if vals:
                    return max(vals)
            used = []
            for p in Path("/sys/class/drm").glob("card*/device/mem_info_vram_used"):
                try:
                    used.append(int(p.read_text().strip()) / (1024 * 1024))
                except (OSError, ValueError):
                    continue
            if used:
                return max(used)
            if shutil.which("rocm-smi"):
                proc = subprocess.run(["rocm-smi", "--showmeminfo", "vram", "--json"],
                                      capture_output=True, text=True, timeout=10)
                nums = [int(n) / (1024 * 1024) for n in re.findall(r'"VRAM Total Used Memory \(B\)":\s*"?(\d+)', proc.stdout or "")]
                if nums:
                    return max(nums)
        except Exception:  # noqa: BLE001
            return None
        return None

    def _loop(self) -> None:
        while not self._stop.is_set():
            value = self._sample()
            if value is not None:
                self.peak_mb = value if self.peak_mb is None else max(self.peak_mb, value)
            self._stop.wait(self.interval_s)

    def __enter__(self) -> "PeakMemorySampler":
        if os.environ.get("OPSIS_METRICS", "").strip().lower() in {"0", "off", "false"}:
            return self
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        value = self._sample() if self._thread is not None else None
        if value is not None:
            self.peak_mb = value if self.peak_mb is None else max(self.peak_mb, value)


# --------------------------------------------------------------------------
# WanGP log parsing
# --------------------------------------------------------------------------

def _duration_s(text: str) -> float | None:
    text = text.strip()
    m = re.fullmatch(r"(?:(\d+):)?(\d+):(\d+(?:\.\d+)?)", text)
    if m:
        h = int(m.group(1) or 0)
        return h * 3600 + int(m.group(2)) * 60 + float(m.group(3))
    total = 0.0
    found = False
    for num, unit in re.findall(r"(\d+(?:\.\d+)?)\s*(h|m|s)", text):
        total += float(num) * {"h": 3600, "m": 60, "s": 1}[unit]
        found = True
    return total if found else None


def split_segments(text: str) -> list[str]:
    return [s for s in re.split(r"[\r\n]+", _ANSI.sub("", text or "")) if s.strip()]


def parse_wangp_log(text: str) -> dict[str, Any]:
    """Extract timings and render settings from WanGP console output.

    Understands tqdm progress (``[7/12] ... 41.43s/it]`` or ``1.20it/s``),
    ``N Sliding Windows are planned``, ``MMGP Memory Profile N``, and the
    ``[opsis +12.3s]`` elapsed prefixes Opsis adds to captured logs.
    """
    out: dict[str, Any] = {
        "steps": None, "windows": None, "mmgp_profile": None, "sec_per_it": None,
        "load_s": None, "denoise_s": None, "steps_done": None,
    }
    rates: list[float] = []
    first_denoise_t: float | None = None
    first_done = 0
    first_line = ""
    last_t: float | None = None
    elapsed_at_denoise_end: float | None = None
    total_steps_seen = 0
    for seg in split_segments(text):
        stamp = None
        m = re.match(r"\s*\[opsis \+(\d+(?:\.\d+)?)s\]\s?", seg)
        if m:
            stamp = float(m.group(1))
            last_t = stamp
            seg = seg[m.end():]
        m = re.search(r"(\d+) Sliding Windows? (?:are|is) planned", seg)
        if m:
            out["windows"] = int(m.group(1))
        m = re.search(r"MMGP Memory Profile\s+([\d.]+)", seg)
        if m:
            out["mmgp_profile"] = m.group(1)
        m = re.search(r"\[\s*(\d+)\s*/\s*(\d+)\]\s*Denoising", seg)
        if m:
            done, total = int(m.group(1)), int(m.group(2))
            out["steps"] = total
            total_steps_seen = max(total_steps_seen, done)
            if first_denoise_t is None and stamp is not None:
                first_denoise_t = stamp
                first_done = done
                first_line = seg
            if stamp is not None:
                elapsed_at_denoise_end = stamp
            r = re.search(r"(\d+(?:\.\d+)?)\s*s/it", seg)
            if r:
                rates.append(float(r.group(1)))
            else:
                r = re.search(r"(\d+(?:\.\d+)?)\s*it/s", seg)
                if r and float(r.group(1)) > 0:
                    rates.append(1.0 / float(r.group(1)))
            # tqdm "[4m 56s / 8m 19s<03:27, 41.43s/it]" or "[46.3s / 8m 20s"
            e = re.search(r"(?:\||^)\s*(\d+:\d{2}(?::\d{2})?|\d+(?:\.\d+)?\s*[hms](?:\s*\d+(?:\.\d+)?\s*[ms])*)\s*/\s*(?:\d+:\d{2}|\d+(?:\.\d+)?\s*[hms])", seg)
            if e:
                d = _duration_s(e.group(1))
                if d is not None:
                    out["denoise_s"] = max(out["denoise_s"] or 0.0, d)
    if rates:
        out["sec_per_it"] = round(sum(rates) / len(rates), 2)
    out["steps_done"] = total_steps_seen or None
    if out["denoise_s"] is None and out["sec_per_it"] and total_steps_seen:
        windows = out["windows"] or 1
        out["denoise_s"] = round(out["sec_per_it"] * (out["steps"] or total_steps_seen) * windows, 1)
    if out["denoise_s"] is not None:
        out["denoise_s"] = round(float(out["denoise_s"]), 1)
    if first_denoise_t is not None:
        # Loading ends when the first denoise step finishes.
        first_step = rates[0] if rates else 0.0
        shown = re.search(r"(?:\||^)\s*(\d+:\d{2}(?::\d{2})?|\d+(?:\.\d+)?\s*[hms](?:\s*\d+(?:\.\d+)?\s*[ms])*)\s*/\s*(?:\d+:\d{2}|\d+(?:\.\d+)?\s*[hms])", first_line)
        if shown and _duration_s(shown.group(1)) is not None:
            first_step = float(_duration_s(shown.group(1))) / max(1, first_done)
        out["load_s"] = round(max(0.0, first_denoise_t - first_step * max(1, first_done)), 1)
    if last_t is not None:
        out["log_elapsed_s"] = round(last_t, 1)
    return out


# --------------------------------------------------------------------------
# Local metrics.json (opsis-metrics/1)
# --------------------------------------------------------------------------

def write_local_metrics(out_dir: Path, doc: dict[str, Any]) -> Path:
    path = Path(out_dir) / "metrics.json"
    path.write_text(json.dumps(scrub(doc), indent=2, sort_keys=False) + "\n", encoding="utf-8")
    return path


def _slug(text: str) -> str:
    s = re.sub(r"[^a-z0-9._-]+", "-", str(text).lower()).strip("-")
    return s or "unknown"


def short_hardware(label: str) -> str:
    """'NVIDIA GeForce RTX 3090 (24 GB)' -> 'RTX 3090'; BC-250 -> 'BC-250'."""
    base = re.sub(r"\s*\([^)]*\)\s*$", "", label).strip()
    if "BC-250" in base:
        return "BC-250"
    base = re.sub(r"^(NVIDIA\s+)?(GeForce\s+)?", "", base) if "NVIDIA" in base else base
    base = re.sub(r"^AMD\s+(Radeon\s+)?", "", base)
    return base or label


def record_from_local(local: dict[str, Any], shot: dict[str, Any], source: str = "produce") -> dict[str, Any]:
    """Build a committable opsis-scorecard/1 record from one local shot entry."""
    hw_in = dict(local.get("hardware") or {})
    sw_in = dict(local.get("software") or {})
    hardware = {k: hw_in.get(k) for k in HARDWARE_KEYS}
    software = {k: sw_in.get(k) for k in SOFTWARE_KEYS}
    software["backend"] = shot.get("backend") or local.get("backend")
    render = {k: shot.get(k) for k in RENDER_KEYS}
    if render.get("quality") is None:
        render["quality"] = local.get("quality")
    timings = {k: shot.get(k) for k in TIMING_KEYS}
    rec = {
        "schema": SCHEMA,
        "record_id": "",
        "generated_at": shot.get("finished_utc") or local.get("created_utc") or utc_now(),
        "source": source,
        "hardware": hardware,
        "software": software,
        "render": render,
        "timings": timings,
        "status": "passed" if shot.get("status") == "passed" else "failed",
        "hints": [],
    }
    rec = scrub(rec)
    rec["record_id"] = record_slug(rec)
    rec["hints"] = generate_hints(rec)
    return rec


def record_slug(rec: dict[str, Any]) -> str:
    r = rec.get("render") or {}
    stamp = str(rec.get("generated_at") or "").replace("-", "").replace(":", "")
    parts = [
        short_hardware(str((rec.get("hardware") or {}).get("label") or "unknown")),
        str(r.get("model") or "model"),
        str(r.get("quality") or "quality"),
        str(r.get("resolution") or "res"),
        f"{r.get('frames') or 0}f",
        stamp.lower(),
    ]
    return _slug("-".join(parts))


def generate_hints(rec: dict[str, Any]) -> list[str]:
    hints: list[str] = []
    t = rec.get("timings") or {}
    r = rec.get("render") or {}
    if rec.get("status") == "failed":
        hints.append("render failed: read manifest.json next_actions, fix the shot, and rerun opsis produce")
    if t.get("sec_per_it") is None:
        hints.append("sec_per_it missing: keep the WanGP log (renders/shots/*.wangp.log) and rerun opsis score record --log <file>")
    if (r.get("windows") or 1) > 1:
        hints.append("more than one sliding window: shorten the shot or use --quality draft so it fits one window")
    if t.get("load_s") and t.get("wall_s") and t["load_s"] > 0.5 * t["wall_s"]:
        hints.append("model loading took over half the wall time: render several shots per run")
    hints.append("compare hardware: opsis score leaderboard --write, then commit results/ and SCORECARD.md")
    return hints


# --------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------

def _walk_strings(value: Any, where: str = ""):
    if isinstance(value, str):
        yield where, value
    elif isinstance(value, dict):
        for k, v in value.items():
            yield from _walk_strings(v, f"{where}.{k}" if where else str(k))
    elif isinstance(value, list):
        for i, v in enumerate(value):
            yield from _walk_strings(v, f"{where}[{i}]")


def _walk_keys(value: Any, where: str = ""):
    if isinstance(value, dict):
        for k, v in value.items():
            yield where, k
            yield from _walk_keys(v, f"{where}.{k}" if where else str(k))
    elif isinstance(value, list):
        for i, v in enumerate(value):
            yield from _walk_keys(v, f"{where}[{i}]")


def _num_or_none(v: Any) -> bool:
    return v is None or (isinstance(v, (int, float)) and not isinstance(v, bool))


def validate(doc: Any) -> list[str]:
    errors: list[str] = []
    if not isinstance(doc, dict):
        return ["result must be a JSON object"]
    for key in doc:
        if key not in TOP_LEVEL:
            errors.append(f"unknown top-level field: {key}")
    for key in TOP_LEVEL:
        if key not in doc:
            errors.append(f"missing field: {key}")
    for where, key in _walk_keys(doc):
        if str(key).lower() in FORBIDDEN_KEYS:
            errors.append(f"forbidden key: {where + '.' if where else ''}{key}")
    for where, s in _walk_strings(doc):
        if "/home/" in s and "/home/<user>" not in s:
            errors.append(f"{where}: contains an absolute home path")
        if _EMAIL.search(s):
            errors.append(f"{where}: contains an email address")
        if _IPV4.search(s):
            errors.append(f"{where}: contains an IP address")
    if any(e.startswith("missing field") for e in errors):
        return errors
    if doc.get("schema") != SCHEMA:
        errors.append(f"schema must be {SCHEMA}")
    if not isinstance(doc.get("record_id"), str) or not doc.get("record_id"):
        errors.append("record_id must be a non-empty string")
    if not isinstance(doc.get("generated_at"), str) or not _TS.match(doc["generated_at"]):
        errors.append("generated_at must be UTC YYYY-MM-DDTHH:MM:SSZ")
    if doc.get("source") not in SOURCES:
        errors.append("source must be one of " + ", ".join(SOURCES))
    if doc.get("status") not in STATUSES:
        errors.append("status must be passed or failed")
    for group, keys in (("hardware", HARDWARE_KEYS), ("software", SOFTWARE_KEYS),
                        ("render", RENDER_KEYS), ("timings", TIMING_KEYS)):
        sub = doc.get(group)
        if not isinstance(sub, dict):
            errors.append(f"{group} must be an object")
            continue
        for k in sub:
            if k not in keys:
                errors.append(f"unknown field: {group}.{k}")
        for k in keys:
            if k not in sub:
                errors.append(f"missing field: {group}.{k}")
    hw = doc.get("hardware") if isinstance(doc.get("hardware"), dict) else {}
    if not isinstance(hw.get("label"), str) or not hw.get("label"):
        errors.append("hardware.label must be a non-empty string")
    for k in ("vram_gb", "ram_gb", "cpu_cores"):
        if k in hw and not _num_or_none(hw[k]):
            errors.append(f"hardware.{k} must be a number or null")
    r = doc.get("render") if isinstance(doc.get("render"), dict) else {}
    if r.get("resolution") is not None and not re.fullmatch(r"\d+x\d+", str(r.get("resolution"))):
        errors.append("render.resolution must look like 832x480")
    for k in ("frames", "fps", "steps", "windows"):
        if k in r and not _num_or_none(r[k]):
            errors.append(f"render.{k} must be a number or null")
    t = doc.get("timings") if isinstance(doc.get("timings"), dict) else {}
    for k in TIMING_KEYS:
        if k in t and not _num_or_none(t[k]):
            errors.append(f"timings.{k} must be a number or null")
    if not isinstance(doc.get("hints"), list) or not all(isinstance(h, str) for h in doc.get("hints") or []):
        errors.append("hints must be an array of strings")
    return errors


# --------------------------------------------------------------------------
# Ledger and leaderboard
# --------------------------------------------------------------------------

def repo_root() -> Path | None:
    env = os.environ.get("OPSIS_REPO")
    candidates = [Path(env)] if env else []
    candidates += [Path.cwd(), *Path(__file__).resolve().parents]
    for c in candidates:
        if (c / "bootstrap.sh").exists() and (c / "src" / "opsis").is_dir():
            return c
    return None


def default_results_dir() -> Path:
    root = repo_root()
    return (root / "results") if root else (Path.cwd() / "results")


def load_results(results_dir: Path) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
    good: list[dict[str, Any]] = []
    bad: dict[str, list[str]] = {}
    if not Path(results_dir).is_dir():
        return good, bad
    for p in sorted(Path(results_dir).glob("*.json")):
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            bad[p.name] = [f"unreadable JSON: {exc.__class__.__name__}"]
            continue
        errs = validate(doc)
        if not errs and p.stem != doc["record_id"]:
            errs = [f"file name must be {doc['record_id']}.json"]
        if errs:
            bad[p.name] = errs
        else:
            good.append(doc)
    return good, bad


def _fmt(n: Any, digits: int = 1) -> str:
    if n is None:
        return "—"
    if isinstance(n, float):
        return f"{n:.{digits}f}"
    return str(int(n)) if isinstance(n, float) else str(n)


def _fmt_time(seconds: Any) -> str:
    if seconds is None:
        return "—"
    s = float(seconds)
    if s < 90:
        return f"{s:.0f} s"
    return f"{s / 60:.1f} min"


def render_leaderboard(results: list[dict[str, Any]]) -> str:
    lines = [
        "# Opsis Hardware Scorecard",
        "",
        "Generated from `results/*.json` (schema `opsis-scorecard/1`). Do not edit by hand.",
        "",
        "Render speed of Opsis shots per hardware, model, and quality preset, so an RTX 3090, a BC-250, and other GPUs can be compared side by side. Compare rows that share the same model, quality, resolution, frames, and steps.",
        "",
    ]
    if not results:
        lines += ["No scored renders yet.", ""]
    else:
        rows = sorted(results, key=lambda r: (
            str(r["render"].get("model")), str(r["render"].get("quality")),
            str(r["render"].get("resolution")), r["render"].get("frames") or 0,
            r["render"].get("steps") or 0, str(r["hardware"].get("label")), r["generated_at"],
        ))
        lines += [
            "| Hardware | Profile | Model | Quality | Resolution | Frames | Steps | Windows | MMGP | s/it | Load | Denoise | Wall time / shot | Peak VRAM | Status | Backend | Date (UTC) |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for r in rows:
            hw, rd, t, sw = r["hardware"], r["render"], r["timings"], r["software"]
            peak = t.get("peak_vram_mb")
            lines.append("| " + " | ".join([
                str(hw.get("label")).replace("|", "\\|"),
                f"`{hw.get('profile')}`",
                f"`{rd.get('model')}`",
                str(rd.get("quality")),
                str(rd.get("resolution") or "—"),
                _fmt(rd.get("frames")),
                _fmt(rd.get("steps")),
                _fmt(rd.get("windows")),
                _fmt(rd.get("mmgp_profile")),
                _fmt(t.get("sec_per_it"), 2),
                _fmt_time(t.get("load_s")),
                _fmt_time(t.get("denoise_s")),
                _fmt_time(t.get("wall_s")),
                "—" if peak is None else f"{float(peak) / 1024:.1f} GB",
                str(r.get("status")),
                f"`{sw.get('backend')}`",
                r["generated_at"][:10],
            ]) + " |")
        lines.append("")
    lines += [
        "## How to contribute your hardware numbers",
        "",
        "1. Render one shot with a quality preset, for example `opsis produce shots.json --backend wangp-cli --quality draft --test 1`. Every run writes `metrics.json` into the renders folder.",
        "2. From your Opsis checkout, record it: `opsis score record <renders-dir>`. Add `--shot 001` to record one shot, or `--log <file>` if you only saved the WanGP console output.",
        "3. Check it: `opsis score validate results/<record_id>.json`, then rebuild this page with `opsis score leaderboard --write`.",
        "4. Open a pull request that adds your `results/*.json` file and the regenerated `SCORECARD.md`.",
        "",
        "Records are scrubbed before they are written: they hold only the GPU product name, memory sizes, software versions, render settings, and timings. Never add hostnames, usernames, home paths, email addresses, IP addresses, prompts, or project names. `opsis score validate` rejects records that contain them.",
        "",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Recording
# --------------------------------------------------------------------------

def find_latest_renders(start: Path | None = None) -> Path | None:
    base = Path(start or Path.cwd())
    best: tuple[float, Path] | None = None
    for pattern in ("metrics.json", "manifest.json"):
        for p in [base / pattern, *base.glob(f"*/{pattern}"), *base.glob(f"*/*/{pattern}"), *base.glob(f"*/*/*/{pattern}")]:
            if p.is_file() and (pattern == "metrics.json" or (p.parent / "shots").is_dir()):
                m = p.stat().st_mtime
                if best is None or m > best[0]:
                    best = (m, p.parent)
        if best and pattern == "metrics.json":
            return best[1]
    return best[1] if best else None


def _read_json(path: Path) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def reconstruct_local(renders: Path, log_text: str | None = None) -> dict[str, Any]:
    """Rebuild a local metrics doc from manifest.json, WanGP settings, logs, and file times.

    Used for renders made before metrics.json existed.
    """
    renders = Path(renders)
    manifest = _read_json(renders / "manifest.json") or {}
    shots_dir = renders / "shots"
    hw_sel = manifest.get("hardware_selection") or {}
    selection = None
    try:
        from opsis.hardware import resolve_selection

        selection = resolve_selection(profile=hw_sel.get("profile"), use_config=True)
    except Exception:  # noqa: BLE001
        selection = {}
    snap = hardware_snapshot(selection)
    man_hw = manifest.get("hardware") or {}
    if man_hw.get("ram_gb"):
        snap["hardware"]["ram_gb"] = man_hw.get("ram_gb")
    quality = manifest.get("quality") or "final"
    entries: list[dict[str, Any]] = []
    queues = sorted(shots_dir.glob("*-a*.wangp.json")) if shots_dir.is_dir() else []
    attempts = {(a.get("shot_id"), a.get("attempt")): a for a in manifest.get("attempts") or []}
    log_segments = split_segments(log_text) if log_text else []
    for q in queues:
        m = re.match(r"(.+)-a(\d+)\.wangp\.json$", q.name)
        if not m:
            continue
        shot_id, attempt = m.group(1), int(m.group(2))
        settings = _read_json(q) or {}
        clip = q.with_name(f"{shot_id}-a{attempt}.mp4")
        log_path = q.with_name(f"{shot_id}-a{attempt}.wangp.log")
        text = log_path.read_text(encoding="utf-8", errors="ignore") if log_path.exists() else ""
        if not text and log_segments:
            text = _slice_log_for(log_segments, shot_id, attempt, len(queues))
        parsed = parse_wangp_log(text) if text else {}
        att = attempts.get((shot_id, attempt)) or {}
        wall = None
        if clip.exists():
            wall = round(max(0.0, clip.stat().st_mtime - q.stat().st_mtime), 1)
        finished = datetime.fromtimestamp(
            clip.stat().st_mtime if clip.exists() else q.stat().st_mtime, timezone.utc
        ).strftime("%Y-%m-%dT%H:%M:%SZ")
        model_type = settings.get("model_type")
        model = {
            "ti2v_2_2": "wan2.2-ti2v-5b", "t2v_2_2": "wan2.2-t2v-a14b",
            "i2v_2_2": "wan2.2-i2v-a14b", "s2v_2_2": "wan2.2-s2v-14b",
            "infinitetalk": "wan2.2-s2v-14b",
        }.get(str(model_type), str(model_type) if model_type else None)
        fps = settings.get("fps")
        try:
            fps = int(float(settings.get("force_fps") or fps))
        except (TypeError, ValueError):
            pass
        entries.append({
            "shot_id": shot_id,
            "attempt": attempt,
            "backend": manifest.get("backend"),
            "model": model,
            "quality": quality,
            "mmgp_profile": parsed.get("mmgp_profile"),
            "resolution": settings.get("resolution"),
            "frames": settings.get("video_length"),
            "fps": fps,
            "steps": settings.get("num_inference_steps") or parsed.get("steps"),
            "windows": parsed.get("windows"),
            "load_s": parsed.get("load_s"),
            "denoise_s": parsed.get("denoise_s"),
            "sec_per_it": parsed.get("sec_per_it"),
            "wall_s": wall,
            "peak_vram_mb": None,
            "status": att.get("status") or ("passed" if clip.exists() else "failed"),
            "finished_utc": finished,
        })
    return {
        "schema": METRICS_SCHEMA,
        "created_utc": manifest.get("created_utc") or utc_now(),
        "backend": manifest.get("backend"),
        "quality": quality,
        "hardware": snap["hardware"],
        "software": snap["software"],
        "shots": entries,
        "reconstructed": True,
    }


def _slice_log_for(segments: list[str], shot_id: str, attempt: int, queue_count: int) -> str:
    """Pick the part of a pasted console log that belongs to one shot attempt."""
    starts = [i for i, s in enumerate(segments) if re.search(r"\[opsis\] rendering \S+ \(attempt \d+", s)]
    if not starts:
        return "\n".join(segments) if queue_count == 1 else ""
    for n, i in enumerate(starts):
        m = re.search(r"rendering (\S+) \(attempt (\d+)", segments[i])
        if m and m.group(1) == shot_id and int(m.group(2)) == attempt:
            end = starts[n + 1] if n + 1 < len(starts) else len(segments)
            return "\n".join(segments[i:end])
    return ""


def record(renders: Path | None, *, results_dir: Path | None = None, shot: str | None = None,
           log: Path | None = None, write: bool = True, include_failed: bool = False) -> dict[str, Any]:
    results_dir = Path(results_dir) if results_dir else default_results_dir()
    if renders is None:
        renders = find_latest_renders()
        if renders is None:
            return {"ok": False, "error": "no renders folder found",
                    "hints": ["Pass the renders folder: opsis score record <renders-dir>"]}
    renders = Path(renders)
    if renders.is_file():
        renders = renders.parent
    log_text = None
    if log:
        log_text = Path(log).read_text(encoding="utf-8", errors="ignore")
    local = _read_json(renders / "metrics.json")
    source = "produce"
    if not isinstance(local, dict) or local.get("schema") != METRICS_SCHEMA or log_text:
        rebuilt = reconstruct_local(renders, log_text)
        if isinstance(local, dict) and local.get("schema") == METRICS_SCHEMA and not log_text:
            rebuilt = local
        elif isinstance(local, dict) and local.get("schema") == METRICS_SCHEMA:
            # Fill gaps in the recorded metrics from the supplied log.
            by_key = {(s.get("shot_id"), s.get("attempt")): s for s in rebuilt.get("shots") or []}
            for s in local.get("shots") or []:
                other = by_key.get((s.get("shot_id"), s.get("attempt"))) or {}
                for k in ("sec_per_it", "denoise_s", "load_s", "windows", "mmgp_profile"):
                    if s.get(k) is None and other.get(k) is not None:
                        s[k] = other[k]
            rebuilt = local
        else:
            source = "log" if log_text else "produce"
        local = rebuilt
    shots = list(local.get("shots") or [])
    if shot:
        token = shot.strip()
        wanted = token if token.startswith("shot-") else f"shot-{token}"
        shots = [s for s in shots if s.get("shot_id") in (token, wanted) or str(s.get("shot_id", "")).endswith(token)]
    if not include_failed:
        passed = [s for s in shots if s.get("status") == "passed"]
        shots = passed or []
    if not shots:
        return {"ok": False, "renders": renders.name, "error": "no finished shot metrics found",
                "hints": ["Render a shot first with opsis produce, or pass --include-failed, or pass --log <saved WanGP output>"]}
    records = [record_from_local(local, s, source=source) for s in shots]
    written: list[str] = []
    invalid: dict[str, list[str]] = {}
    if write:
        results_dir.mkdir(parents=True, exist_ok=True)
    for rec in records:
        errs = validate(rec)
        if errs:
            invalid[rec["record_id"]] = errs
            continue
        if write:
            target = results_dir / f"{rec['record_id']}.json"
            target.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
            written.append(target.name)
    return {
        "ok": not invalid,
        "renders": renders.name,
        "results_dir": results_dir.name,
        "written": written,
        "invalid": invalid,
        "records": records,
        "hints": ["Run opsis score leaderboard --write to refresh SCORECARD.md"],
    }
