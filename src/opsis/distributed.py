"""Broker-free distributed rendering: capabilities, static shards, and shared-folder queues."""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from opsis.hardware import HardwareError, canonical_profile, detect_gpus, resolve_selection
from opsis.progress import BatchProgress, progress_tag, set_worker_progress, reset_worker_progress
from opsis.provenance import build_manifest, redact_text, sha256_file, utc_now
from opsis.schema import load_json, validate_job, validate_storyboard

QUEUE_SCHEMA = "opsis-queue/1"
SMALL_MODEL = "wan2.2-ti2v-5b"
LARGE_MODELS = ["wan2.2-i2v-a14b", "wan2.2-t2v-a14b", "wan2.2-s2v-14b"]
SMALL_PROFILES = {"bc250-16g", "amd-rocm-16g", "nvidia-16g", "nvidia-12g"}
LARGE_PROFILES = {"nvidia-24g", "amd-rocm-24g"}
_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


class DistributedError(ValueError):
    """Invalid distributed rendering request."""


def _log(message: str) -> None:
    print(f"[opsis] {message}", file=sys.stderr, flush=True)


# ---------------------------------------------------------------------------
# OPSEC
# ---------------------------------------------------------------------------

_PRESERVE_KEYS = {
    "sha256", "storyboard_sha256", "token", "worker_id", "queue_id",
    "id", "shot_id", "shot_order", "shot_ids", "profile", "model",
    "original_model", "required_model",
}
_PRIVATE_KEYS = {"hostname", "host", "username", "user", "home", "ip", "pid"}
_ABS_PATH = re.compile(
    r"""(?<![\w:/.<>-])(?:/(?:home|Users|root|tmp|var|mnt|media|opt|srv|run|workspace|etc|usr|Volumes|private|data)(?:/[^\s"'<>]*)?|[A-Za-z]:\\[^\s"'<>]+)"""
)
_IPV6 = re.compile(r"(?<![\w:])(?:[0-9A-Fa-f]{1,4}:){3,7}[0-9A-Fa-f]{0,4}(?![\w:])")


def scrub_data(value: Any, extra: list[str] | None = None) -> Any:
    """Recursively remove local identities and absolute filesystem paths."""
    from opsis.metrics import _local_identifiers, scrub_text

    identifiers = sorted(
        set(_local_identifiers() + [e for e in (extra or []) if e and len(e) >= 3]),
        key=len, reverse=True,
    )
    ident_re = (
        re.compile(
            r"(?<![A-Za-z0-9])(?:" + "|".join(re.escape(i) for i in identifiers) + r")(?![A-Za-z0-9])",
            re.IGNORECASE,
        )
        if identifiers else None
    )

    def text(s: str) -> str:
        s = _ABS_PATH.sub(lambda m: "<redacted-path>", s)
        s = scrub_text(s, extra)
        s = _IPV6.sub("<redacted-ip>", s)
        if ident_re is not None:
            s = ident_re.sub("<redacted>", s)
        return s

    def walk(v: Any, key: str | None = None) -> Any:
        if isinstance(v, str):
            if key in _PRESERVE_KEYS and not v.startswith("/"):
                return v
            return text(v)
        if isinstance(v, dict):
            out: dict[str, Any] = {}
            for k, item in v.items():
                ks = str(k)
                if ks.lower() in _PRIVATE_KEYS:
                    continue
                out[text(ks)] = walk(item, ks)
            return out
        if isinstance(v, (list, tuple)):
            return [walk(item, key) for item in v]
        return v

    return walk(value)


def _read(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _unlink(path: Path) -> None:
    try:
        Path(path).unlink()
    except FileNotFoundError:
        pass


def write_json(path: Path, data: Any, *, scrub: bool = True) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = scrub_data(data) if scrub else data
    tmp = path.with_name(f".{path.name}.{secrets.token_hex(6)}.tmp")
    try:
        with tmp.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)
            fh.write("\n")
            fh.flush()
        os.replace(tmp, path)
    finally:
        _unlink(tmp)
    return path


def _copy_atomic(src: Path, dest: Path) -> Path:
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if Path(src).resolve() == dest.resolve():
        return dest
    tmp = dest.with_name(f".{dest.name}.{secrets.token_hex(6)}.tmp")
    try:
        shutil.copyfile(src, tmp)
        os.replace(tmp, dest)
    finally:
        _unlink(tmp)
    return dest


# ---------------------------------------------------------------------------
# Capabilities and sharding
# ---------------------------------------------------------------------------

def profile_capabilities(profile: str | None) -> dict[str, Any]:
    name = canonical_profile(profile) if profile else "cpu-orchestrator"
    if name in LARGE_PROFILES:
        return {
            "tier": "24gb",
            "video_models": [SMALL_MODEL, *LARGE_MODELS],
            "keyframes": True,
            "lip_sync_14b": True,
            "assemble": True,
        }
    if name in SMALL_PROFILES:
        return {
            "tier": "16gb",
            "video_models": [SMALL_MODEL],
            "keyframes": True,
            "lip_sync_14b": False,
            "assemble": True,
        }
    return {
        "tier": "cpu",
        "video_models": [],
        "keyframes": False,
        "lip_sync_14b": False,
        "assemble": True,
    }


def node_capabilities(
    profile: str | None = None,
    gpu: str | int | None = None,
    *,
    backend: str | None = None,
) -> dict[str, Any]:
    requested = profile or os.environ.get("OPSIS_PROFILE")
    if requested and canonical_profile(requested) == "plan-only":
        return {"profile": "plan-only", "gpu_index": None, **profile_capabilities("plan-only")}
    try:
        selection = resolve_selection(profile=profile, gpu=gpu, use_config=True)
    except HardwareError:
        if backend != "mock" or gpu is None:
            raise
        # Mock runs may simulate GPU indexes on a machine without those GPUs.
        selection = resolve_selection(profile=profile, use_config=False)
        selection["gpu_index"] = int(gpu)
    name = str(selection["profile"])
    if backend == "mock" and name == "cpu-orchestrator":
        explicit = canonical_profile(requested) if requested else None
        if explicit != "cpu-orchestrator" and not (selection.get("source") == "config" and not profile):
            # A mock render needs no GPU. Simulate a full-capability node only
            # when the caller did not explicitly choose a CPU profile.
            return {
                "profile": "nvidia-24g",
                "gpu_index": selection.get("gpu_index"),
                **profile_capabilities("nvidia-24g"),
                "simulated": True,
            }
    return {
        "profile": name,
        "gpu_index": selection.get("gpu_index"),
        **profile_capabilities(name),
    }


def required_model(shot: dict[str, Any]) -> str:
    model = str(shot.get("model") or "wan2.2-i2v-a14b")
    aliases = {
        "ti2v_2_2": SMALL_MODEL,
        "i2v_2_2": "wan2.2-i2v-a14b",
        "t2v_2_2": "wan2.2-t2v-a14b",
        "infinitetalk": "wan2.2-s2v-14b",
        "s2v_2_2": "wan2.2-s2v-14b",
    }
    model = aliases.get(model, model)
    lipsync = shot.get("mode") == "s2v" or bool(shot.get("lip_sync"))
    if lipsync and model != SMALL_MODEL:
        return "wan2.2-s2v-14b"
    return model


def plan_shot(
    shot: dict[str, Any],
    caps: dict[str, Any],
    *,
    allow_5b_fallback: bool = False,
    stage: str = "video",
) -> str | None:
    """Return the model this node should use, or None if it cannot render the shot."""
    if stage == "keyframes":
        return "keyframe" if caps.get("keyframes") else None
    model = required_model(shot)
    supported = caps.get("video_models") or []
    if model in supported:
        if model == "wan2.2-s2v-14b" and not caps.get("lip_sync_14b"):
            return None
        return model
    if allow_5b_fallback and SMALL_MODEL in supported:
        return SMALL_MODEL
    return None


def downgrade_shot(shot: dict[str, Any]) -> dict[str, Any]:
    """Render any shot with TI2V-5B, which supports both text and image input."""
    out = copy.deepcopy(shot)
    out["model"] = SMALL_MODEL
    out["lip_sync"] = False
    if out.get("mode") == "s2v":
        out["mode"] = "i2v"
    return out


def parse_shard(value: str | tuple[int, int]) -> tuple[int, int]:
    if isinstance(value, tuple) and len(value) == 2:
        k, n = value
    else:
        match = re.fullmatch(r"\s*(\d+)\s*/\s*(\d+)\s*", str(value))
        if not match:
            raise DistributedError(f"invalid --shard {value!r}; use K/N, for example 1/3")
        k, n = int(match.group(1)), int(match.group(2))
    if not isinstance(k, int) or not isinstance(n, int) or not (1 <= k <= n):
        raise DistributedError(f"invalid --shard {value!r}; K/N requires 1 <= K <= N")
    return k, n


def partition_shards(shots: list[dict[str, Any]], n: int) -> list[list[dict[str, Any]]]:
    """Deterministic round-robin partition over the storyboard's shot order."""
    if n < 1:
        raise DistributedError("shard count must be at least 1")
    parts: list[list[dict[str, Any]]] = [[] for _ in range(n)]
    for i, shot in enumerate(shots):
        parts[i % n].append(shot)
    return parts


def shard_shots(shots: list[dict[str, Any]], shard: str | tuple[int, int]) -> list[dict[str, Any]]:
    k, n = parse_shard(shard)
    return partition_shards(shots, n)[k - 1]


def parse_gpus(value: str) -> list[int]:
    parts = [p.strip() for p in str(value).split(",")]
    if not parts or any(not re.fullmatch(r"\d+", p) for p in parts):
        raise DistributedError(f"invalid --gpus {value!r}; use comma-separated GPU indexes, for example 0,1")
    gpus = [int(p) for p in parts]
    if len(set(gpus)) != len(gpus):
        raise DistributedError("--gpus contains a duplicate GPU index")
    return gpus


def anonymous_worker_id(profile: str) -> str:
    safe = canonical_profile(profile) or "cpu-orchestrator"
    return f"worker-{safe}-{secrets.token_hex(3)}"


def apply_capability_filter(
    shots: list[dict[str, Any]],
    caps: dict[str, Any],
    *,
    capable_only: bool,
    allow_5b_fallback: bool,
) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    kept: list[dict[str, Any]] = []
    skipped: list[str] = []
    downgraded: list[str] = []
    for shot in shots:
        model = plan_shot(shot, caps, allow_5b_fallback=allow_5b_fallback)
        sid = str(shot["id"])
        if model is None:
            if capable_only or allow_5b_fallback:
                skipped.append(sid)
            else:
                kept.append(shot)
            continue
        if model != required_model(shot):
            kept.append(downgrade_shot(shot))
            downgraded.append(sid)
        else:
            kept.append(shot)
    return kept, skipped, downgraded


# ---------------------------------------------------------------------------
# Queue initialization
# ---------------------------------------------------------------------------

def _validate_ids(board: dict[str, Any]) -> None:
    for shot in board["shots"]:
        sid = str(shot["id"])
        if not _SAFE_ID.fullmatch(sid) or sid in {".", ".."}:
            raise DistributedError("invalid shot id for distributed rendering")


def load_queue(queue_dir: str | Path) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    root = Path(queue_dir)
    qpath = root / "queue.json"
    if not qpath.is_file():
        raise DistributedError(f"no queue.json in {root.name or 'queue directory'}; run opsis queue init first")
    queue_info = load_json(qpath)
    if not isinstance(queue_info, dict) or queue_info.get("schema") != QUEUE_SCHEMA:
        raise DistributedError("not an Opsis queue")
    board = validate_storyboard(load_json(root / "shots.json"))
    _validate_ids(board)
    expected = queue_info.get("storyboard_sha256")
    if expected and sha256_file(root / "shots.json") != expected:
        raise DistributedError("queue shots.json changed after initialization; create a new queue")
    return root, queue_info, board


def _queue_shots(queue_info: dict[str, Any], board: dict[str, Any]) -> list[dict[str, Any]]:
    wanted = set(queue_info.get("shot_ids") or [str(s["id"]) for s in board["shots"]])
    return [s for s in board["shots"] if str(s["id"]) in wanted]


def init_queue(
    storyboard_path: str | Path,
    queue_dir: str | Path,
    *,
    audio: str | Path | None = None,
    quality: str | None = None,
    stage: str = "video",
    persona: str | None = None,
    look: str | None = None,
    shot_ids: str | list[str] | None = None,
    test_count: int | None = None,
    backend: str | None = None,
    max_attempts: int = 3,
    burn_lyrics: bool = False,
) -> dict[str, Any]:
    from opsis.backends import _resolve_media, normalize_quality
    from opsis.personas import PersonaError, public_persona, reference_image_path, resolve_persona, slugify
    from opsis.qa_loop import select_preview_shots
    from opsis.storyboard import shot_persona_name

    if stage not in {"video", "keyframes"}:
        raise DistributedError("--stage must be video or keyframes")
    source = Path(storyboard_path)
    doc = load_json(source)
    if isinstance(doc, dict) and doc.get("schema") == "opsis-job/1":
        job = validate_job(doc)
        job_path = source
        source = Path(job["storyboard"])
        if not source.is_absolute():
            source = job_path.parent / source
        if audio is None and job.get("audio"):
            audio = Path(job["audio"])
            if not Path(audio).is_absolute():
                audio = job_path.parent / audio
        backend = backend or job.get("backend")
        max_attempts = int(job.get("max_attempts", max_attempts))
    if backend == "auto":
        from opsis.hardware import auto_backend

        backend = auto_backend()
        doc = load_json(source)
    board = copy.deepcopy(validate_storyboard(doc))
    _validate_ids(board)
    selected, preview = select_preview_shots(board, test_count=test_count, shot_ids=shot_ids)
    quality = normalize_quality(quality if quality is not None else board.get("quality"))
    if max_attempts < 1:
        raise DistributedError("--max-attempts must be positive")

    root = Path(queue_dir)
    base = source.resolve().parent
    if root.exists() and any(root.iterdir()):
        raise DistributedError("queue directory is not empty; choose a new --dir or use the existing queue")

    bases = [base, *base.parents, Path.cwd()]

    def find(value: Any) -> Path | None:
        return _resolve_media(value, bases)

    master: Path | None = None
    if audio is not None:
        master = Path(audio).expanduser()
        if not master.is_file():
            raise DistributedError(f"audio file not found: {master.name}")
    else:
        master = find(board.get("audio"))
        src = board.get("source")
        if master is None and isinstance(src, dict) and src.get("kind") == "audio":
            master = find(src.get("path"))

    root.mkdir(parents=True, exist_ok=True)
    for folder in ("claims", "done", "failed", "renders/shots", "keyframes", "inputs"):
        (root / folder).mkdir(parents=True, exist_ok=True)

    copied: dict[Path, str] = {}
    copied_props: dict[Path, str] = {}
    missing_prop_paths: list[str] = []

    def copy_asset(path: Path) -> str:
        key = Path(path).resolve()
        if key not in copied:
            suffix = key.suffix.lower()
            if not re.fullmatch(r"\.[a-z0-9]{1,8}", suffix):
                suffix = ""
            rel = f"inputs/asset-{len(copied) + 1:03d}{suffix}"
            shutil.copyfile(key, root / rel)
            copied[key] = rel
        return copied[key]

    # Snapshot personas so every worker renders the same identity offline.
    persona_map: dict[str, str] = {}
    persona_faces: dict[str, tuple[Path, str]] = {}
    used_slugs: dict[str, str] = {}
    names: list[str] = []
    for shot in board["shots"]:
        name = shot_persona_name(shot, board, persona)
        if name and name not in names:
            names.append(name)
    for name in names:
        try:
            pdoc = resolve_persona(name, storyboard_dir=base)
        except PersonaError:
            continue
        pdir = str(Path(pdoc["_dir"]).resolve())
        slug = slugify(name if ("/" not in name and not name.endswith(".json")) else str(pdoc["id"]))
        if slug in used_slugs and used_slugs[slug] != pdir:
            i = 2
            while f"{slug}-{i}" in used_slugs:
                i += 1
            slug = f"{slug}-{i}"
        persona_map[name] = slug
        target = root / "personas" / slug
        if slug not in used_slugs:
            used_slugs[slug] = pdir
            target.mkdir(parents=True, exist_ok=True)
            clean = public_persona(pdoc)
            for key in ("location", "reference_images_present"):
                clean.pop(key, None)
            refs: dict[str, str] = {}
            for i, key in enumerate((pdoc.get("reference_images") or {}).keys()):
                ref = reference_image_path(pdoc, key)
                if ref is not None:
                    filename = f"reference-{i + 1}{ref.suffix.lower()}"
                    shutil.copyfile(ref, target / filename)
                    refs[key] = filename
            clean["reference_images"] = refs
            for docname in ("ATTRIBUTION.md", "CANON.md"):
                extra = Path(pdir) / docname
                if extra.is_file():
                    from opsis.metrics import scrub_text

                    (target / docname).write_text(
                        scrub_text(extra.read_text(encoding="utf-8", errors="replace")),
                        encoding="utf-8",
                    )
            write_json(target / "persona.json", clean)
        face = reference_image_path(pdoc, "face_sheet")
        if face is not None:
            saved = _read(target / "persona.json")
            refs2 = saved.get("reference_images") or {}
            rel = refs2.get("face_sheet") or (next(iter(refs2.values())) if refs2 else None)
            if rel:
                persona_faces[name] = (face.resolve(), f"personas/{slug}/{rel}")

    index = _read(base / ".opsis-keyframes.json").get("shots") or {}
    if not isinstance(index, dict):
        index = {}

    for shot in board["shots"]:
        sid = str(shot["id"])
        name = shot_persona_name(shot, board, persona)
        if name in persona_map:
            shot["persona"] = persona_map[name]
        elif name and ("/" in name or name.endswith(".json")):
            # Do not persist a missing local persona path.
            shot["persona"] = slugify(Path(name).stem)
        face_info = persona_faces.get(name or "")

        if stage == "video":
            image: Path | None = None
            for key in ("keyframe", "keyframe_image"):
                found = find(shot.get(key))
                if found is not None and (face_info is None or found.resolve() != face_info[0]):
                    image = found
                    break
            if image is None:
                candidates: list[Path] = []
                custom = index.get(sid)
                if isinstance(custom, str) and custom:
                    cp = Path(custom)
                    candidates.append(cp if cp.is_absolute() else base / cp)
                candidates.extend([base / "keyframes" / f"{sid}.png", base / f"{sid}.png"])
                for candidate in candidates:
                    if candidate.is_file() and candidate.stat().st_size > 0:
                        if face_info is not None and candidate.resolve() == face_info[0]:
                            continue
                        image = candidate
                        break
            shot.pop("keyframe_image", None)
            if image is not None:
                shot["keyframe"] = copy_asset(image)
            elif shot.get("keyframe"):
                shot["keyframe"] = None
        else:
            # Keyframe generation does not use an existing scene keyframe.
            shot.pop("keyframe", None)
            shot.pop("keyframe_image", None)

        if shot.get("prop_images") is not None:
            from opsis.keyframes import resolve_prop_images

            raw_props = shot["prop_images"]
            items = [raw_props] if isinstance(raw_props, str) else raw_props
            if isinstance(items, list):
                snapshot_props: list[str] = []
                for item in items:
                    found_props, _ = resolve_prop_images({"prop_images": item}, base) if isinstance(item, str) else ([], [])
                    if found_props:
                        prop = found_props[0]
                        if prop in copied_props:
                            rel_prop = copied_props[prop]
                        else:
                            folder = f"inputs/props-{len(copied_props) + 1:03d}"
                            (root / folder).mkdir(parents=True, exist_ok=True)
                            rel_prop = f"{folder}/{prop.name}"
                            shutil.copyfile(prop, root / rel_prop)
                            copied_props[prop] = rel_prop
                    else:
                        # Keep a portable placeholder so a keyframe worker fails this shot
                        # instead of silently rendering without the requested prop.
                        name = Path(str(item).replace(chr(92), "/")).name if isinstance(item, str) else ""
                        if name in {"", ".", ".."}:
                            name = "invalid-prop-image"
                        missing_count = len(missing_prop_paths) + 1
                        rel_prop = f"inputs/missing-props-{missing_count:03d}/{name}"
                        missing_prop_paths.append(rel_prop)
                    if rel_prop not in snapshot_props:
                        snapshot_props.append(rel_prop)
                shot["prop_images"] = snapshot_props
            else:
                shot["prop_images"] = ["inputs/missing-props/invalid-prop-image"]

        audio_slice = shot.get("audio_slice")
        if isinstance(audio_slice, dict) and audio_slice.get("path"):
            found_audio = find(audio_slice.get("path"))
            audio_slice["path"] = copy_asset(found_audio) if found_audio else None
        for key in list(shot):
            if key.startswith("_"):
                shot.pop(key, None)

    if board.get("persona"):
        original = str(board["persona"])
        if original in persona_map:
            board["persona"] = persona_map[original]
        elif "/" in original or original.endswith(".json"):
            board["persona"] = slugify(Path(original).stem)
    if persona:
        # Per-shot personas already take precedence; apply the CLI override to
        # the board default and clear nothing that opted out.
        if persona in persona_map:
            board["persona"] = persona_map[persona]
        elif "/" not in persona and not persona.endswith(".json"):
            board["persona"] = persona

    audio_rel = copy_asset(master) if master is not None else None
    if audio_rel:
        board["audio"] = audio_rel
    elif "audio" in board:
        board["audio"] = None
    if board.get("vocal_stem"):
        stem = find(board["vocal_stem"])
        board["vocal_stem"] = copy_asset(stem) if stem else None
    src = board.get("source")
    if isinstance(src, dict) and src.get("path"):
        found_src = find(src.get("path"))
        src["path"] = copy_asset(found_src) if found_src else Path(str(src["path"])).name

    # Any remaining absolute path in the snapshot is not portable.
    def portable(v: Any) -> Any:
        if isinstance(v, str):
            if v.startswith("/") or v.startswith("~/") or re.match(r"^[A-Za-z]:\\", v):
                return Path(v).name
            return v
        if isinstance(v, dict):
            return {k: portable(x) for k, x in v.items() if not str(k).startswith("_")}
        if isinstance(v, list):
            return [portable(x) for x in v]
        return v

    board = portable(board)
    write_json(root / "shots.json", board)
    queue_info = {
        "schema": QUEUE_SCHEMA,
        "queue_id": secrets.token_hex(6),
        "created_utc": utc_now(),
        "stage": stage,
        "quality": quality,
        "storyboard": "shots.json",
        "storyboard_sha256": sha256_file(root / "shots.json"),
        "audio": audio_rel,
        "shot_ids": [str(s["id"]) for s in selected],
        "preview": preview,
        "look": look,
        "backend": backend,
        "max_attempts": int(max_attempts),
        "burn_lyrics": bool(burn_lyrics),
    }
    write_json(root / "queue.json", queue_info)
    return _read(root / "queue.json")

# ---------------------------------------------------------------------------
# Atomic claims
# ---------------------------------------------------------------------------

def _claim_path(root: Path, sid: str) -> Path:
    return root / "claims" / f"{sid}.lock"


@contextmanager
def _guard(root: Path, sid: str, timeout: float = 15.0) -> Iterator[None]:
    """Short critical section serializing claim, recovery, and publication."""
    guard = root / "claims" / f"{sid}.guard"
    guard.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + timeout
    while True:
        try:
            fd = os.open(guard, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            try:
                age = time.time() - guard.stat().st_mtime
            except FileNotFoundError:
                continue
            # A worker that lost power inside this very short section leaves a guard.
            if age > 120:
                _unlink(guard)
                continue
            if time.monotonic() >= deadline:
                raise DistributedError(f"timed out waiting for queue lock on {sid}")
            time.sleep(0.02)
            continue
        else:
            os.close(fd)
            break
    try:
        yield
    finally:
        _unlink(guard)


def _claim_age(path: Path, claim: dict[str, Any] | None = None) -> float:
    claim = _read(path) if claim is None else claim
    stamp = claim.get("heartbeat_at", claim.get("claimed_at"))
    try:
        if isinstance(stamp, (int, float)):
            return max(0.0, time.time() - float(stamp))
        return max(0.0, time.time() - path.stat().st_mtime)
    except FileNotFoundError:
        return 0.0


def _inside(root: Path, rel: Any) -> Path | None:
    if not isinstance(rel, str) or not rel:
        return None
    p = Path(rel)
    if p.is_absolute() or ".." in p.parts:
        return None
    return root / p


def _receipt_file(root: Path, receipt: dict[str, Any]) -> Path | None:
    path = _inside(root, receipt.get("output"))
    if path is not None and path.is_file() and path.stat().st_size > 0:
        return path
    return None


def _is_done(root: Path, sid: str) -> bool:
    receipt = _read(root / "done" / f"{sid}.json")
    return bool(receipt) and _receipt_file(root, receipt) is not None


def claim_shot(
    root: Path,
    sid: str,
    worker_id: str,
    profile: str,
    *,
    stale_minutes: float = 45.0,
) -> dict[str, Any] | None:
    path = _claim_path(root, sid)
    with _guard(root, sid):
        if _is_done(root, sid):
            return None
        if path.exists():
            if _claim_age(path) <= stale_minutes * 60.0:
                return None
            _unlink(path)
            _log(f"{worker_id}: recovered stale claim for {sid}")
        now = time.time()
        claim = {
            "shot_id": sid,
            "worker_id": worker_id,
            "profile": profile,
            "token": secrets.token_hex(8),
            "claimed_at": now,
            "heartbeat_at": now,
        }
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            return None
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(scrub_data(claim), fh, indent=2)
                fh.write("\n")
        except BaseException:
            _unlink(path)
            raise
        return claim


def _owns(root: Path, sid: str, claim: dict[str, Any]) -> bool:
    current = _read(_claim_path(root, sid))
    return bool(current) and current.get("token") == claim.get("token")


def release_claim(root: Path, sid: str, claim: dict[str, Any]) -> None:
    with _guard(root, sid):
        if _owns(root, sid, claim):
            _unlink(_claim_path(root, sid))


@contextmanager
def _heartbeat(root: Path, sid: str, claim: dict[str, Any], stale_minutes: float) -> Iterator[None]:
    stop = threading.Event()
    interval = max(0.05, min(30.0, stale_minutes * 60.0 / 3.0))

    def beat() -> None:
        while not stop.wait(interval):
            try:
                with _guard(root, sid):
                    if not _owns(root, sid, claim):
                        return
                    updated = dict(claim)
                    updated["heartbeat_at"] = time.time()
                    write_json(_claim_path(root, sid), updated)
            except (OSError, DistributedError):
                continue

    thread = threading.Thread(target=beat, name="opsis-claim-heartbeat", daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(timeout=2.0)


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------

def _render_device(
    profile: str | None,
    gpu: str | int | None,
    backend: str,
    caps: dict[str, Any],
) -> tuple[str | None, str | int | None]:
    """Return profile/gpu arguments that the existing renderers can resolve."""
    if backend == "mock":
        detected = {int(g["index"]) for g in detect_gpus() if g.get("index") is not None}
        if gpu is not None and int(gpu) not in detected:
            gpu = None
        if caps.get("simulated"):
            profile = str(caps["profile"])
    return profile, gpu


def _attempt_records(manifest: dict[str, Any], sid: str) -> list[dict[str, Any]]:
    records = []
    for a in manifest.get("attempts") or []:
        if not isinstance(a, dict):
            continue
        rec = {
            k: a.get(k)
            for k in ("shot_id", "attempt", "seed", "status", "failure_codes", "hints", "sha256", "backend_detail")
            if k in a
        }
        rec["shot_id"] = sid
        records.append(rec)
    return records


class _QueueProgress(BatchProgress):
    """Queue-wide progress for workers that render one claimed shot at a time."""

    def __init__(self, kind: str, shot_ids: list[str], label: str) -> None:
        super().__init__(kind, shot_ids, label=label)
        self.current_index = 1

    def tag(self, sid: object) -> str:
        return progress_tag(self.current_index, len(self.ids))

    # The worker owns timing and completion; nested single-shot renders only
    # report their attempts through this tracker.
    def begin(self, sid: object) -> None:
        pass

    def finish(
        self,
        sid: object,
        status: str,
        error: str | None = None,
        *,
        rendered: bool = True,
        artifact: str | None = None,
        attempt: int | None = None,
        seed: int | None = None,
        measured_duration_s: float | None = None,
    ) -> None:
        pass

    def start_shot(self, sid: str) -> None:
        super().begin(sid)

    def finish_shot(self, sid: str, status: str, error: str | None = None) -> None:
        super().finish(sid, status, error)


def run_worker(
    queue_dir: str | Path,
    *,
    backend_name: str | None = None,
    backend: Any = None,
    profile: str | None = None,
    gpu: str | int | None = None,
    capable_only: bool = False,
    allow_5b_fallback: bool = False,
    max_shots: int | None = None,
    stale_minutes: float = 45.0,
    once: bool = False,
    unload_ollama: bool = True,
    ollama_url: str | None = None,
    restore_ollama: bool = True,
) -> tuple[dict[str, Any], int]:
    from opsis.keyframes import generate_keyframes
    from opsis.qa_loop import produce
    from opsis.vram import unload_ollama_models, vram_handoff

    root, queue_info, board = load_queue(queue_dir)
    root = root.resolve()
    stage = str(queue_info.get("stage") or "video")
    from opsis.hardware import resolve_render_backend

    recorded = queue_info.get("backend")
    recorded_name = str(recorded) if recorded else None
    if backend_name:
        name = resolve_render_backend(backend_name, omitted_default="wangp-cli", recorded=recorded_name)
    else:
        name = resolve_render_backend(None, omitted_default=recorded_name or "wangp-cli", recorded=recorded_name)
    if stale_minutes <= 0 or not math.isfinite(stale_minutes):
        raise DistributedError("--stale-minutes must be greater than zero")
    if max_shots is not None and max_shots <= 0:
        raise DistributedError("--max-shots must be a positive integer")
    if once:
        max_shots = 1

    caps = node_capabilities(profile, gpu, backend=name)
    node_profile = str(caps["profile"])
    worker_id = anonymous_worker_id(node_profile)
    render_profile, render_gpu = _render_device(profile, gpu, name, caps)
    if render_profile is None and caps.get("simulated"):
        render_profile = node_profile

    shots = _queue_shots(queue_info, board)

    def heavy(shot: dict[str, Any]) -> bool:
        return stage == "video" and required_model(shot) != SMALL_MODEL

    # 24 GB nodes take heavy shots first; smaller nodes prefer native 5B shots.
    if caps["tier"] == "24gb":
        ordered = sorted(shots, key=lambda s: 0 if heavy(s) else 1)
    else:
        ordered = sorted(shots, key=lambda s: 1 if heavy(s) else 0)

    completed: list[str] = []
    failed: list[str] = []
    lost: list[str] = []
    attempted: set[str] = set()
    limit_reached = False

    # Workers always respect hardware limits. --capable-only is accepted for
    # symmetry with opsis produce; it is the safe default for a shared queue.
    _ = capable_only

    def eligible(shot: dict[str, Any]) -> bool:
        sid = str(shot["id"])
        if sid in attempted or _is_done(root, sid):
            return False
        if plan_shot(shot, caps, allow_5b_fallback=allow_5b_fallback, stage=stage) is None:
            return False
        cp = _claim_path(root, sid)
        if cp.exists() and _claim_age(cp) <= stale_minutes * 60.0:
            return False
        return True

    queue_ids = [str(s["id"]) for s in shots]
    progress = _QueueProgress("keyframe" if stage == "keyframes" else "render", queue_ids, worker_id)

    def refresh_progress(sid: str, finishing: bool = False) -> None:
        processed = {q for q in queue_ids if q != sid and (q in attempted or _is_done(root, q))}
        if not finishing:
            progress.current_index = min(len(queue_ids), len(processed) + 1)
        remaining = [q for q in queue_ids if q != sid and q not in processed]
        if max_shots is not None:
            remaining = remaining[: max(0, max_shots - len(attempted))]
        progress.pending = set(remaining)
        if not finishing:
            progress.pending.add(sid)

    _log(f"{worker_id}: starting {stage} worker ({node_profile}, {name})")
    has_work = any(eligible(s) for s in ordered)
    handoff = bool(unload_ollama and has_work and (name != "mock" or stage == "video"))
    if name == "mock" and stage == "keyframes":
        handoff = False

    with vram_handoff(enabled=handoff, base_url=ollama_url, restore=restore_ollama):
        while not limit_reached:
            progressed = False
            for shot in ordered:
                if not eligible(shot):
                    continue
                sid = str(shot["id"])
                claim = claim_shot(root, sid, worker_id, node_profile, stale_minutes=stale_minutes)
                if claim is None:
                    continue
                progressed = True
                attempted.add(sid)
                started = time.time()
                original_model = required_model(shot) if stage == "video" else "keyframe"
                model = plan_shot(shot, caps, allow_5b_fallback=allow_5b_fallback, stage=stage)
                fallback = stage == "video" and model != original_model
                refresh_progress(sid)
                progress.start_shot(sid)
                _log(f"{worker_id}: claimed {sid} ({model}{', 5B fallback' if fallback else ''})")
                progress_token = set_worker_progress(progress)
                try:
                    with _heartbeat(root, sid, claim, stale_minutes):
                        with tempfile.TemporaryDirectory(prefix="opsis-worker-") as tmp:
                            local = Path(tmp)
                            local_out = local / "render"
                            manifest: dict[str, Any] = {}
                            metrics: list[dict[str, Any]] = []
                            error: str | None = None
                            result_file: Path | None = None
                            passed = False
                            try:
                                if handoff and node_profile == "bc250-16g":
                                    unload_ollama_models(base_url=ollama_url)
                                audio = _inside(root, queue_info.get("audio"))
                                if stage == "keyframes":
                                    manifest, code = generate_keyframes(
                                        root / "shots.json",
                                        local_out,
                                        backend_name=name,
                                        shot_ids=[sid],
                                        look=queue_info.get("look"),
                                        profile=render_profile,
                                        gpu=render_gpu,
                                        overwrite=True,
                                        unload_ollama=False,
                                        ollama_url=ollama_url,
                                        restore_ollama=False,
                                    )
                                    rec = (manifest.get("keyframes") or {}).get(sid) or {}
                                    candidate = local_out / f"{sid}.png"
                                    if candidate.is_file():
                                        result_file = candidate
                                    passed = code == 0 and rec.get("status") == "passed" and result_file is not None
                                    if not passed:
                                        error = str(rec.get("error") or "keyframe generation failed")
                                    metrics = [{
                                        "shot_id": sid,
                                        "attempt": 1,
                                        "model": rec.get("model_type") or "keyframe",
                                        "backend": name,
                                        "status": "passed" if passed else "failed",
                                        "wall_s": round(time.time() - started, 2),
                                        "finished_utc": utc_now(),
                                    }]
                                else:
                                    manifest, code = produce(
                                        root / "shots.json",
                                        local_out,
                                        backend_name=name,
                                        backend=backend,
                                        max_attempts=int(queue_info.get("max_attempts") or 3),
                                        audio=audio,
                                        unload_ollama=False,
                                        ollama_url=ollama_url,
                                        restore_ollama=False,
                                        assemble=False,
                                        profile=render_profile,
                                        gpu=render_gpu,
                                        shot_ids=[sid],
                                        look=queue_info.get("look"),
                                        quality=queue_info.get("quality"),
                                        capable_only=True,
                                        allow_5b_fallback=allow_5b_fallback,
                                        allow_t2v_fallback=True,
                                        worker_render=True,
                                    )
                                    rec = (manifest.get("selected_clips") or {}).get(sid) or {}
                                    if rec.get("output"):
                                        candidate = local_out / str(rec["output"])
                                        if candidate.is_file():
                                            result_file = candidate
                                    passed = code == 0 and rec.get("status") == "passed" and result_file is not None
                                    metrics = list(_read(local_out / "metrics.json").get("shots") or [])
                                    if not passed:
                                        error = "shot failed rendering or QA"
                            except (KeyboardInterrupt, SystemExit):
                                raise
                            except Exception as exc:  # noqa: BLE001 - record failure and continue with other shots
                                error = f"{exc.__class__.__name__}: {exc}"
                                passed = False

                            with _guard(root, sid):
                                if not _owns(root, sid, claim):
                                    lost.append(sid)
                                    progress.shot_starts.pop(sid, None)
                                    _log(f"{worker_id}: lost claim for {sid}; discarding this result")
                                else:
                                    output = None
                                    digest = None
                                    if result_file is not None and result_file.is_file():
                                        if stage == "keyframes":
                                            rel = f"keyframes/{sid}.png"
                                        else:
                                            match = re.search(r"-a(d+).mp4$", result_file.name)
                                            attempt_no = int(match.group(1)) if match else 1
                                            rel = f"renders/shots/{sid}-a{attempt_no}.mp4"
                                        if passed or stage == "video":
                                            _copy_atomic(result_file, root / rel)
                                            output = rel
                                            digest = sha256_file(root / rel)
                                    attempts = _attempt_records(manifest, sid)
                                    for a in attempts:
                                        a["output"] = output if output and a.get("sha256") == digest else None
                                    for m in metrics:
                                        m["worker_id"] = worker_id
                                        m["profile"] = node_profile
                                    receipt = {
                                        "schema": "opsis-receipt/1",
                                        "queue_id": queue_info.get("queue_id"),
                                        "shot_id": sid,
                                        "stage": stage,
                                        "status": "passed" if passed else "failed",
                                        "worker_id": worker_id,
                                        "profile": node_profile,
                                        "gpu_index": int(gpu) if gpu is not None else caps.get("gpu_index"),
                                        "backend": name,
                                        "model": model,
                                        "original_model": original_model,
                                        "fallback_5b": bool(fallback),
                                        "output": output,
                                        "sha256": digest,
                                        "wall_s": round(time.time() - started, 2),
                                        "finished_utc": utc_now(),
                                        "attempts": attempts,
                                        "metrics": metrics,
                                    }
                                    if passed:
                                        write_json(root / "done" / f"{sid}.json", receipt)
                                        _unlink(root / "failed" / f"{sid}.json")
                                        completed.append(sid)
                                        refresh_progress(sid, finishing=True)
                                        progress.finish_shot(sid, "done" if stage == "keyframes" else "passed")
                                    else:
                                        receipt["error"] = error or "render failed"
                                        write_json(root / "failed" / f"{sid}.json", receipt)
                                        failed.append(sid)
                                        refresh_progress(sid, finishing=True)
                                        progress.finish_shot(sid, "failed", redact_text(error or "render failed"))
                                    _unlink(_claim_path(root, sid))
                finally:
                    reset_worker_progress(progress_token)
                    # On interruption, release only our own claim.
                    try:
                        release_claim(root, sid, claim)
                    except (OSError, DistributedError):
                        pass
                if max_shots is not None and len(attempted) >= max_shots:
                    limit_reached = True
                    break
            if not progressed:
                break

    status = queue_status(root, stale_minutes=stale_minutes)
    report = {
        "ok": not failed,
        "worker_id": worker_id,
        "profile": node_profile,
        "stage": stage,
        "completed": completed,
        "failed": failed,
        "lost": lost,
        "remaining": status["total"] - status["done"],
    }
    if caps["tier"] == "cpu":
        _log(f"{worker_id}: CPU profile does not render; use opsis queue init, status, or finish")
    _log(
        f"{worker_id}: finished; {len(completed)} done, {len(failed)} failed, "
        f"{report['remaining']} remaining in queue"
    )
    return report, 3 if failed else 0

# ---------------------------------------------------------------------------
# Status and finish
# ---------------------------------------------------------------------------

def queue_status(queue_dir: str | Path, *, stale_minutes: float = 45.0) -> dict[str, Any]:
    root, queue_info, board = load_queue(queue_dir)
    shots = _queue_shots(queue_info, board)
    done: list[str] = []
    claimed: list[dict[str, Any]] = []
    pending: list[str] = []
    failed: list[str] = []
    for shot in shots:
        sid = str(shot["id"])
        if _is_done(root, sid):
            done.append(sid)
            continue
        cp = _claim_path(root, sid)
        if cp.exists():
            c = _read(cp)
            age = _claim_age(cp, c)
            claimed_at = c.get("claimed_at")
            total_age = max(0.0, time.time() - float(claimed_at)) if isinstance(claimed_at, (int, float)) else age
            claimed.append({
                "shot_id": sid,
                "worker_id": c.get("worker_id"),
                "profile": c.get("profile"),
                "age_s": round(total_age, 1),
                "stale": age > stale_minutes * 60.0,
            })
        elif (root / "failed" / f"{sid}.json").is_file():
            failed.append(sid)
        else:
            pending.append(sid)
    ready = len(done) == len(shots)
    lines = [
        f"[opsis] queue ({queue_info.get('stage', 'video')}): {len(shots)} total, {len(done)} done, "
        f"{len(claimed)} claimed, {len(pending)} pending, {len(failed)} failed",
    ]
    for c in claimed:
        stale = ", stale" if c["stale"] else ""
        lines.append(
            f"  claimed {c['shot_id']}: {c.get('profile') or 'unknown'} "
            f"({c.get('worker_id') or 'unknown'}), {c['age_s']:.0f}s{stale}"
        )
    if failed:
        lines.append("  failed: " + ", ".join(failed) + " (run opsis worker again to retry)")
    lines.append(
        "  ready to finish: yes -> opsis queue finish <queue-dir>"
        if ready else "  ready to finish: no"
    )
    return {
        "stage": queue_info.get("stage", "video"),
        "total": len(shots),
        "done": len(done),
        "claimed": len(claimed),
        "pending": len(pending),
        "failed": len(failed),
        "ready": ready,
        "shots": {
            "done": done,
            "claimed": claimed,
            "pending": pending,
            "failed": failed,
        },
        "text": "\n".join(lines),
    }


def finish_queue(
    queue_dir: str | Path,
    *,
    audio: str | Path | None = None,
    allow_best_effort: bool = False,
    burn_lyrics: bool = False,
) -> tuple[dict[str, Any], int]:
    from opsis.assemble import assemble_video, slice_preview_audio
    from opsis.contact_sheet import make_contact_sheet
    from opsis.metrics import METRICS_SCHEMA

    root, queue_info, board = load_queue(queue_dir)
    stage = str(queue_info.get("stage") or "video")
    shots = _queue_shots(queue_info, board)
    render_board = copy.deepcopy(board)
    render_board["shots"] = shots
    out = root / ("keyframes" if stage == "keyframes" else "renders")
    out.mkdir(parents=True, exist_ok=True)

    clips: dict[str, Path] = {}
    selected: dict[str, Any] = {}
    attempts: list[dict[str, Any]] = []
    metrics: list[dict[str, Any]] = []
    failed: list[str] = []
    missing: list[str] = []
    backends_used: list[str] = []
    workers: dict[str, Any] = {}

    for shot in shots:
        sid = str(shot["id"])
        receipt = _read(root / "done" / f"{sid}.json")
        good = bool(receipt)
        if not receipt:
            receipt = _read(root / "failed" / f"{sid}.json")
        path = _receipt_file(root, receipt) if receipt else None
        if path is not None and receipt.get("sha256") and sha256_file(path) != receipt["sha256"]:
            path = None
        if receipt:
            b = str(receipt.get("backend") or "mock")
            if b not in backends_used:
                backends_used.append(b)
            if receipt.get("worker_id"):
                workers[str(receipt["worker_id"])] = receipt.get("profile")
            metrics.extend(receipt.get("metrics") or [])
        rel = path.relative_to(out).as_posix() if path is not None else None
        for a in receipt.get("attempts") or []:
            item = dict(a)
            item["output"] = rel if rel and item.get("sha256") == receipt.get("sha256") else None
            attempts.append(item)
        if path is not None and (good or allow_best_effort):
            clips[sid] = path
        if not good or path is None:
            failed.append(sid)
        if sid not in clips:
            missing.append(sid)
        selected[sid] = {
            "output": rel,
            "status": "passed" if good and path is not None else ("failed" if path is not None else "missing"),
            "sha256": receipt.get("sha256") if path is not None else None,
            "worker_id": receipt.get("worker_id"),
            "model": receipt.get("model"),
            "fallback_5b": bool(receipt.get("fallback_5b")),
        }

    backend = backends_used[0] if len(backends_used) == 1 else ("mixed" if backends_used else "mock")
    metrics_doc = {
        "schema": METRICS_SCHEMA,
        "created_utc": utc_now(),
        "backend": backend,
        "quality": queue_info.get("quality"),
        "hardware": {"profile": "distributed"},
        "software": {"backend": backend},
        "shots": metrics,
        "workers": workers,
    }
    write_json(out / "metrics.json", metrics_doc)

    status = "passed" if not failed else ("best_effort" if allow_best_effort and not missing else "failed")
    burn = bool(burn_lyrics or queue_info.get("burn_lyrics"))
    extra: dict[str, Any] = {
        "distributed": True,
        "queue_id": queue_info.get("queue_id"),
        "failed_shots": failed,
        "preview": queue_info.get("preview"),
        "quality": queue_info.get("quality"),
        "burn_lyrics": burn,
        "allow_best_effort": bool(allow_best_effort),
        "storyboard": "../shots.json",
        "shot_order": [str(s["id"]) for s in board["shots"]],
        "backends": backends_used,
        "workers": workers,
        "run_settings": {
            "persona": None,
            "look": queue_info.get("look"),
        },
        "metrics": {
            "file": "metrics.json",
            "shots": [
                {k: e.get(k) for k in ("shot_id", "attempt", "status", "sec_per_it", "wall_s", "peak_vram_mb")}
                for e in metrics
            ],
        },
    }
    if stage == "keyframes":
        extra["kind"] = "keyframes"
        extra["keyframes"] = selected
        extra["generated"] = [sid for sid in clips]
        extra["skipped"] = []
    else:
        extra["selected_clips"] = selected

    manifest = build_manifest(
        status=status,
        shipped=False,
        attempts=attempts,
        backend=backend,
        profile=board.get("profile"),
        next_actions=[
            "Run opsis worker on this queue to render missing or failed shots, then run opsis queue finish."
        ] if failed else [],
        extra=extra,
    )

    if stage == "keyframes":
        if clips:
            make_contact_sheet(out, out=out / "contact-sheet.jpg", manifest=manifest, board=render_board)
            manifest["outputs"]["contact_sheet"] = "contact-sheet.jpg"
        manifest["shipped"] = not missing
        write_json(out / "manifest.json", manifest)
        return manifest, 0 if not missing else 3

    if missing:
        write_json(out / "manifest.json", manifest)
        _log(
            f"queue is not ready: {len(missing)} shot(s) unavailable "
            f"({', '.join(missing[:12])}{', ...' if len(missing) > 12 else ''}). "
            "Run opsis worker, then opsis queue finish."
        )
        return manifest, 3

    soundtrack: Path | None = None
    if audio is not None:
        soundtrack = Path(audio).expanduser()
        if not soundtrack.is_file():
            raise DistributedError(f"audio file not found: {soundtrack.name}")
    else:
        soundtrack = _inside(root, queue_info.get("audio"))
        if soundtrack is not None and not soundtrack.is_file():
            raise DistributedError("queued audio is missing; pass --audio to opsis queue finish")

    if soundtrack is not None:
        cache = out / ".opsis-run" / ("audio" + soundtrack.suffix.lower())
        _copy_atomic(soundtrack, cache)
        manifest["run_settings"] = {
            "audio": cache.relative_to(out).as_posix(),
            "audio_cache": cache.relative_to(out).as_posix(),
            "persona": None,
            "look": queue_info.get("look"),
        }

    # Keep ffmpeg's intermediate files, which contain absolute paths, off the shared folder.
    with tempfile.TemporaryDirectory(prefix="opsis-assemble-") as assembly_tmp:
        work = Path(assembly_tmp)
        preview_audio = soundtrack
        if queue_info.get("preview") is not None and soundtrack is not None:
            preview_audio = slice_preview_audio(
                soundtrack,
                shots,
                work / "preview-audio.wav",
                storyboard_ids=[s["id"] for s in board["shots"]],
            )

        assembled = assemble_video(
            render_board,
            clips,
            out / "final.mp4",
            audio=preview_audio,
            work_dir=work,
            attempts=attempts,
            manifest_path=out / "manifest.json",
            backend=backend,
            status=status,
            burn_lyrics=burn,
            contact_sheet=False,
        )
    manifest["outputs"] = dict(assembled.get("outputs") or {})
    manifest["outputs"]["video"] = "final.mp4"
    manifest["assembled"] = True
    manifest["audio_muxed"] = bool(assembled.get("audio_muxed"))
    manifest["lyrics"] = assembled.get("lyrics")
    make_contact_sheet(out, out=out / "contact-sheet.jpg", manifest=manifest, board=render_board)
    manifest["outputs"]["contact_sheet"] = "contact-sheet.jpg"
    manifest["shipped"] = True
    write_json(out / "manifest.json", manifest)
    return manifest, 0


# ---------------------------------------------------------------------------
# Local multi-GPU launcher
# ---------------------------------------------------------------------------

def _stop_children(children: list[subprocess.Popen[Any]]) -> None:
    """Terminate every worker process group, escalating to SIGKILL."""
    posix = os.name == "posix"

    def send(proc: subprocess.Popen[Any], sig: int) -> None:
        try:
            if posix:
                os.killpg(proc.pid, sig)
            elif proc.poll() is None:
                if sig == signal.SIGTERM:
                    proc.terminate()
                else:
                    proc.kill()
        except (ProcessLookupError, PermissionError, OSError):
            pass

    for proc in children:
        send(proc, signal.SIGTERM)
    deadline = time.monotonic() + 8.0
    for proc in children:
        try:
            proc.wait(timeout=max(0.0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            pass
    for proc in children:
        send(proc, getattr(signal, "SIGKILL", signal.SIGTERM))
        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            pass


def _seed_existing(
    root: Path,
    out: Path,
    board: dict[str, Any],
    *,
    stage: str,
    backend: str,
    resume: bool,
    rerender: str | None,
    overwrite: bool,
) -> set[str]:
    """Seed a multi-GPU queue with reusable outputs; return the reused shot ids."""
    queue_info = _read(root / "queue.json")
    reused: set[str] = set()
    shots = _queue_shots(queue_info, board)

    def seed(sid: str, src: Path, *, passed: bool = True) -> None:
        if stage == "keyframes":
            rel = f"keyframes/{sid}.png"
        else:
            rel = f"renders/shots/{sid}-a1.mp4"
        _copy_atomic(src, root / rel)
        receipt = {
            "schema": "opsis-receipt/1",
            "queue_id": queue_info.get("queue_id"),
            "shot_id": sid,
            "stage": stage,
            "status": "passed" if passed else "failed",
            "worker_id": None,
            "profile": None,
            "backend": backend,
            "model": None,
            "output": rel,
            "sha256": sha256_file(root / rel),
            "reused": True,
            "finished_utc": utc_now(),
            "attempts": [],
            "metrics": [],
        }
        write_json(root / ("done" if passed else "failed") / f"{sid}.json", receipt)
        reused.add(sid)

    if stage == "keyframes":
        from opsis.keyframes import validate_keyframe

        if not overwrite:
            for shot in shots:
                sid = str(shot["id"])
                src = out / f"{sid}.png"
                if src.is_file() and validate_keyframe(src)[0]:
                    seed(sid, src)
        return reused

    if resume or rerender is not None:
        from opsis.qa_loop import select_preview_shots
        from opsis.reuse import existing_clip
        from opsis.storyboard import prepare_board

        previous = _read(out / "manifest.json")
        forced: set[str] = set()
        if rerender is not None:
            chosen, _ = select_preview_shots(board, shot_ids=rerender if rerender else ",")
            forced = {str(s["id"]) for s in chosen}
        prepared, _ = prepare_board(
            board,
            storyboard_dir=root,
            look=queue_info.get("look"),
        )
        for shot in prepared["shots"]:
            sid = str(shot["id"])
            if sid not in set(queue_info.get("shot_ids") or []) or sid in forced:
                continue
            clip, state = existing_clip(previous, out, shot, prepared)
            if clip is None:
                continue
            if state == "passed":
                seed(sid, clip)
            elif not resume:
                seed(sid, clip, passed=False)
    return reused


def _export_multi(
    root: Path,
    out: Path,
    storyboard: Path,
    manifest: dict[str, Any],
    *,
    stage: str,
    reused: set[str],
) -> dict[str, Any]:
    """Copy finished multi-GPU results into the normal output directory."""
    from opsis.contact_sheet import clip_files, relative_location

    source = root / ("keyframes" if stage == "keyframes" else "renders")
    out.mkdir(parents=True, exist_ok=True)
    exported = copy.deepcopy(manifest)
    exported.pop("manifest_path", None)

    if stage == "keyframes":
        from opsis.keyframes import _record_location

        for sid, rec in (manifest.get("keyframes") or {}).items():
            if rec.get("status") == "passed" and rec.get("output"):
                dest = _copy_atomic(source / str(rec["output"]), out / f"{sid}.png")
                _record_location(storyboard.resolve().parent, sid, dest)
        exported["generated"] = [
            sid for sid, rec in (manifest.get("keyframes") or {}).items()
            if rec.get("status") == "passed" and sid not in reused
        ]
        exported["skipped"] = sorted(reused)
    else:
        (out / "shots").mkdir(parents=True, exist_ok=True)
        for sid, rec in (manifest.get("selected_clips") or {}).items():
            if not rec.get("output"):
                continue
            src = source / str(rec["output"])
            dest = out / str(rec["output"])
            # Remove older takes of this shot so later discovery cannot pick a stale one.
            for _, old in clip_files(out / "shots", sid):
                if old.resolve() != dest.resolve():
                    _unlink(old)
            _copy_atomic(src, dest)
        if manifest.get("shipped") and (source / "final.mp4").is_file():
            _copy_atomic(source / "final.mp4", out / "final.mp4")
        settings = exported.get("run_settings")
        if isinstance(settings, dict) and settings.get("audio_cache"):
            cache = source / str(settings["audio_cache"])
            if cache.is_file():
                _copy_atomic(cache, out / str(settings["audio_cache"]))

    if (source / "contact-sheet.jpg").is_file() and (manifest.get("outputs") or {}).get("contact_sheet"):
        _copy_atomic(source / "contact-sheet.jpg", out / "contact-sheet.jpg")
    if (source / "metrics.json").is_file():
        _copy_atomic(source / "metrics.json", out / "metrics.json")
    exported["storyboard"] = relative_location(storyboard, out)
    write_json(out / "manifest.json", exported)
    return exported


def run_multi_gpu(
    storyboard_path: str | Path,
    out_dir: str | Path,
    gpus: str | list[int],
    *,
    stage: str = "video",
    backend_name: str = "mock",
    profile: str | None = None,
    audio: str | Path | None = None,
    quality: str | None = None,
    shot_ids: str | list[str] | None = None,
    test_count: int | None = None,
    persona: str | None = None,
    look: str | None = None,
    max_attempts: int = 3,
    allow_best_effort: bool = False,
    burn_lyrics: bool = False,
    capable_only: bool = False,
    allow_5b_fallback: bool = False,
    overwrite: bool = False,
    resume: bool = False,
    rerender: str | None = None,
    unload_ollama: bool = True,
    ollama_url: str | None = None,
    restore_ollama: bool = True,
) -> tuple[dict[str, Any], int]:
    from opsis.reuse import restore_audio
    from opsis.vram import vram_handoff

    gpu_list = parse_gpus(gpus) if isinstance(gpus, str) else parse_gpus(",".join(str(g) for g in gpus))
    storyboard = Path(storyboard_path)
    out = Path(out_dir)
    root = out / ".multi-gpu-queue"
    incremental = bool(resume or rerender is not None)
    previous = _read(out / "manifest.json") if incremental else {}
    prev_settings = previous.get("run_settings") if isinstance(previous.get("run_settings"), dict) else {}

    board = validate_storyboard(load_json(storyboard))
    if audio is None:
        from opsis.reuse import require_assembly_audio, storyboard_declares_audio

        if storyboard_declares_audio(board):
            audio = require_assembly_audio(board, storyboard)
    if incremental:
        if quality is None and previous.get("quality"):
            quality = str(previous["quality"])
        if persona is None and prev_settings.get("persona"):
            persona = prev_settings["persona"]
        if look is None and prev_settings.get("look"):
            look = prev_settings["look"]
        burn_lyrics = burn_lyrics or bool(previous.get("burn_lyrics"))
        if rerender is not None and previous.get("allow_best_effort"):
            allow_best_effort = True
        if audio is None:
            audio, _ = restore_audio(previous, board, storyboard, out)
        prev_preview = previous.get("preview")
        if test_count is None and not shot_ids and isinstance(prev_preview, dict):
            ids = [str(x) for x in prev_preview.get("shot_ids") or []]
            if ids:
                shot_ids = ids
    if rerender is not None and (test_count is not None or shot_ids and not previous.get("preview")):
        raise DistributedError("--rerender cannot be used together with --test or --shots")

    # Validate every GPU before changing any output.
    for g in gpu_list:
        node_capabilities(profile, g, backend=backend_name)

    out.mkdir(parents=True, exist_ok=True)
    lock = out / ".multi-gpu.lock"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError as exc:
        raise DistributedError(
            "another multi-GPU run is using this output directory; "
            "if it stopped unexpectedly, remove .multi-gpu.lock and retry"
        ) from exc
    os.write(fd, str(os.getpid()).encode("ascii"))
    os.close(fd)

    children: list[subprocess.Popen[Any]] = []
    old_term = None

    def on_term(signum: int, frame: Any) -> None:
        raise KeyboardInterrupt

    try:
        if root.exists():
            shutil.rmtree(root)
        init_queue(
            storyboard,
            root,
            audio=audio,
            quality=quality,
            stage=stage,
            persona=persona,
            look=look,
            shot_ids=shot_ids,
            test_count=test_count,
            backend=backend_name,
            max_attempts=max_attempts,
            burn_lyrics=burn_lyrics,
        )
        _, queue_info, snapshot = load_queue(root)
        reused = _seed_existing(
            root, out, snapshot,
            stage=stage, backend=backend_name,
            resume=resume, rerender=rerender, overwrite=overwrite,
        )
        if reused:
            _log(f"reusing {len(reused)} existing {stage} shot(s)")

        env = dict(os.environ)
        package_parent = str(Path(__file__).resolve().parents[1])
        env["PYTHONPATH"] = package_parent + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        env["PYTHONUNBUFFERED"] = "1"

        if threading.current_thread() is threading.main_thread():
            old_term = signal.signal(signal.SIGTERM, on_term)

        pending = len(_queue_shots(queue_info, snapshot)) - len(reused)
        handoff = bool(unload_ollama and pending and backend_name != "mock")
        with vram_handoff(enabled=handoff, base_url=ollama_url, restore=restore_ollama):
            try:
                if pending:
                    for g in gpu_list:
                        cmd = [
                            sys.executable, "-m", "opsis", "worker", str(root.resolve()),
                            "--backend", backend_name,
                            "--gpu", str(g),
                        ]
                        if profile:
                            cmd.extend(["--profile", profile])
                        if capable_only:
                            cmd.append("--capable-only")
                        if allow_5b_fallback:
                            cmd.append("--allow-5b-fallback")
                        if ollama_url:
                            cmd.extend(["--ollama-url", ollama_url])
                        if handoff and backend_name != "mock":
                            # Parent owns restoration; keep strict per-shot unloading
                            # inside the worker without restoring between shots.
                            cmd.append("--no-restore-ollama")
                        else:
                            cmd.extend(["--no-unload-ollama", "--no-restore-ollama"])
                        kwargs: dict[str, Any] = {}
                        if os.name == "posix":
                            kwargs["start_new_session"] = True
                        proc = subprocess.Popen(
                            cmd,
                            env=env,
                            stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT,
                            text=True,
                            bufsize=1,
                            **kwargs,
                        )
                        children.append(proc)
                        _log(f"started worker on GPU {g}")

                def pump(proc: subprocess.Popen[Any], g: int) -> None:
                    assert proc.stdout is not None
                    try:
                        for line in proc.stdout:
                            line = line.rstrip()
                            if not line:
                                continue
                            if (
                                line.startswith("[opsis] worker-")
                                or "failed" in line.lower()
                                or "error" in line.lower()
                            ):
                                _log(f"GPU {g}: {line.removeprefix('[opsis] ')}")
                    except (OSError, ValueError):
                        pass

                threads = []
                for proc, g in zip(children, gpu_list):
                    t = threading.Thread(target=pump, args=(proc, g), daemon=True)
                    t.start()
                    threads.append(t)
                while any(proc.poll() is None for proc in children):
                    time.sleep(0.1)
                for t in threads:
                    t.join(timeout=2.0)
            except BaseException:
                _stop_children(children)
                raise
            finally:
                for proc in children:
                    if proc.stdout is not None and proc.poll() is not None:
                        try:
                            proc.stdout.close()
                        except OSError:
                            pass

        codes = [proc.returncode for proc in children]
        for g, code in zip(gpu_list, codes):
            if code not in (0, 3):
                _log(f"GPU {g}: worker exited with code {code}")
        _log("all GPU workers finished; assembling results")
        manifest, code = finish_queue(
            root,
            allow_best_effort=allow_best_effort,
            burn_lyrics=burn_lyrics,
        )
        exported = _export_multi(root, out, storyboard, manifest, stage=stage, reused=reused)
        if any(c not in (0, 3) for c in codes) and code == 0:
            code = 2
        return exported, code
    except KeyboardInterrupt:
        _stop_children(children)
        _log("multi-GPU run interrupted; all worker processes stopped")
        return {"ok": False, "error": "interrupted", "text": "[opsis] interrupted"}, 130
    finally:
        for proc in children:
            if proc.poll() is None:
                _stop_children([proc])
        if old_term is not None:
            signal.signal(signal.SIGTERM, old_term)
        _unlink(lock)
