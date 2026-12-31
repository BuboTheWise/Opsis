"""Generate one scene keyframe per shot with WanGP's native video image models."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from opsis import backends
from opsis.contact_sheet import auto_contact_sheet, read_manifest, relative_location
from opsis.hardware import apply_device_env, resolve_selection
from opsis.progress import batch_progress

from opsis.backends import is_real_backend
from opsis.provenance import build_manifest, redact_text, sha256_file, write_manifest
from opsis.schema import load_json, validate_storyboard
from opsis.vram import unload_ollama_models, vram_handoff

# Verified against Wan2GP v24.01 (339dd1d7e6927d17ec4f2ef5838bf043996b3b58).
# WanGP registers each defaults/<model_type>.json file under that file name.
TEXT_TO_IMAGE_MODEL = "qwen_image_2512_20B"
IMAGE_EDIT_MODEL = "qwen_image_edit_plus2_20B"
KEYFRAME_MODELS = (TEXT_TO_IMAGE_MODEL, IMAGE_EDIT_MODEL)
LOCATION_INDEX = ".opsis-keyframes.json"

SINGLE_FRAME_PROMPT = (
    "single cinematic film still, no split screen, no collage, no turnaround sheet, "
    "no plain studio backdrop"
)
ANTI_COLLAGE_NEGATIVE = (
    "split screen, collage, grid, multiple panels, turnaround sheet, character reference sheet, "
    "plain studio backdrop, grey studio background, duplicate person, illustration, "
    "text, watermark, blurry, low resolution"
)
SMALL_PROFILES = {"16gb", "nvidia-16g", "nvidia-12g", "amd-rocm-16g", "bc250-16g"}


def keyframe_resolution(board: dict[str, Any], profile: str | None = None) -> tuple[int, int]:
    w = int(board.get("width") or 1280)
    h = int(board.get("height") or 720)
    small = str(profile or board.get("profile") or "") in SMALL_PROFILES
    long_side = 832 if small else 1280
    if w >= h:
        width = long_side
        height = long_side * h / w
    else:
        height = long_side
        width = long_side * w / h

    def align(v: float) -> int:
        return max(64, int(round(v / 16.0)) * 16)

    return align(width), align(height)


def _basename(value: Any) -> str:
    text = str(value).replace(chr(92), "/")
    return Path(text).name or "unnamed"


def storyboard_base_dir(
    shot: dict[str, Any] | None = None, storyboard_dir: str | Path | None = None
) -> Path | None:
    """Directory that relative storyboard assets resolve against.

    Prefer the explicit storyboard directory, then the path recorded on the
    prepared shot. Never fall back to the process working directory: TUI jobs,
    detached workers, and queue snapshots often run from another folder.
    """
    if storyboard_dir is not None:
        return Path(storyboard_dir)
    recorded = ((shot or {}).get("_opsis") or {}).get("storyboard_dir")
    if recorded:
        return Path(str(recorded))
    return None


def resolve_storyboard_file(
    value: str | Path, storyboard_dir: str | Path | None
) -> Path | None:
    """Return an existing file for a storyboard-relative or absolute path."""
    try:
        path = Path(value).expanduser()
    except (OSError, ValueError, RuntimeError):
        return None
    candidates: list[Path] = []
    if path.is_absolute():
        candidates.append(path)
    elif storyboard_dir is not None:
        candidates.append(Path(storyboard_dir) / path)
    for candidate in candidates:
        try:
            if candidate.is_file():
                return candidate.resolve()
        except (OSError, ValueError, RuntimeError):
            continue
    return None


def resolve_prop_images(
    shot: dict[str, Any], storyboard_dir: str | Path | None = None
) -> tuple[list[Path], list[str]]:
    """Resolve per-shot prop images, returning existing files and missing basenames."""
    raw = shot.get("prop_images")
    if raw is None:
        return [], []
    if isinstance(raw, (str, Path)):
        items = [raw]
    elif isinstance(raw, (list, tuple)):
        items = list(raw)
    else:
        return [], ["invalid prop_images value"]
    base = storyboard_base_dir(shot, storyboard_dir)
    found: list[Path] = []
    missing: list[str] = []
    for item in items:
        if not isinstance(item, (str, Path)) or not str(item).strip():
            missing.append("invalid prop image")
            continue
        resolved = resolve_storyboard_file(item, base)
        if resolved is None:
            name = _basename(item)
            if name not in missing:
                missing.append(name)
        elif resolved not in found:
            found.append(resolved)
    return found, missing


def _ordinal(n: int) -> str:
    return {1: "first", 2: "second", 3: "third"}.get(n, f"{n}th")


def _keyframe_prop_plan(
    shot: dict[str, Any],
    board: dict[str, Any],
    storyboard_dir: str | Path | None,
) -> tuple[list[dict[str, Any]], list[Path], list[str], list[str], list[str]]:
    """Return declared prop refs, legacy paths, dropped ids, notes, and negatives."""
    from opsis.continuity import (
        _active_prop_state,
        _prop_reference_path,
        load_props_bible,
        props_bible_path,
    )
    from opsis.schema import load_props_bible_doc

    declared: list[dict[str, Any]] = []
    negatives: list[str] = []
    base = storyboard_base_dir(shot, storyboard_dir)
    props = shot.get("props") if isinstance(shot.get("props"), list) else []
    bible: dict[str, Any] = {}
    bible_dir = Path(base) if base is not None else None
    if props and base is not None:
        raw = load_props_bible(board, Path(base))
        if raw:
            try:
                bible, _warnings = load_props_bible_doc(raw)
            except Exception:
                bible = {"props": {}}
        bible_file = props_bible_path(board, Path(base))
        if bible_file is not None:
            bible_dir = bible_file.resolve().parent
    props_map = bible.get("props") if isinstance(bible.get("props"), dict) else {}
    ranked: list[tuple[int, int, dict[str, Any]]] = []
    for order, item in enumerate(props):
        if not isinstance(item, dict):
            continue
        prop_id = str(item.get("id") or "")
        prop = props_map.get(prop_id)
        if not isinstance(prop, dict) or bible_dir is None:
            continue
        state_name = item.get("state") if isinstance(item.get("state"), str) else None
        active_name, state = _active_prop_state(prop, state_name)
        state = state or {}
        rel = _prop_reference_path(prop, state)
        if not rel:
            continue
        ref_path = Path(rel)
        resolved = ref_path if ref_path.is_absolute() else bible_dir / ref_path
        if not resolved.is_file():
            continue
        role = item.get("role") if item.get("role") in {"hero", "supporting", "background"} else prop.get("tier")
        rank = 0 if role == "hero" else 1
        if isinstance(state.get("negative_prompt"), str) and state["negative_prompt"].strip():
            negatives.append(state["negative_prompt"].strip())
        ranked.append((rank, order, {
            "id": prop_id,
            "name": str(prop.get("name") or prop_id),
            "state": active_name,
            "grip": state.get("grip"),
            "path": resolved.resolve(),
        }))
    ranked.sort(key=lambda row: (row[0], row[1]))
    declared = [row[2] for row in ranked]
    declared_paths = {str(item["path"]) for item in declared}
    legacy, _missing = resolve_prop_images(shot, storyboard_dir)
    legacy_paths = [path for path in legacy if str(path) not in declared_paths]
    return declared, legacy_paths, [], [], negatives


def keyframe_settings(
    shot: dict[str, Any],
    board: dict[str, Any],
    *,
    profile: str | None = None,
    seed: int | None = None,
    storyboard_dir: str | Path | None = None,
) -> dict[str, Any]:
    from opsis.storyboard import _join_unique, merge_negative

    info = shot.get("_opsis") or {}
    persona = info.get("persona") or info.get("persona_requested")
    body_reference = info.get("reference_sheet")
    reference = info.get("portrait") or info.get("face_sheet") or body_reference
    scene_text = " ".join(
        str(shot.get(key) or "") for key in ("keyframe_prompt", "motion_prompt", "framing", "shot_type")
    ).lower()
    full_length = any(
        term in scene_text
        for term in ("full-length", "full length", "full body", "full-body", "wide shot", "head to toe", "head-to-toe")
    )
    scene = str(
        shot.get("composed_keyframe_prompt")
        or shot.get("keyframe_prompt")
        or shot.get("composed_prompt")
        or shot.get("motion_prompt")
        or "cinematic scene"
    )
    motion = str(shot.get("motion_prompt") or "")
    keyframe_text = shot.get("keyframe_prompt")
    parts = [scene]
    # A written keyframe prompt already carries the still. Append motion only
    # when that still text is missing, so prop details stay visible.
    if motion and not (isinstance(keyframe_text, str) and keyframe_text.strip()):
        if motion.strip() != scene.strip():
            parts.append(motion)
    parts.append("Photographic 35mm film still, one continuous full-frame scene with a detailed environment")
    parts.append(SINGLE_FRAME_PROMPT)
    declared_refs, legacy_paths, dropped, prop_notes, prop_negatives = _keyframe_prop_plan(
        shot, board, storyboard_dir
    )
    refs: list[str] = []
    persona_refs: list[str] = []
    if persona and reference:
        refs.append(str(Path(reference).resolve()))
        persona_refs.append(refs[0])
    prop_positions: list[str] = []
    kept_props = 0
    for item in declared_refs + [{"path": path, "legacy": True} for path in legacy_paths]:
        if kept_props >= 2:
            dropped.append(str(item.get("id") or Path(str(item["path"])).name))
            continue
        value = str(item["path"])
        if value not in refs:
            refs.append(value)
        kept_props += 1
        prop_positions.append(str(refs.index(value) + 1))
        if not item.get("legacy"):
            item["index"] = refs.index(value) + 1
    if (
        persona
        and reference
        and full_length
        and body_reference
        and Path(body_reference).is_file()
        and str(Path(body_reference).resolve()) not in refs
        and len(refs) < 3
    ):
        body = str(Path(body_reference).resolve())
        refs.append(body)
        persona_refs.append(body)
    if dropped:
        info = dict(shot.get("_opsis") or {})
        info["prop_refs_dropped"] = dropped
        shot["_opsis"] = info
    if persona:
        if (declared_refs or legacy_paths) and persona_refs:
            parts.insert(
                0,
                "Create a new scene featuring the same person shown in the first reference image. "
                "Use the first reference image only for the person's identity, face, and hair. "
                "Show this person once, placed naturally inside the following scene",
            )
        else:
            parts.insert(
                0,
                "Create a new scene featuring the same person shown in the reference image. "
                "Use the reference only for the person's identity, face, and hair. "
                "Show this person once, placed naturally inside the following scene",
            )
    insert_at = 1 if persona else 0
    for item in declared_refs:
        if "index" not in item:
            continue
        state = item.get("state")
        label = f"{item['name']} ({state})" if state else str(item["name"])
        parts.insert(
            insert_at,
            f"Image {item['index']} shows {label}: match its silhouette and colors.",
        )
        insert_at += 1
        grip = item.get("grip")
        if isinstance(grip, str) and grip.strip() and grip.strip().lower() not in " ".join(parts).lower():
            parts.append(grip.strip())
    legacy_kept = [path for path in legacy_paths if str(path) in refs]
    if legacy_kept:
        labels = [f"the {_ordinal(refs.index(str(path)) + 1)} reference image" for path in legacy_kept]
        joined = labels[0] if len(labels) == 1 else ", ".join(labels[:-1]) + " and " + labels[-1]
        noun = "prop" if len(labels) == 1 else "props"
        parts.insert(
            insert_at,
            f"Match the exact design of the {noun} shown in {joined}, "
            "and place the prop naturally inside the new scene without copying the reference background",
        )
    prompt = _join_unique([" ".join(p.split()) for p in parts]) + "."
    del prop_notes
    negative = merge_negative(
        shot.get("composed_negative_prompt")
        or shot.get("negative_prompt")
        or board.get("negative_prompt")
        or board.get("negative_prompt_default"),
        *prop_negatives,
        ANTI_COLLAGE_NEGATIVE,
    )
    width, height = keyframe_resolution(board, profile)
    settings: dict[str, Any] = {
        "model_type": IMAGE_EDIT_MODEL if refs else TEXT_TO_IMAGE_MODEL,
        "prompt": prompt,
        "negative_prompt": negative,
        "resolution": f"{width}x{height}",
        "image_mode": 1,
        "image_prompt_type": "",
        "video_prompt_type": "",
        "audio_prompt_type": "",
        "multi_prompts_gen_type": "FG",
        "prompt_enhancer": "",
        "seed": int(shot.get("seed") or 0) if seed is None else int(seed),
        "guidance_scale": 4.0,
        "guidance_phases": 1,
        "num_inference_steps": 30,
        "batch_size": 1,
    }
    if refs:
        # "I" means the reference images are people/objects. Unlike "KI",
        # it keeps the requested storyboard aspect ratio.
        remove_bg = 0
        if kept_props:
            remove_bg = _prop_ref_remove_background(board)
        settings.update({
            "image_refs": refs,
            "video_prompt_type": "I",
            "remove_background_images_ref": remove_bg,
        })
    return settings


def _prop_ref_remove_background(board: dict[str, Any]) -> int:
    """1 removes prop-reference backgrounds. Env overrides the storyboard."""
    raw = os.environ.get("OPSIS_PROP_REF_REMOVE_BG", "").strip()
    if raw == "0":
        return 0
    if raw == "1":
        return 1
    if board.get("prop_ref_remove_background") is False:
        return 0
    return 1


def verify_wangp_model(wangp_dir: Path, model: str) -> None:
    if model not in KEYFRAME_MODELS:
        raise ValueError(f"unverified WanGP keyframe model: {model}")
    definition = Path(wangp_dir) / "defaults" / f"{model}.json"
    if not definition.is_file():
        raise ValueError(
            f"WanGP model {model} was not found in the installed WanGP defaults. "
            "Install the WanGP version pinned by Opsis with ./bootstrap.sh."
        )


def validate_keyframe(path: Path) -> tuple[bool, str]:
    path = Path(path)
    if not path.is_file():
        return False, "keyframe is missing"
    if path.stat().st_size == 0:
        return False, "keyframe is empty"
    try:
        proc = subprocess.run(
            [
                "ffmpeg", "-v", "error", "-nostdin", "-i", str(path),
                "-frames:v", "1", "-vf", "scale=64:36,format=gray",
                "-f", "rawvideo", "-pix_fmt", "gray", "-",
            ],
            check=False, capture_output=True, timeout=60,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, f"cannot decode keyframe: {exc.__class__.__name__}"
    if proc.returncode != 0 or not proc.stdout:
        return False, "keyframe is not a readable image"
    from opsis.qa import _frame_is_black

    if _frame_is_black(proc.stdout):
        return False, "keyframe is black"
    return True, "ok"


def _convert_png(src: Path, dest: Path) -> None:
    proc = subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error", "-nostdin", "-i", str(src),
            "-frames:v", "1", "-map_metadata", "-1", "-f", "image2", "-c:v", "png", str(dest),
        ],
        check=False, capture_output=True, text=True, timeout=120,
    )
    if proc.returncode != 0 or not dest.is_file():
        raise RuntimeError(proc.stderr.strip() or "could not convert keyframe to PNG")


def _images(root: Path) -> list[Path]:
    if not root.is_dir():
        return []
    return [
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
    ]


def _snapshot(root: Path) -> dict[Path, tuple[int, int]]:
    result = {}
    for p in _images(root):
        try:
            st = p.stat()
            result[p.resolve()] = (st.st_mtime_ns, st.st_size)
        except OSError:
            pass
    return result


def _render_wangp(
    engine: backends.WanGPCliBackend,
    settings: dict[str, Any],
    sid: str,
    out: Path,
    work: Path,
) -> Path:
    wgp = engine.wangp_dir / "wgp.py"
    if not wgp.is_file():
        raise RuntimeError("WanGP not found; run ./bootstrap.sh")
    verify_wangp_model(engine.wangp_dir, str(settings["model_type"]))
    generated = work / "generated"
    generated.mkdir(parents=True, exist_ok=True)
    logs = out / ".wangp"
    logs.mkdir(parents=True, exist_ok=True)
    queue = logs / f"{sid}.wangp.json"
    queue.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    cmd = [engine.python_exe, str(wgp.resolve())]
    profile = backends.mmgp_profile_for(engine.env)
    if profile is not None:
        cmd.extend(["--profile", profile])
    cmd.extend(["--process", str(queue.resolve()), "--output-dir", str(generated.resolve())])
    env = dict(engine.env) if engine.env is not None else dict(os.environ)
    env.setdefault("PYTHONUNBUFFERED", "1")
    if os.environ.get("OPSIS_ALLOW_COMPILE", "").strip() not in {"1", "true", "yes"}:
        env.setdefault("TORCHINDUCTOR_CUDAGRAPHS", "0")
        env.setdefault("TORCH_COMPILE_DISABLE", "1")
    fallback_root = engine.wangp_dir / "outputs"
    before = _snapshot(fallback_root)
    captured: list[str] = []
    stream = os.environ.get("OPSIS_QUIET", "").strip() not in {"1", "true", "yes"}
    try:
        proc = backends.run_in_process_group(
            cmd,
            cwd=str(engine.wangp_dir.resolve()),
            env=env,
            timeout=backends.shot_timeout_s(),
            stream=stream,
            capture=captured,
            capture_t0=time.time(),
        )
    finally:
        if captured:
            (logs / f"{sid}.wangp.log").write_text(redact_text("\n".join(captured)) + "\n", encoding="utf-8")
    log_text = "\n".join(captured)
    unknown = backends.unknown_wangp_model(log_text)
    if unknown is not None:
        raise UnknownKeyframeModel(f"WanGP unknown model type: {unknown}")
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or log_text or f"WanGP exited with code {proc.returncode}")[-400:]
        raise RuntimeError(redact_text(detail))
    candidates = _images(generated)
    if not candidates:
        candidates = [
            p for p in _images(fallback_root)
            if before.get(p.resolve()) != (p.stat().st_mtime_ns, p.stat().st_size)
        ]
    if not candidates:
        raise RuntimeError("WanGP finished but no keyframe image was found")
    candidates.sort(key=lambda p: p.stat().st_mtime_ns, reverse=True)
    return candidates[0]


class UnknownKeyframeModel(RuntimeError):
    pass


def _mock_image(dest: Path, settings: dict[str, Any]) -> Path:
    width, height = (int(x) for x in str(settings["resolution"]).split("x"))
    # Keep mock generation fast while preserving the requested aspect ratio.
    scale = min(1.0, 320 / max(width, height))
    width = max(16, int(width * scale) // 2 * 2)
    height = max(16, int(height * scale) // 2 * 2)
    proc = subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error", "-nostdin",
            "-f", "lavfi", "-i", f"testsrc2=size={width}x{height}:rate=1",
            "-frames:v", "1", "-f", "image2", "-c:v", "png", str(dest),
        ],
        check=False, capture_output=True, text=True, timeout=60,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or "mock keyframe generation failed")
    return dest


def _record_location(storyboard_dir: Path, sid: str, path: Path) -> None:
    """Make keyframes written to a custom --out-dir discoverable by opsis produce."""
    index_path = storyboard_dir / LOCATION_INDEX
    index = read_manifest(index_path)
    locations = index.get("shots") if isinstance(index.get("shots"), dict) else {}
    default = storyboard_dir / "keyframes" / f"{sid}.png"
    if path.resolve() == default.resolve():
        if sid not in locations:
            return
        locations.pop(sid, None)
    else:
        locations[sid] = relative_location(path, storyboard_dir)
    if locations:
        write_manifest({"shots": locations}, index_path)
    elif index_path.exists():
        index_path.unlink()


def shot_needs_keyframe(shot: dict[str, Any]) -> bool:
    """I2V and lip-sync shots need a start still. Continuations reuse the previous clip."""
    from opsis.scenes import is_continuation_shot

    if is_continuation_shot(shot):
        return False
    mode = str(shot.get("mode") or "i2v")
    return mode in {"i2v", "s2v"} or bool(shot.get("lip_sync"))


def missing_keyframe_ids(
    board: dict[str, Any],
    storyboard_dir: str | Path,
    shot_ids: list[str] | None = None,
) -> list[str]:
    """Return i2v/s2v shot ids whose start keyframe is not on disk."""
    from opsis.backends import attach_shot_media

    wanted = set(shot_ids) if shot_ids is not None else None
    missing: list[str] = []
    base = Path(storyboard_dir)
    for shot in board.get("shots") or []:
        sid = str(shot.get("id") or "")
        if wanted is not None and sid not in wanted:
            continue
        if not shot_needs_keyframe(shot):
            continue
        probe = dict(shot)
        probe["_opsis"] = dict(shot.get("_opsis") or {})
        probe["_opsis"]["storyboard_dir"] = str(base)
        notes = attach_shot_media(probe, board, base)
        if not notes.get("image_start"):
            missing.append(sid)
    return missing


def keyframes_command(storyboard: str | Path, missing: list[str] | None = None) -> str:
    name = Path(storyboard).name
    cmd = f"opsis keyframes {name} --backend wangp-cli"
    if missing:
        tokens = ",".join(sid.rsplit("-", 1)[-1] for sid in missing)
        cmd += f" --shots {tokens}"
    return cmd


def note_missing_keyframe_fallback(shot: dict[str, Any], quality: str | None = None) -> None:
    """Record a missing start image on the shot so the manifest can show it."""
    from opsis.backends import i2v_t2v_fallback, wangp_model_type_for

    notes = shot.get("_attachment_notes")
    if not isinstance(notes, dict):
        notes = {}
        shot["_attachment_notes"] = notes
    if notes.get("image_start") or (shot.get("_attachments") or {}).get("image_start"):
        return
    story_dir = (shot.get("_opsis") or {}).get("storyboard_dir")
    if story_dir:
        from opsis.backends import attach_shot_media

        attach_shot_media(shot, {"_storyboard_dir": story_dir}, Path(story_dir))
        notes = shot.get("_attachment_notes") or notes
        if notes.get("image_start"):
            return
    if shot.get("_continuation"):
        return
    if not shot_needs_keyframe(shot) and not shot.get("_chained_scene"):
        return
    try:
        model_type = wangp_model_type_for(shot, quality)
    except Exception:  # noqa: BLE001
        model_type = str(shot.get("model") or "i2v")
    fallback = i2v_t2v_fallback(model_type, None) or model_type
    notes["model_fallback"] = {
        "from": model_type,
        "to": fallback,
        "reason": "no image_start",
    }


def missing_keyframe_error(storyboard: str | Path, missing: list[str]) -> dict[str, Any]:
    command = keyframes_command(storyboard, missing)
    listed = ", ".join(missing)
    return {
        "ok": False,
        "error": (
            f"i2v shots are missing keyframes: {listed}. "
            f"Generate them first: {command}. "
            "Pass --allow-t2v-fallback only if you intend to render without identity anchors."
        ),
        "missing_keyframes": list(missing),
        "next_actions": [command, "Or rerun with --allow-t2v-fallback to render without keyframes."],
        "human_command": command,
        "next_command": command,
    }


def _atomic_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    _atomic_bytes(path, (json.dumps(payload, indent=2) + "\n").encode("utf-8"))


def _normalized_bible(board: dict[str, Any], storyboard_dir: Path) -> tuple[dict[str, Any], Path | None]:
    from opsis.continuity import load_props_bible, props_bible_path
    from opsis.schema import load_props_bible_doc

    raw = load_props_bible(board, storyboard_dir)
    bible_file = props_bible_path(board, storyboard_dir)
    if not raw:
        return {"props": {}}, bible_file
    try:
        bible, _warnings = load_props_bible_doc(raw)
    except Exception:  # noqa: BLE001
        bible = {"props": {}}
    return bible, bible_file


def _shot_prop_entries(shot: dict[str, Any], bible: dict[str, Any]) -> list[dict[str, Any]]:
    props_map = bible.get("props") if isinstance(bible.get("props"), dict) else {}
    entries: list[dict[str, Any]] = []
    for item in shot.get("props") or []:
        if not isinstance(item, dict):
            continue
        prop_id = str(item.get("id") or "")
        prop = props_map.get(prop_id)
        if not isinstance(prop, dict):
            continue
        role = item.get("role") if item.get("role") in {"hero", "supporting", "background"} else prop.get("tier")
        entries.append({"id": prop_id, "state": item.get("state"), "role": role, "prop": {**prop, "id": prop_id}})
    return entries


def _gate_enabled(shot: dict[str, Any], bible: dict[str, Any], prop_qa: bool | None) -> bool:
    if prop_qa is False:
        return False
    entries = _shot_prop_entries(shot, bible)
    if not entries:
        return False
    if prop_qa is True:
        return True
    return any(entry.get("role") == "hero" for entry in entries)


def _prop_ref_file(entry: dict[str, Any], bible_file: Path | None) -> Path | None:
    from opsis.continuity import _active_prop_state, _prop_reference_path

    if bible_file is None:
        return None
    state_name = entry.get("state") if isinstance(entry.get("state"), str) else None
    _name, state = _active_prop_state(entry["prop"], state_name)
    rel = _prop_reference_path(entry["prop"], state)
    if not rel:
        return None
    path = Path(rel)
    resolved = path if path.is_absolute() else bible_file.parent / path
    return resolved if resolved.is_file() else None


def _attempt_score(results: list[dict[str, Any]]) -> tuple[int, float]:
    failed = any(item.get("status") == "failed" for item in results)
    similarities = [
        float(item["similarity"])
        for item in results
        if isinstance(item.get("similarity"), (int, float))
    ]
    minimum = min(similarities) if similarities else -1.0
    return (0 if failed else 1, minimum)


def _render_gate_attempt(
    shot: dict[str, Any],
    board: dict[str, Any],
    *,
    seed: int,
    dest: Path,
    out: Path,
    storyboard_dir: Path,
    backend_name: str,
    engine: backends.WanGPCliBackend | None,
    profile: str | None,
) -> None:
    settings = keyframe_settings(shot, board, profile=profile, seed=seed, storyboard_dir=storyboard_dir)
    with tempfile.TemporaryDirectory(prefix=".keyframe-gate-", dir=str(out)) as tmp:
        work = Path(tmp)
        if backend_name == "mock":
            source = _mock_image(work / "mock.png", settings)
        else:
            assert engine is not None
            source = _render_wangp(engine, settings, str(shot["id"]), out, work)
        converted = work / "converted.png"
        _convert_png(source, converted)
        ok, reason = validate_keyframe(converted)
        if not ok:
            raise RuntimeError(reason)
        os.replace(converted, dest)


def _run_prop_qa_gate(
    board: dict[str, Any],
    selected: list[dict[str, Any]],
    records: dict[str, Any],
    *,
    out: Path,
    storyboard_dir: Path,
    backend_name: str,
    engine: backends.WanGPCliBackend | None,
    profile: str | None,
    prop_qa: bool | None,
    overwrite: bool,
    save,
) -> None:
    from opsis import prop_qa as prop_qa_mod

    if prop_qa is False:
        return
    bible, bible_file = _normalized_bible(board, storyboard_dir)
    gated = [shot for shot in selected if _gate_enabled(shot, bible, prop_qa)]
    if not gated:
        return
    try:
        for shot in gated:
            sid = str(shot["id"])
            dest = out / f"{sid}.png"
            record = records.get(sid) if isinstance(records.get(sid), dict) else {}
            existing = record.get("prop_qa") if isinstance(record.get("prop_qa"), dict) else None
            if (
                not overwrite
                and existing
                and existing.get("status") in {"passed", "failed", "skipped"}
                and dest.is_file()
            ):
                continue
            if not dest.is_file():
                continue
            shot_dir = out / "prop-qa" / sid
            if overwrite and shot_dir.exists():
                for child in shot_dir.iterdir():
                    child.unlink()
            entries = _shot_prop_entries(shot, bible)
            base_seed = int(record.get("seed") or shot.get("seed") or 0)
            attempts: list[dict[str, Any]] = []
            for number in range(1, 4):
                image_path = shot_dir / f"attempt-{number}.png"
                json_path = shot_dir / f"attempt-{number}.json"
                if image_path.is_file() and json_path.is_file():
                    try:
                        saved = json.loads(json_path.read_text(encoding="utf-8"))
                    except (OSError, ValueError):
                        saved = None
                    if isinstance(saved, dict) and saved.get("results") is not None:
                        attempts.append(saved)
                        if not any(item.get("status") == "failed" for item in saved.get("results") or []):
                            break
                        continue
                seed = base_seed + (number - 1)
                if number == 1:
                    _atomic_bytes(image_path, dest.read_bytes())
                else:
                    rendered = shot_dir / f"attempt-{number}.render.png"
                    _render_gate_attempt(
                        shot,
                        board,
                        seed=seed,
                        dest=rendered,
                        out=out,
                        storyboard_dir=storyboard_dir,
                        backend_name=backend_name,
                        engine=engine,
                        profile=profile,
                    )
                    _atomic_bytes(image_path, rendered.read_bytes())
                    rendered.unlink(missing_ok=True)
                results = []
                for entry in entries:
                    ref = _prop_ref_file(entry, bible_file)
                    if ref is None:
                        results.append({
                            "prop_id": entry["id"],
                            "state": entry.get("state"),
                            "status": "skipped",
                            "reason": "PROP_QA_UNAVAILABLE",
                            "detail": "reference image missing",
                        })
                        continue
                    results.append(prop_qa_mod.check_prop(
                        image_path,
                        entry["prop"],
                        ref,
                        state=entry.get("state") if isinstance(entry.get("state"), str) else None,
                    ))
                passed = not any(item.get("status") == "failed" for item in results)
                payload = {
                    "attempt": number,
                    "seed": seed,
                    "results": results,
                    "passed": passed,
                }
                _atomic_json(json_path, payload)
                attempts.append(payload)
                save("running")
                if passed:
                    break
            if not attempts:
                continue
            best = attempts[0]
            best_score = _attempt_score(list(best.get("results") or []))
            for candidate in attempts[1:]:
                score = _attempt_score(list(candidate.get("results") or []))
                if score > best_score:
                    best = candidate
                    best_score = score
            best_image = shot_dir / f"attempt-{int(best['attempt'])}.png"
            if best_image.is_file():
                tmp = dest.with_name(dest.name + ".tmp")
                tmp.write_bytes(best_image.read_bytes())
                os.replace(tmp, dest)
            statuses = [item.get("status") for item in best.get("results") or []]
            if any(status == "failed" for status in statuses):
                gate_status = "failed"
            elif statuses and all(status == "skipped" for status in statuses):
                gate_status = "skipped"
            else:
                gate_status = "passed"
            record = dict(records.get(sid) or {})
            record["prop_qa"] = {
                "status": gate_status,
                "attempts": len(attempts),
                "best_attempt": int(best["attempt"]),
                "results": list(best.get("results") or []),
            }
            records[sid] = record
            save("running")
    finally:
        prop_qa_mod.release()


def generate_keyframes(
    storyboard_path: str | Path,
    out_dir: str | Path | None = None,
    *,
    backend_name: str | None = None,
    shot_ids: str | list[str] | None = None,
    test_count: int | None = None,
    persona: str | None = None,
    look: str | None = None,
    profile: str | None = None,
    gpu: str | int | None = None,
    overwrite: bool = False,
    unload_ollama: bool = True,
    ollama_url: str | None = None,
    restore_ollama: bool = True,
    max_attempts: int = 2,
    shard: str | None = None,
    prop_qa: bool | None = None,
) -> tuple[dict[str, Any], int]:
    from opsis.qa_loop import select_preview_shots
    from opsis.storyboard import prepare_board

    board_path = Path(storyboard_path)
    storyboard_dir = board_path.resolve().parent
    board = validate_storyboard(load_json(board_path))
    board, persona_report = prepare_board(board, storyboard_dir=storyboard_dir, persona=persona, look=look)
    selected, preview = select_preview_shots(board, test_count=test_count, shot_ids=shot_ids)
    shard_pair = None
    if shard is not None:
        from opsis.distributed import parse_shard, shard_shots

        shard_pair = parse_shard(shard)
        shard_ids = {str(s["id"]) for s in shard_shots(board["shots"], shard_pair)}
        selected = [s for s in selected if str(s["id"]) in shard_ids]
    name = backend_name or "wangp-cli"
    if name == "auto":
        name = "wangp-cli"
    if name != "auto":
        if not is_real_backend(name) and name != "mock":
            raise ValueError(f"keyframes backend {name!r} must be mock, a real backend (wangp-cli, wangp-mcp, comfyui), or auto")

    out = Path(out_dir) if out_dir is not None else storyboard_dir / "keyframes"
    out.mkdir(parents=True, exist_ok=True)
    previous = read_manifest(out / "manifest.json")
    prev_records = previous.get("keyframes") if isinstance(previous.get("keyframes"), dict) else {}

    for shot in board["shots"]:
        sid = str(shot["id"])
        if Path(sid).name != sid or sid in {".", ".."}:
            raise ValueError(f"invalid shot id: {sid}")

    skipped: list[str] = []
    pending: list[dict[str, Any]] = []
    for shot in selected:
        sid = str(shot["id"])
        dest = out / f"{sid}.png"
        prev = prev_records.get(sid) if isinstance(prev_records.get(sid), dict) else None
        from opsis.staleness import keyframe_input_hash, keyframe_is_stale

        stale = keyframe_is_stale(shot, board, prev, dest)
        if not overwrite and dest.is_file() and validate_keyframe(dest)[0] and not stale:
            skipped.append(sid)
        else:
            pending.append(shot)

    listing = ", ".join(str(s["id"]) for s in pending) if pending else "none"
    print(
        f"[opsis] reusing {len(skipped)} existing keyframe(s); generating {len(pending)} keyframe(s): {listing}",
        file=sys.stderr, flush=True,
    )

    selection: dict[str, Any] = {}
    engine: backends.WanGPCliBackend | None = None
    if pending and name == "wangp-cli":
        selection = resolve_selection(profile=profile, gpu=gpu, use_config=True)
        engine = backends.WanGPCliBackend(env=apply_device_env(selection), work_dir=out)
        if not (engine.wangp_dir / "wgp.py").is_file():
            raise RuntimeError("WanGP not found; run ./bootstrap.sh")
        for shot in pending:
            _, missing_props = resolve_prop_images(shot, storyboard_dir)
            if missing_props:
                continue
            model = str(keyframe_settings(shot, board, storyboard_dir=storyboard_dir)["model_type"])
            verify_wangp_model(engine.wangp_dir, model)

    records: dict[str, Any] = {}
    for shot in board["shots"]:
        sid = str(shot["id"])
        dest = out / f"{sid}.png"
        if sid in prev_records and isinstance(prev_records[sid], dict):
            records[sid] = dict(prev_records[sid])
        elif dest.is_file():
            records[sid] = {"output": dest.name, "status": "passed"}

    for sid in skipped:
        dest = out / f"{sid}.png"
        rec = dict(records.get(sid) or {})
        shot = next(item for item in board["shots"] if str(item["id"]) == sid)
        rec.update({
            "output": dest.name,
            "status": "passed",
            "sha256": sha256_file(dest),
            "prompt_hash": keyframe_input_hash(shot, board),
        })
        rec.pop("error", None)
        records[sid] = rec
        _record_location(storyboard_dir, sid, dest)

    def save(status: str, vram: dict[str, Any] | None = None, final: bool = False) -> dict[str, Any]:
        failed = [
            str(s["id"]) for s in board["shots"]
            if (records.get(str(s["id"])) or {}).get("status") == "failed"
        ]
        outputs: dict[str, Any] = {}
        for s in board["shots"]:
            sid = str(s["id"])
            dest = out / f"{sid}.png"
            if dest.is_file():
                outputs[dest.name] = {"sha256": sha256_file(dest), "bytes": dest.stat().st_size}
        manifest = build_manifest(
            status=status,
            shipped=status == "passed",
            attempts=[],
            outputs=outputs,
            backend=name,
            profile=board.get("profile"),
            next_actions=[
                f"Regenerate failed keyframes: opsis keyframes {board_path.name} --shots {','.join(failed)} --overwrite"
            ] if failed else [],
            extra={
                "kind": "keyframes",
                "storyboard": relative_location(board_path, out),
                "shot_order": [str(s["id"]) for s in board["shots"]],
                "keyframes": records,
                "failed_shots": failed,
                "generated": generated_ids,
                "skipped": skipped,
                "preview": preview,
                "personas": persona_report,
                "vram": vram or {},
            },
        )
        if shard_pair:
            from opsis.distributed import write_json

            label = f"shard-{shard_pair[0]}-of-{shard_pair[1]}"
            ids = [str(s["id"]) for s in selected]
            manifest["shard"] = {"index": shard_pair[0], "count": shard_pair[1], "shot_ids": ids}
            manifest["keyframes"] = {sid: records[sid] for sid in ids if sid in records}
            manifest["failed_shots"] = [sid for sid in failed if sid in set(ids)]
            manifest["outputs"] = {
                f"{sid}.png": outputs[f"{sid}.png"] for sid in ids if f"{sid}.png" in outputs
            }
            if final and ids:
                from opsis.contact_sheet import Tile, render_tiles

                try:
                    sheet = f"contact-sheet-{label}.jpg"
                    tiles = [
                        Tile(
                            sid,
                            out / f"{sid}.png" if (out / f"{sid}.png").is_file() else None,
                            "image",
                            failed=(records.get(sid) or {}).get("status") == "failed",
                        )
                        for sid in ids
                    ]
                    aspect = float(board.get("width") or 16) / float(board.get("height") or 9)
                    render_tiles(tiles, out / sheet, aspect=aspect)
                    manifest["outputs"]["contact_sheet"] = sheet
                except Exception as exc:  # noqa: BLE001
                    manifest["contact_sheet_warning"] = redact_text(str(exc))[:300]
            return write_json(out / f"{label}.json", manifest) and read_manifest(out / f"{label}.json")
        if final:
            auto_contact_sheet(manifest, out, out, board=board)
            if any(isinstance(shot, dict) and shot.get("props") for shot in board.get("shots") or []):
                try:
                    from opsis.contact_sheet import make_prop_review

                    review = make_prop_review(out, board, manifest)
                    if review is not None:
                        manifest.setdefault("outputs", {})["prop_review"] = review.name
                except Exception as exc:  # noqa: BLE001
                    manifest["prop_review_warning"] = redact_text(str(exc))[:300]
        write_manifest(manifest, out / "manifest.json")
        return manifest

    generated_ids: list[str] = []
    run_failed: list[str] = []
    progress = batch_progress(
        "keyframe", [str(s["id"]) for s in selected], [str(s["id"]) for s in pending]
    )
    try:
        from opsis.ui_state import emit_item, emit_targets

        emit_targets([str(s["id"]) for s in pending])
        for sid in skipped:
            dest = out / f"{sid}.png"
            emit_item(sid, "reused", stage="keyframes", artifact=str(dest) if dest.is_file() else None)
    except Exception:  # noqa: BLE001
        pass
    strict = bool(selection.get("strict_ollama_handoff"))
    handoff = bool(pending) and unload_ollama and name == "wangp-cli"
    active_profile = profile or selection.get("profile") or board.get("profile")

    with vram_handoff(enabled=handoff, base_url=ollama_url, restore=restore_ollama) as vram_report:
        stop_unknown = False
        for shot in pending:
            sid = str(shot["id"])
            progress.begin(sid)
            attempted = False
            dest = out / f"{sid}.png"
            info = shot.get("_opsis") or {}
            old = records.get(sid) or {}
            generation = int(old.get("generation") or 0)
            error = ""
            success = False
            settings: dict[str, Any] = {}
            prop_paths, missing_props = resolve_prop_images(shot, storyboard_dir)
            if stop_unknown:
                error = "not rendered because WanGP reported an unknown model"
            elif name == "wangp-cli" and (info.get("persona") or info.get("persona_requested")) and not (info.get("portrait") or info.get("face_sheet")):
                error = (
                    f"persona {info.get('persona_requested') or info.get('persona')} has no reference image; "
                    "run opsis persona pull <name> or import the persona with its face sheet"
                )
            elif missing_props:
                error = (
                    f"prop reference image not found: {', '.join(missing_props)}; "
                    "check prop_images relative to the storyboard directory"
                )
            else:
                for attempt in range(1, max_attempts + 1):
                    if strict and handoff:
                        unload_ollama_models(base_url=ollama_url)
                    seed = int(shot.get("seed") or 0) + 9973 * (generation + attempt - 1)
                    settings = keyframe_settings(
                        shot, board, profile=str(active_profile) if active_profile else None, seed=seed,
                        storyboard_dir=storyboard_dir,
                    )
                    attempted = True
                    progress.start(
                        sid, attempt, name,
                        settings["model_type"] if name == "wangp-cli" else None,
                        seed=seed,
                        error=error if attempt > 1 and error else None,
                    )
                    try:
                        with tempfile.TemporaryDirectory(prefix=".keyframe-", dir=str(out)) as tmp:
                            work = Path(tmp)
                            if name == "mock":
                                source = _mock_image(work / "mock.png", settings)
                            else:
                                assert engine is not None
                                source = _render_wangp(engine, settings, sid, out, work)
                            converted = work / "converted.png"
                            _convert_png(source, converted)
                            ok, reason = validate_keyframe(converted)
                            if not ok:
                                raise RuntimeError(reason)
                            os.replace(converted, dest)
                        success = True
                        break
                    except UnknownKeyframeModel as exc:
                        error = str(exc)
                        stop_unknown = True
                        break
                    except subprocess.TimeoutExpired:
                        error = "WanGP timed out while generating the keyframe"
                    except (RuntimeError, OSError, ValueError) as exc:
                        error = redact_text(str(exc))
            if success:
                generated_ids.append(sid)
                records[sid] = {
                    "output": dest.name,
                    "status": "passed",
                    "sha256": sha256_file(dest),
                    "model_type": settings.get("model_type") if name == "wangp-cli" else "mock",
                    "reference": ("portrait" if info.get("portrait") else "face_sheet") if (
                        (info.get("persona") or info.get("persona_requested"))
                        and (info.get("portrait") or info.get("face_sheet") or info.get("reference_sheet"))
                        and settings.get("image_refs")
                    ) else None,
                    "seed": settings.get("seed"),
                    "generation": generation + 1,
                    "prompt_hash": keyframe_input_hash(shot, board),
                }
                if prop_paths:
                    records[sid]["prop_refs"] = [Path(p).name for p in prop_paths]
                dropped = (shot.get("_opsis") or {}).get("prop_refs_dropped")
                if dropped:
                    records[sid]["prop_refs_dropped"] = list(dropped)
                _record_location(storyboard_dir, sid, dest)
            else:
                run_failed.append(sid)
                records[sid] = {
                    "output": dest.name if dest.is_file() else None,
                    "status": "failed",
                    "error": error,
                    "generation": generation + 1,
                }
            save("running")
            progress.finish(
                sid,
                "done" if success else "failed",
                None if success else redact_text(error),
                rendered=attempted,
                artifact=str(dest) if success and dest.is_file() else None,
            )
        # Prop QA runs after the batch render and before Ollama is restored.
        _run_prop_qa_gate(
            board,
            selected,
            records,
            out=out,
            storyboard_dir=storyboard_dir,
            backend_name=name,
            engine=engine,
            profile=str(active_profile) if active_profile else None,
            prop_qa=prop_qa,
            overwrite=overwrite,
            save=save,
        )

    vram = {
        "unloaded": list(vram_report.get("unloaded") or []),
        "reachable": vram_report.get("reachable"),
        "skipped": bool(vram_report.get("skipped")),
    }
    if shard_pair:
        any_failed = any((records.get(str(s["id"])) or {}).get("status") == "failed" for s in selected)
    else:
        any_failed = any((r or {}).get("status") == "failed" for r in records.values())
    manifest = save("failed" if any_failed else "passed", vram=vram, final=True)
    selected_failed = any(
        (records.get(str(s["id"])) or {}).get("status") == "failed" for s in selected
    )
    return manifest, 3 if run_failed or selected_failed else 0
