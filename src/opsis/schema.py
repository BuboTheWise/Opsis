"""Validated schemas for Opsis storyboards, jobs, and provenance manifests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

STORYBOARD_SCHEMA = "opsis-storyboard/1"
JOB_SCHEMA = "opsis-job/1"
MANIFEST_SCHEMA = "opsis-manifest/1"
PROPS_SCHEMA = "opsis-props/2"
PROP_ID_RE = r"^[a-z0-9][a-z0-9-]*$"
PROP_TIERS = {"hero", "supporting", "background"}

ALLOWED_MODES = {"t2v", "i2v", "s2v"}
ALLOWED_BACKENDS = {"mock", "wangp-cli", "wangp-mcp", "comfyui", "rocm", "xpu", "cuda"}
ALLOWED_PROFILES = {
    "24gb-3090",
    "16gb",
    "plan-only",
    "nvidia-24g",
    "nvidia-16g",
    "nvidia-12g",
    "amd-rocm-24g",
    "amd-rocm-16g",
    "bc250-16g",
    "intel-xpu",
    "cpu-orchestrator",
}


class SchemaError(ValueError):
    """Raised when a document does not match an Opsis schema."""

    def __init__(self, errors: list[str]) -> None:
        self.errors = errors
        super().__init__("; ".join(errors))


def load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _require(doc: dict[str, Any], key: str, errors: list[str], kind: type | tuple[type, ...] | None = None) -> Any:
    if key not in doc:
        errors.append(f"missing field: {key}")
        return None
    value = doc[key]
    if kind is not None and not isinstance(value, kind):
        errors.append(f"field {key} has wrong type")
    return value


def validate_storyboard(doc: Any) -> dict[str, Any]:
    errors: list[str] = []
    if not isinstance(doc, dict):
        raise SchemaError(["storyboard must be a JSON object"])
    if doc.get("schema") != STORYBOARD_SCHEMA:
        errors.append(f"schema must be {STORYBOARD_SCHEMA}")
    shots = doc.get("shots")
    if not isinstance(shots, list) or not shots:
        errors.append("shots must be a non-empty list")
        shots = []
    fps = doc.get("fps", 24)
    if not isinstance(fps, (int, float)) or fps <= 0:
        errors.append("fps must be a positive number")
    if "prop_ref_remove_background" in doc and not isinstance(doc.get("prop_ref_remove_background"), bool):
        errors.append("prop_ref_remove_background must be boolean")
    for key in ("width", "height"):
        value = doc.get(key)
        if not isinstance(value, int) or value <= 0:
            errors.append(f"{key} must be a positive integer")
    seen: set[str] = set()
    for i, shot in enumerate(shots):
        if not isinstance(shot, dict):
            errors.append(f"shot {i} must be an object")
            continue
        sid = shot.get("id")
        if not isinstance(sid, str) or not sid:
            errors.append(f"shot {i} missing id")
        elif sid in seen:
            errors.append(f"duplicate shot id: {sid}")
        else:
            seen.add(sid)
        for key in ("start_s", "end_s", "duration_s"):
            if not isinstance(shot.get(key), (int, float)):
                errors.append(f"shot {sid or i} missing numeric {key}")
        dur = shot.get("duration_s")
        if isinstance(dur, (int, float)) and dur <= 0:
            errors.append(f"shot {sid or i} duration_s must be positive")
        if not isinstance(shot.get("seed"), int):
            errors.append(f"shot {sid or i} seed must be an integer")
        mode = shot.get("mode", "i2v")
        if mode not in ALLOWED_MODES:
            errors.append(f"shot {sid or i} mode must be one of {sorted(ALLOWED_MODES)}")
        if "lip_sync" in shot and not isinstance(shot["lip_sync"], bool):
            errors.append(f"shot {sid or i} lip_sync must be boolean")
        for key in ("keyframe_prompt", "motion_prompt"):
            if key in shot and not isinstance(shot[key], str):
                errors.append(f"shot {sid or i} {key} must be a string")
        label = sid or i
        if "persona" in shot and shot["persona"] is not None and not isinstance(shot["persona"], str):
            errors.append(f"shot {label} persona must be a string or null")
        for key in ("look", "wardrobe", "keyframe", "keyframe_image", "end_keyframe", "negative_prompt", "lyric"):
            if key in shot and shot[key] is not None and not isinstance(shot[key], str):
                errors.append(f"shot {label} {key} must be a string")
        if "continue_from" in shot and shot["continue_from"] is not None and not isinstance(shot["continue_from"], str):
            errors.append(f"shot {label} continue_from must be a string")
        if "scene_id" in shot and shot["scene_id"] is not None and not isinstance(shot["scene_id"], str):
            errors.append(f"shot {label} scene_id must be a string")
        for flag in ("background_extras", "uses_knife", "knife_visible"):
            if flag in shot and not isinstance(shot[flag], bool):
                errors.append(f"shot {label} {flag} must be boolean")
        if "prop_handoff" in shot and shot["prop_handoff"] is not None and not isinstance(shot["prop_handoff"], dict):
            errors.append(f"shot {label} prop_handoff must be an object with giver, receiver, and prop")
        if "prop_grips" in shot and shot["prop_grips"] is not None and not (
            isinstance(shot["prop_grips"], str)
            or (isinstance(shot["prop_grips"], list) and all(isinstance(x, str) for x in shot["prop_grips"]))
        ):
            errors.append(f"shot {label} prop_grips must be a string or a list of strings")
        if "props" in shot and shot["props"] is not None:
            declared = shot["props"]
            if not isinstance(declared, list):
                errors.append(f"shot {label} props must be a list")
            else:
                for item in declared:
                    if not isinstance(item, dict) or not isinstance(item.get("id"), str) or not item.get("id").strip():
                        errors.append(f"shot {label} props entries must be objects with a non-empty id")
                        continue
                    if "state" in item and item["state"] is not None and not isinstance(item["state"], str):
                        errors.append(f"shot {label} props state must be a string")
                    if "placement" in item and item["placement"] is not None and not isinstance(item["placement"], str):
                        errors.append(f"shot {label} props placement must be a string")
                    if "role" in item and item["role"] is not None and item["role"] not in PROP_TIERS:
                        errors.append(f"shot {label} props role must be one of {sorted(PROP_TIERS)}")
        beats = shot.get("acting_beats")
        if beats is not None and not (
            isinstance(beats, str) or (isinstance(beats, list) and all(isinstance(b, str) for b in beats))
        ):
            errors.append(f"shot {label} acting_beats must be a string or a list of strings")
        if "beat" in shot and shot["beat"] is not None and not (
            isinstance(shot["beat"], str) or (isinstance(shot["beat"], int) and not isinstance(shot["beat"], bool))
        ):
            errors.append(f"shot {label} beat must be a string or an integer index")
    for key in ("persona", "look", "wardrobe", "vocal_stem", "negative_prompt", "negative_prompt_default"):
        if key in doc and doc[key] is not None and not isinstance(doc[key], str):
            errors.append(f"{key} must be a string")
    direction = doc.get("persona_direction")
    if direction is not None:
        from opsis.persona_direction import PRESET_RE

        if isinstance(direction, str):
            if not PRESET_RE.match(direction.strip()):
                errors.append("persona_direction must be a preset name such as persona/preset, or an object")
        elif not isinstance(direction, dict):
            errors.append("persona_direction must be a preset name or an object with baseline and beats")
        else:
            preset = direction.get("preset")
            if preset is not None and (not isinstance(preset, str) or not PRESET_RE.match(preset.strip())):
                errors.append("persona_direction.preset must be a name such as persona/preset")
            if preset is None:
                baseline = direction.get("baseline")
                if not isinstance(baseline, str) or not baseline.strip():
                    errors.append("persona_direction.baseline must be a non-empty string")
                beats = direction.get("beats")
                if not isinstance(beats, list) or not beats or not all(isinstance(item, str) and item.strip() for item in beats):
                    errors.append("persona_direction.beats must be a non-empty list of action phrases")
            if "closer" in direction and direction["closer"] is not None and not isinstance(direction["closer"], str):
                errors.append("persona_direction.closer must be a string")
    custom = doc.get("custom_looks")
    if custom is not None:
        if not isinstance(custom, dict):
            errors.append("custom_looks must be an object of look name to description")
        else:
            for name, value in custom.items():
                if isinstance(value, str):
                    continue
                if isinstance(value, dict) and isinstance(value.get("description"), str):
                    continue
                errors.append(f"custom_looks.{name} must be a string or an object with a description")
    scenes = doc.get("scenes")
    if scenes is not None:
        if not isinstance(scenes, list):
            errors.append("scenes must be a list")
        else:
            for i, scene in enumerate(scenes):
                if not isinstance(scene, dict):
                    errors.append(f"scenes[{i}] must be an object")
                    continue
                if not isinstance(scene.get("id"), str) or not scene.get("id"):
                    errors.append(f"scenes[{i}] missing id")
                shot_ids = scene.get("shot_ids")
                if not isinstance(shot_ids, list) or len(shot_ids) < 2 or not all(isinstance(x, str) for x in shot_ids):
                    errors.append(f"scenes[{i}] shot_ids must be a list of at least two shot ids")
    # continue_from must name the previous consecutive shot.
    by_id = {str(shot.get("id")): i for i, shot in enumerate(shots) if isinstance(shot, dict) and shot.get("id")}
    for i, shot in enumerate(shots):
        if not isinstance(shot, dict):
            continue
        prev_id = shot.get("continue_from")
        if not isinstance(prev_id, str) or not prev_id.strip():
            continue
        if i == 0:
            errors.append(f"shot {shot.get('id')} continue_from cannot be set on the first shot")
            continue
        expected = str(shots[i - 1].get("id")) if isinstance(shots[i - 1], dict) else None
        if prev_id != expected:
            errors.append(
                f"shot {shot.get('id')} continue_from must be the previous shot id {expected}"
            )
        if prev_id not in by_id:
            errors.append(f"shot {shot.get('id')} continue_from names unknown shot {prev_id}")
    if errors:
        raise SchemaError(errors)
    return doc


def _normalize_canonical_ref(item: Any, *, prop_id: str, errors: list[str]) -> dict[str, Any] | None:
    if isinstance(item, str) and item.strip():
        return {"path": item.strip()}
    if isinstance(item, dict):
        path = item.get("path")
        if not isinstance(path, str) or not path.strip():
            errors.append(f"prop {prop_id} canonical_refs entries need a non-empty path")
            return None
        ref = {"path": path.strip()}
        angle = item.get("angle")
        if angle is not None:
            if not isinstance(angle, str) or not angle.strip():
                errors.append(f"prop {prop_id} canonical_refs angle must be a non-empty string")
            else:
                ref["angle"] = angle.strip()
        return ref
    errors.append(f"prop {prop_id} canonical_refs items must be a path string or an object with path")
    return None


def validate_props_bible(doc: Any) -> dict[str, Any]:
    """Validate an opsis-props/2 bible and return a normalized copy."""
    import re

    errors: list[str] = []
    if not isinstance(doc, dict):
        raise SchemaError(["props bible must be a JSON object"])
    if doc.get("schema") != PROPS_SCHEMA:
        errors.append(f"schema must be {PROPS_SCHEMA}")
    props = doc.get("props")
    if not isinstance(props, dict):
        errors.append("props must be an object keyed by prop id")
        raise SchemaError(errors)
    normalized_props: dict[str, Any] = {}
    id_re = re.compile(PROP_ID_RE)
    for prop_id, entry in props.items():
        if not isinstance(prop_id, str) or not id_re.fullmatch(prop_id):
            errors.append(f"prop id {prop_id!r} must match {PROP_ID_RE}")
            continue
        if not isinstance(entry, dict):
            errors.append(f"prop {prop_id} must be an object")
            continue
        name = entry.get("name")
        if not isinstance(name, str) or not name.strip():
            errors.append(f"prop {prop_id} name must be a non-empty string")
        tier = entry.get("tier")
        if tier not in PROP_TIERS:
            errors.append(f"prop {prop_id} tier must be one of {sorted(PROP_TIERS)}")
        refs_raw = entry.get("canonical_refs")
        refs: list[dict[str, Any]] = []
        if not isinstance(refs_raw, list) or not refs_raw:
            errors.append(f"prop {prop_id} canonical_refs must be a non-empty list")
        else:
            for item in refs_raw:
                ref = _normalize_canonical_ref(item, prop_id=prop_id, errors=errors)
                if ref is not None:
                    refs.append(ref)
        states_out: dict[str, Any] = {}
        states = entry.get("states")
        if states is not None:
            if not isinstance(states, dict):
                errors.append(f"prop {prop_id} states must be an object")
            else:
                ref_keys = {ref["path"] for ref in refs}
                ref_keys.update(ref["angle"] for ref in refs if ref.get("angle"))
                for state_name, state in states.items():
                    if not isinstance(state_name, str) or not state_name.strip():
                        errors.append(f"prop {prop_id} state names must be non-empty strings")
                        continue
                    if not isinstance(state, dict):
                        errors.append(f"prop {prop_id} state {state_name} must be an object")
                        continue
                    cleaned: dict[str, Any] = {}
                    for key in ("prompt", "grip", "negative_prompt", "ref_key"):
                        if key not in state or state.get(key) is None:
                            continue
                        value = state.get(key)
                        if not isinstance(value, str):
                            errors.append(f"prop {prop_id} state {state_name} {key} must be a string")
                            continue
                        cleaned[key] = value
                    ref_key = cleaned.get("ref_key")
                    if ref_key and ref_key not in ref_keys:
                        errors.append(
                            f"prop {prop_id} state {state_name} ref_key {ref_key!r} "
                            "matches no canonical_refs angle or path"
                        )
                    states_out[state_name] = cleaned
        scale = entry.get("scale_anchor")
        scale_out = None
        if scale is not None:
            if not isinstance(scale, dict):
                errors.append(f"prop {prop_id} scale_anchor must be an object")
            else:
                if scale.get("ref") != "adult_hand_width":
                    errors.append(f"prop {prop_id} scale_anchor.ref must be adult_hand_width")
                ratio = scale.get("ratio")
                if not isinstance(ratio, (int, float)) or isinstance(ratio, bool) or float(ratio) <= 0:
                    errors.append(f"prop {prop_id} scale_anchor.ratio must be a positive number")
                else:
                    scale_out = {"ref": "adult_hand_width", "ratio": float(ratio)}
        labels = entry.get("detect_labels")
        labels_out = None
        if labels is not None:
            if not isinstance(labels, list) or not all(isinstance(x, str) and x.strip() for x in labels):
                errors.append(f"prop {prop_id} detect_labels must be a list of non-empty strings")
            else:
                labels_out = [str(x).strip() for x in labels]
        normalized = {
            "name": name.strip() if isinstance(name, str) else name,
            "tier": tier,
            "canonical_refs": refs,
        }
        if states_out:
            normalized["states"] = states_out
        if scale_out:
            normalized["scale_anchor"] = scale_out
        if labels_out is not None:
            normalized["detect_labels"] = labels_out
        for key, value in entry.items():
            if key not in normalized and key not in {"name", "tier", "canonical_refs", "states", "scale_anchor", "detect_labels"}:
                normalized[key] = value
        normalized_props[prop_id] = normalized
    if errors:
        raise SchemaError(errors)
    out = dict(doc)
    out["schema"] = PROPS_SCHEMA
    out["props"] = normalized_props
    return out


def load_props_bible_doc(doc: Any) -> tuple[dict[str, Any], list[str]]:
    """Return a normalized props bible and any deprecation warnings."""
    if not isinstance(doc, dict):
        raise SchemaError(["props bible must be a JSON object"])
    if doc.get("schema") == PROPS_SCHEMA:
        return validate_props_bible(doc), []
    props = doc.get("props")
    if props is None:
        props = {}
    if not isinstance(props, dict):
        raise SchemaError(["legacy props bible props must be an object keyed by prop id"])
    normalized: dict[str, Any] = {}
    for prop_id, entry in props.items():
        if not isinstance(entry, dict):
            entry = {}
        name = entry.get("name") if isinstance(entry.get("name"), str) and entry.get("name").strip() else str(prop_id)
        refs: list[dict[str, Any]] = []
        image = entry.get("reference_image")
        if isinstance(image, str) and image.strip():
            refs.append({"path": image.strip()})
        state: dict[str, Any] = {}
        prompt = entry.get("prompt") or entry.get("short_prompt")
        if isinstance(prompt, str) and prompt.strip():
            state["prompt"] = prompt
        if isinstance(entry.get("grip"), str) and entry.get("grip").strip():
            state["grip"] = entry["grip"]
        if isinstance(entry.get("negative_prompt"), str) and entry.get("negative_prompt").strip():
            state["negative_prompt"] = entry["negative_prompt"]
        item = {
            "name": name,
            "tier": "supporting",
            "canonical_refs": refs,
        }
        if state:
            item["states"] = {"default": state}
        normalized[str(prop_id)] = item
    out = dict(doc)
    out["schema"] = PROPS_SCHEMA
    out["props"] = normalized
    return out, ["props bible uses the legacy format; convert it to opsis-props/2"]


def validate_job(doc: Any) -> dict[str, Any]:
    errors: list[str] = []
    if not isinstance(doc, dict):
        raise SchemaError(["job must be a JSON object"])
    if doc.get("schema") != JOB_SCHEMA:
        errors.append(f"schema must be {JOB_SCHEMA}")
    if not isinstance(doc.get("storyboard"), str) or not doc.get("storyboard"):
        errors.append("storyboard must be a path string")
    backend = doc.get("backend", "mock")
    if backend not in ALLOWED_BACKENDS:
        errors.append(f"backend must be one of {sorted(ALLOWED_BACKENDS)}")
    profile = doc.get("profile", "24gb-3090")
    if profile not in ALLOWED_PROFILES:
        errors.append(f"profile must be one of {sorted(ALLOWED_PROFILES)}")
    attempts = doc.get("max_attempts", 3)
    if not isinstance(attempts, int) or attempts < 1:
        errors.append("max_attempts must be an integer >= 1")
    if errors:
        raise SchemaError(errors)
    return doc


def validate_manifest(doc: Any) -> dict[str, Any]:
    errors: list[str] = []
    if not isinstance(doc, dict):
        raise SchemaError(["manifest must be a JSON object"])
    if doc.get("schema") != MANIFEST_SCHEMA:
        errors.append(f"schema must be {MANIFEST_SCHEMA}")
    if not isinstance(doc.get("attempts"), list):
        errors.append("attempts must be a list")
    if doc.get("watermark", "none") != "none":
        errors.append("watermark must be none")
    if "outputs" in doc and not isinstance(doc["outputs"], dict):
        errors.append("outputs must be an object")
    if errors:
        raise SchemaError(errors)
    return doc
