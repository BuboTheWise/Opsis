"""Validated schemas for Opsis storyboards, jobs, and provenance manifests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

STORYBOARD_SCHEMA = "opsis-storyboard/1"
JOB_SCHEMA = "opsis-job/1"
MANIFEST_SCHEMA = "opsis-manifest/1"

ALLOWED_MODES = {"t2v", "i2v", "s2v"}
ALLOWED_BACKENDS = {"mock", "wangp-cli", "wangp-mcp", "comfyui"}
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
        for key in ("look", "wardrobe", "keyframe", "keyframe_image", "negative_prompt", "lyric"):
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
        beats = shot.get("acting_beats")
        if beats is not None and not (
            isinstance(beats, str) or (isinstance(beats, list) and all(isinstance(b, str) for b in beats))
        ):
            errors.append(f"shot {label} acting_beats must be a string or a list of strings")
    for key in ("persona", "look", "wardrobe", "vocal_stem", "negative_prompt", "negative_prompt_default"):
        if key in doc and doc[key] is not None and not isinstance(doc[key], str):
            errors.append(f"{key} must be a string")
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
