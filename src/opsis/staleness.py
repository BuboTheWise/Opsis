"""Detect keyframes and clips whose inputs no longer match the storyboard."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def _digest(payload: dict[str, Any]) -> str:
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def keyframe_input_hash(shot: dict[str, Any], board: dict[str, Any]) -> str:
    """Hash the effective keyframe inputs, including injected persona direction."""
    info = shot.get("_opsis") if isinstance(shot.get("_opsis"), dict) else {}
    props = shot.get("props") if isinstance(shot.get("props"), list) else []
    return _digest({
        "prompt": str(shot.get("composed_keyframe_prompt") or shot.get("keyframe_prompt") or ""),
        "beat": info.get("persona_beat") or shot.get("beat"),
        "direction": info.get("persona_direction"),
        "look": info.get("look") or shot.get("look") or board.get("look"),
        "wardrobe": info.get("wardrobe") or shot.get("wardrobe") or board.get("wardrobe"),
        "props": props,
        "prop_images": shot.get("prop_images"),
        "seed": shot.get("seed"),
        "model": shot.get("model"),
    })


def motion_input_hash(shot: dict[str, Any], *, quality: str | None = None) -> str:
    """Hash the motion inputs that decide whether a rendered clip is still current."""
    return _digest({
        "prompt": str(shot.get("composed_prompt") or shot.get("motion_prompt") or shot.get("keyframe_prompt") or ""),
        "seed": shot.get("seed"),
        "model": shot.get("model"),
        "quality": quality,
    })


def keyframe_path(storyboard_dir: str | Path, shot_id: str) -> Path:
    return Path(storyboard_dir) / "keyframes" / f"{shot_id}.png"


def keyframe_is_stale(
    shot: dict[str, Any],
    board: dict[str, Any],
    record: dict[str, Any] | None,
    image: Path,
) -> bool:
    if not image.is_file():
        return False
    stored = (record or {}).get("prompt_hash")
    if not isinstance(stored, str) or not stored:
        return True
    return stored != keyframe_input_hash(shot, board)


def clip_is_stale(
    shot: dict[str, Any],
    board: dict[str, Any],
    record: dict[str, Any] | None,
    *,
    storyboard_dir: str | Path,
    quality: str | None = None,
) -> bool:
    """True when the keyframe file or the motion inputs changed since the clip."""
    from opsis.provenance import sha256_file

    sid = str(shot.get("id") or "")
    image = keyframe_path(storyboard_dir, sid)
    stored_key = (record or {}).get("keyframe_sha256")
    stored_motion = (record or {}).get("motion_hash")
    if image.is_file():
        current_key = sha256_file(image)
        if not isinstance(stored_key, str) or stored_key != current_key:
            return True
    if not isinstance(stored_motion, str) or not stored_motion:
        return True
    return stored_motion != motion_input_hash(shot, quality=quality)


def opening_step(key_items: list[dict[str, Any]], produce_items: list[dict[str, Any]], assemble_status: str) -> str:
    """Open on keyframes when any still is missing or stale, else the first incomplete step."""
    if any(item.get("status") not in {"passed", "reused"} for item in key_items):
        return "keyframes"
    if any(item.get("status") not in {"passed", "reused"} for item in produce_items):
        return "produce"
    if assemble_status != "passed":
        return "assemble"
    return "assemble"
