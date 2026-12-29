"""Continuity rules for persona, singing, props, and lint."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

SINGING_RE = re.compile(
    r"\b(sings|singing|sung|lip[- ]?sync(?:ed)?|mouth opens?(?: wide)?|open mouth|lips part)\b",
    re.IGNORECASE,
)
MOUTH_MOVE_RE = re.compile(
    r"\b(mouth opens?|open mouth|lips part|mouth movement)\b",
    re.IGNORECASE,
)
KNIFE_RE = re.compile(
    r"\b(machaira|utility knife|fixed-blade|cross[- ]?draw|knife|blade|sheath)\b",
    re.IGNORECASE,
)
EXTRA_RE = re.compile(
    r"\b(neighbors?|crowd|extras?|two neighbors|other people|bystanders?)\b",
    re.IGNORECASE,
)
HEADSET_RE = re.compile(r"headset|earset|boom mic|cheek mic", re.IGNORECASE)

HEADSET_PHRASE = "one headset microphone"
HEADSET_NEGATIVES = (
    "second microphone, handheld microphone, mic stand, moustache, facial hair"
)
ONE_WOMAN = "only one woman"
DUPLICATE_NEGATIVES = "twins, duplicate person, clone"
HANDOFF_NEGATIVES = "handing it back, returning the prop, prop bouncing back"
KNIFE_PHRASE = "a single sheathed knife worn horizontally"
KNIFE_NEGATIVES = "multiple blades, starburst, belt buckle"
PROP_MORPH_NEGATIVES = "morphing props, melting tools, extra tools, deformed grip"
SINGING_NEGATIVES = "singing, open mouth, talking mouth, lip movement"


def _text(shot: dict[str, Any], *keys: str) -> str:
    return " ".join(str(shot.get(key) or "") for key in keys)


def shot_is_s2v(shot: dict[str, Any]) -> bool:
    return shot.get("mode") == "s2v" or bool(shot.get("lip_sync"))


def persona_has_headset(persona: dict[str, Any] | None, shot: dict[str, Any], board: dict[str, Any]) -> bool:
    blobs = [
        str((persona or {}).get("identity_full") or ""),
        str((persona or {}).get("identity_short") or ""),
        str(shot.get("wardrobe") or ""),
        str(board.get("look") or ""),
    ]
    looks = board.get("custom_looks") or {}
    look_name = shot.get("look") or board.get("look")
    if isinstance(looks, dict) and look_name in looks:
        value = looks[look_name]
        blobs.append(value if isinstance(value, str) else str((value or {}).get("description") or ""))
    return any(HEADSET_RE.search(blob or "") for blob in blobs)


def shot_has_persona(shot: dict[str, Any], board: dict[str, Any]) -> bool:
    if "persona" in shot:
        return bool(shot.get("persona"))
    return bool(board.get("persona"))


def knife_flagged(shot: dict[str, Any]) -> bool:
    return bool(shot.get("uses_knife") or shot.get("knife_visible"))


def _append_once(text: str, phrase: str) -> str:
    if phrase.lower() in (text or "").lower():
        return text
    base = (text or "").rstrip(" .,;")
    return (base + ". " + phrase).strip() if base else phrase


def strip_singing(text: str) -> str:
    if not text:
        return text
    parts = re.split(r"(?<=[.!?])\s+", text)
    kept = []
    for part in parts:
        if SINGING_RE.search(part) or MOUTH_MOVE_RE.search(part):
            continue
        kept.append(part)
    cleaned = " ".join(kept).strip()
    return cleaned or "Quiet closed-mouth expression, lips closed."


def _walk_dirs(start: Path, *, limit: int = 8) -> list[Path]:
    dirs: list[Path] = []
    try:
        current = Path(start).resolve()
    except (OSError, ValueError, RuntimeError):
        current = Path(start)
    for _ in range(max(1, limit)):
        dirs.append(current)
        if current.parent == current:
            break
        current = current.parent
    return dirs


def find_props_bible_path(board: dict[str, Any], storyboard_dir: Path) -> Path | None:
    """Locate props.json from the storyboard directory, never from cwd."""
    candidates: list[Path] = []
    declared = board.get("props_bible")
    if isinstance(declared, str) and declared.strip():
        declared_path = Path(declared).expanduser()
        if declared_path.is_absolute():
            candidates.append(declared_path)
        else:
            candidates.append(Path(storyboard_dir) / declared_path)
    candidates.extend([
        Path(storyboard_dir) / "props.json",
        Path(storyboard_dir) / "props" / "props.json",
    ])
    for folder in _walk_dirs(Path(storyboard_dir)):
        candidates.append(folder / "props" / "props.json")
        candidates.append(folder / "props.json")
    seen: set[Path] = set()
    for path in candidates:
        try:
            resolved = path.resolve()
        except (OSError, ValueError, RuntimeError):
            resolved = path
        if resolved in seen:
            continue
        seen.add(resolved)
        if path.is_file():
            return path
    return None


def load_props_bible(board: dict[str, Any], storyboard_dir: Path) -> dict[str, Any]:
    path = find_props_bible_path(board, storyboard_dir)
    if path is None:
        return {}
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return doc if isinstance(doc, dict) else {}


def _prop_basename(value: Any) -> str:
    return Path(str(value).replace("\\", "/")).name.lower()


def _knife_ref_candidates(shot: dict[str, Any], bible: dict[str, Any]) -> list[str]:
    refs: list[str] = []
    declared = shot.get("knife_reference")
    if isinstance(declared, str) and declared.strip():
        refs.append(declared.strip())
    props = bible.get("props") if isinstance(bible.get("props"), dict) else {}
    for entry in props.values():
        if not isinstance(entry, dict):
            continue
        blob = " ".join(str(entry.get(key) or "") for key in ("id", "name", "reference", "image"))
        if "machaira" not in blob.lower() and "crossdraw" not in blob.lower() and "knife" not in blob.lower():
            continue
        for key in ("reference", "image", "path", "file"):
            value = entry.get(key)
            if isinstance(value, str) and value.strip():
                refs.append(value.strip())
    refs.append("props/references/claudia-machaira-crossdraw.jpg")
    out: list[str] = []
    for ref in refs:
        if ref not in out:
            out.append(ref)
    return out


def _resolve_knife_reference(
    shot: dict[str, Any],
    bible: dict[str, Any],
    storyboard_dir: Path,
    bible_path: Path | None,
) -> tuple[str | None, Path | None]:
    from opsis.keyframes import resolve_storyboard_file

    bases = [Path(storyboard_dir)]
    if bible_path is not None:
        bases.append(Path(bible_path).resolve().parent)
        bases.append(Path(bible_path).resolve().parent.parent)
    for ref in _knife_ref_candidates(shot, bible):
        for folder in bases:
            found = resolve_storyboard_file(ref, folder)
            if found is not None:
                return ref, found
            relative = Path(ref)
            if not relative.is_absolute():
                candidate = folder / relative
                if candidate.is_file():
                    return ref, candidate.resolve()
    return None, None


def _prop_images_include_file(
    items: list[Any],
    target: Path | None,
    storyboard_dir: Path,
    bible_path: Path | None,
) -> bool:
    from opsis.keyframes import resolve_storyboard_file

    target_name = target.name.lower() if target is not None else ""
    bases = [Path(storyboard_dir)]
    if bible_path is not None:
        bases.append(Path(bible_path).resolve().parent)
    for item in items:
        name = _prop_basename(item)
        if target_name and name == target_name:
            return True
        if "crossdraw" in name or "machaira" in name:
            return True
        for base in bases:
            found = resolve_storyboard_file(item, base) if isinstance(item, (str, Path)) else None
            if found is not None and target is not None and found == target:
                return True
    return False


def grip_phrases(shot: dict[str, Any], bible: dict[str, Any]) -> list[str]:
    phrases: list[str] = []
    raw = shot.get("prop_grips")
    if isinstance(raw, str) and raw.strip():
        phrases.append(raw.strip())
    elif isinstance(raw, list):
        phrases.extend(str(x).strip() for x in raw if str(x).strip())
    props = bible.get("props") if isinstance(bible.get("props"), dict) else {}
    text = _text(shot, "keyframe_prompt", "motion_prompt", "composed_prompt")
    for entry in props.values():
        if not isinstance(entry, dict):
            continue
        grip = entry.get("grip")
        name = str(entry.get("name") or "")
        if isinstance(grip, str) and grip.strip() and (name.lower() in text.lower() or str(entry.get("id") or "") in text):
            phrases.append(grip.strip())
    # Common soldering-iron wording even when the bible has no iron entry.
    if re.search(r"\bsoldering iron\b", text, re.IGNORECASE):
        phrases.append("holds the iron by the handle")
    # Unique, stable order.
    out: list[str] = []
    for phrase in phrases:
        if phrase not in out:
            out.append(phrase)
    return out


def apply_continuity_to_shot(
    shot: dict[str, Any],
    board: dict[str, Any],
    persona: dict[str, Any] | None,
    bible: dict[str, Any],
    *,
    storyboard_dir: str | Path | None = None,
    bible_path: str | Path | None = None,
) -> None:
    """Rewrite composed prompts and negatives in place."""
    s2v = shot_is_s2v(shot)
    for key in ("composed_prompt", "composed_keyframe_prompt", "motion_prompt", "keyframe_prompt"):
        value = shot.get(key)
        if isinstance(value, str) and not s2v:
            shot[key] = strip_singing(value)

    if not shot.get("composed_prompt"):
        shot["composed_prompt"] = str(shot.get("motion_prompt") or shot.get("keyframe_prompt") or "")
    if not shot.get("composed_keyframe_prompt"):
        shot["composed_keyframe_prompt"] = str(shot.get("keyframe_prompt") or shot.get("motion_prompt") or "")
    composed = str(shot.get("composed_prompt") or "")
    key_composed = str(shot.get("composed_keyframe_prompt") or "")

    if shot_has_persona(shot, board) and persona_has_headset(persona, shot, board):
        composed = _append_once(composed, HEADSET_PHRASE)
        key_composed = _append_once(key_composed, HEADSET_PHRASE)

    if shot_has_persona(shot, board):
        composed = _append_once(composed, ONE_WOMAN)
        key_composed = _append_once(key_composed, ONE_WOMAN)

    handoff = shot.get("prop_handoff")
    if isinstance(handoff, dict):
        giver = str(handoff.get("giver") or "").strip()
        receiver = str(handoff.get("receiver") or "").strip()
        prop = str(handoff.get("prop") or "").strip()
        if giver and receiver and prop:
            phrase = f"{giver} gives {prop} to {receiver}, {receiver} keeps it"
            composed = _append_once(composed, phrase)
            key_composed = _append_once(key_composed, phrase)

    if knife_flagged(shot):
        composed = _append_once(composed, KNIFE_PHRASE)
        key_composed = _append_once(key_composed, KNIFE_PHRASE)
        props = shot.get("prop_images")
        items = [props] if isinstance(props, str) else list(props or [])
        recorded = (shot.get("_opsis") or {}).get("storyboard_dir")
        if storyboard_dir is not None:
            base = Path(storyboard_dir)
        elif recorded:
            base = Path(str(recorded))
        else:
            base = Path(".")
        bible_file = Path(bible_path) if bible_path is not None else find_props_bible_path(board, base)
        ref, resolved = _resolve_knife_reference(shot, bible, base, bible_file)
        if not _prop_images_include_file(items, resolved, base, bible_file):
            attach = ref or shot.get("knife_reference") or "props/references/claudia-machaira-crossdraw.jpg"
            if attach not in items:
                items.append(attach)
        shot["prop_images"] = items

    for grip in grip_phrases(shot, bible):
        composed = _append_once(composed, grip)
        key_composed = _append_once(key_composed, grip)

    if not s2v:
        composed = _append_once(composed, "lips closed")
        key_composed = _append_once(key_composed, "lips closed")

    shot["composed_prompt"] = composed
    shot["composed_keyframe_prompt"] = key_composed

    negatives = [
        shot.get("composed_negative_prompt") or shot.get("negative_prompt") or "",
        PROP_MORPH_NEGATIVES,
    ]
    if shot_has_persona(shot, board) and persona_has_headset(persona, shot, board):
        negatives.append(HEADSET_NEGATIVES)
    if shot_has_persona(shot, board):
        negatives.append(DUPLICATE_NEGATIVES)
    if isinstance(handoff, dict):
        negatives.append(HANDOFF_NEGATIVES)
    if knife_flagged(shot):
        negatives.append(KNIFE_NEGATIVES)
    if not s2v:
        negatives.append(SINGING_NEGATIVES)
    from opsis.storyboard import merge_negative

    shot["composed_negative_prompt"] = merge_negative(*negatives)


def apply_continuity(board: dict[str, Any], *, storyboard_dir: str | Path, personas: dict[str, Any] | None = None) -> dict[str, Any]:
    base = Path(storyboard_dir)
    bible_path = find_props_bible_path(board, base)
    bible = load_props_bible(board, base)
    personas = personas or {}
    for shot in board.get("shots") or []:
        pname = shot.get("persona") if "persona" in shot else board.get("persona")
        persona = personas.get(pname) if pname else None
        apply_continuity_to_shot(
            shot,
            board,
            persona if isinstance(persona, dict) else None,
            bible,
            storyboard_dir=base,
            bible_path=bible_path,
        )
    return board


def lint_storyboard(board: dict[str, Any], *, storyboard_dir: str | Path | None = None) -> list[str]:
    """Prescriptive continuity errors for a storyboard, before rendering."""
    errors: list[str] = []
    bible = load_props_bible(board, Path(storyboard_dir or "."))
    for shot in board.get("shots") or []:
        sid = str(shot.get("id") or "?")
        raw = _text(shot, "keyframe_prompt", "motion_prompt", "acting_beats")
        s2v = shot_is_s2v(shot)
        if not s2v and (SINGING_RE.search(raw) or MOUTH_MOVE_RE.search(raw)):
            errors.append(
                f"{sid}: non-s2v shot must not describe singing or mouth movement. "
                "Remove sings/singing/open mouth, and keep lips closed. Only s2v lip-sync shots may sing."
            )
        if s2v and shot.get("mode") != "s2v":
            errors.append(f"{sid}: lip_sync requires mode s2v.")
        has_persona = shot_has_persona(shot, board)
        if EXTRA_RE.search(raw) and not shot.get("background_extras"):
            errors.append(
                f"{sid}: background extras are mentioned but background_extras is not true. "
                "Set \"background_extras\": true only when extras are intentional."
            )
        if KNIFE_RE.search(raw) and not knife_flagged(shot):
            errors.append(
                f"{sid}: knife/Machaira is mentioned but uses_knife/knife_visible is not set. "
                "Mention the crossdraw knife only when the shot uses it or it is clearly visible, "
                "and set uses_knife or knife_visible."
            )
        if knife_flagged(shot):
            props = shot.get("prop_images") or []
            items = [props] if isinstance(props, str) else list(props)
            if not any("crossdraw" in str(p) or "machaira" in str(p).lower() for p in items):
                errors.append(
                    f"{sid}: knife is visible or used; attach the crossdraw prop reference image "
                    "and describe it as 'a single sheathed knife worn horizontally'."
                )
        handoff = shot.get("prop_handoff")
        if handoff is not None:
            if not isinstance(handoff, dict) or not all(str(handoff.get(k) or "").strip() for k in ("giver", "receiver", "prop")):
                errors.append(
                    f"{sid}: prop_handoff must be an object with giver, receiver, and prop. "
                    "The prompt will read 'X gives Y to Z, Z keeps it'."
                )
        if re.search(r"\bsoldering iron\b", raw, re.IGNORECASE):
            grips = grip_phrases(shot, bible)
            if not any("handle" in g.lower() for g in grips):
                errors.append(
                    f"{sid}: soldering iron is present; add grip phrasing such as "
                    "'holds the iron by the handle'."
                )
        # Timeline checks stay in schema; lint adds continuity only.
    if storyboard_dir is not None:
        from opsis.keyframes import keyframes_command, missing_keyframe_ids

        missing = missing_keyframe_ids(board, storyboard_dir)
        if missing:
            command = keyframes_command(Path(storyboard_dir) / "shots.json", missing)
            errors.append(
                f"missing keyframes for i2v shots: {', '.join(missing)}. "
                f"Generate them with {command}."
            )
    # Coverage: shots must be contiguous if present.
    shots = list(board.get("shots") or [])
    for prev, nxt in zip(shots, shots[1:]):
        if abs(float(nxt.get("start_s") or 0) - float(prev.get("end_s") or 0)) > 0.05:
            errors.append(
                f"{nxt.get('id')}: gap or overlap after {prev.get('id')} "
                f"({prev.get('end_s')} -> {nxt.get('start_s')})."
            )
    return errors
