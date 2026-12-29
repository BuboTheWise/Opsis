"""Continuity rules for persona, singing, props, and lint."""

from __future__ import annotations

import json
import re
import warnings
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
PROP_MORPH_NEGATIVES = "morphing props, melting tools, extra tools, deformed grip"
LEGACY_PROP_WARNING = "uses_knife/knife_visible/knife_reference are deprecated; declare the prop in shot.props"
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


def _legacy_prop_flags(shot: dict[str, Any]) -> bool:
    return bool(shot.get("uses_knife") or shot.get("knife_visible") or shot.get("knife_reference"))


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


def props_bible_path(board: dict[str, Any], storyboard_dir: Path) -> Path | None:
    candidates: list[Path] = []
    declared = board.get("props_bible")
    if isinstance(declared, str) and declared.strip():
        declared_path = Path(declared)
        if declared_path.is_absolute():
            candidates.append(declared_path)
        else:
            candidates.append(Path(storyboard_dir) / declared_path)
    candidates.extend([
        Path(storyboard_dir) / "props.json",
        Path(storyboard_dir) / "props" / "props.json",
        Path(storyboard_dir).parent.parent.parent.parent / "props" / "props.json",
    ])
    for path in candidates:
        if path.is_file():
            return path
    return None


def load_props_bible(board: dict[str, Any], storyboard_dir: Path) -> dict[str, Any]:
    path = props_bible_path(board, storyboard_dir)
    if path is None:
        return {}
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return doc if isinstance(doc, dict) else {}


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
        states = entry.get("states") if isinstance(entry.get("states"), dict) else {}
        for state in states.values():
            state_grip = state.get("grip") if isinstance(state, dict) else None
            if isinstance(state_grip, str) and state_grip.strip() and name.lower() in text.lower():
                phrases.append(state_grip.strip())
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

    if _legacy_prop_flags(shot):
        warnings.warn(
            f"{shot.get('id')}: {LEGACY_PROP_WARNING}",
            DeprecationWarning,
            stacklevel=2,
        )

    declared = shot.get("props") if isinstance(shot.get("props"), list) else []
    props_map = bible.get("props") if isinstance(bible.get("props"), dict) else {}
    bible_dir = Path(str(bible.get("_bible_dir") or storyboard_dir or "."))
    story_dir = Path(storyboard_dir) if storyboard_dir is not None else bible_dir
    prop_negatives: list[str] = []
    for item in declared:
        if not isinstance(item, dict):
            continue
        prop = props_map.get(str(item.get("id") or ""))
        if not isinstance(prop, dict):
            continue
        state_name = item.get("state") if isinstance(item.get("state"), str) else None
        _active, state = _active_prop_state(prop, state_name)
        state = state or {}
        if isinstance(state.get("prompt"), str) and state["prompt"].strip():
            composed = _append_once(composed, state["prompt"].strip())
            key_composed = _append_once(key_composed, state["prompt"].strip())
        if isinstance(state.get("grip"), str) and state["grip"].strip():
            composed = _append_once(composed, state["grip"].strip())
            key_composed = _append_once(key_composed, state["grip"].strip())
        if isinstance(state.get("negative_prompt"), str) and state["negative_prompt"].strip():
            prop_negatives.append(state["negative_prompt"].strip())
        rel = _prop_reference_path(prop, state)
        if not rel:
            continue
        ref_path = Path(rel)
        resolved = ref_path if ref_path.is_absolute() else (bible_dir / ref_path)
        try:
            resolved = resolved.resolve()
        except OSError:
            continue
        existing = shot.get("prop_images")
        items = [existing] if isinstance(existing, str) else list(existing or [])
        already = False
        for listed in items:
            listed_path = Path(str(listed))
            candidate = listed_path if listed_path.is_absolute() else story_dir / listed_path
            try:
                if candidate.resolve() == resolved or Path(str(listed)).name == resolved.name:
                    already = True
                    break
            except OSError:
                if Path(str(listed)).name == resolved.name:
                    already = True
                    break
        if not already:
            try:
                items.append(resolved.relative_to(story_dir.resolve()).as_posix())
            except ValueError:
                items.append(str(resolved))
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
    negatives.extend(prop_negatives)
    if not s2v:
        negatives.append(SINGING_NEGATIVES)
    from opsis.storyboard import merge_negative

    shot["composed_negative_prompt"] = merge_negative(*negatives)


def apply_continuity(board: dict[str, Any], *, storyboard_dir: str | Path, personas: dict[str, Any] | None = None) -> dict[str, Any]:
    base = Path(storyboard_dir)
    bible = load_props_bible(board, base)
    if bible:
        from opsis.schema import load_props_bible_doc

        try:
            bible, _warnings = load_props_bible_doc(bible)
        except Exception:
            bible = {"props": {}}
        bible_file = props_bible_path(board, base)
        if bible_file is not None:
            bible["_bible_dir"] = str(bible_file.resolve().parent)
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
        )
    return board


def _active_prop_state(prop: dict[str, Any], declared_state: str | None) -> tuple[str | None, dict[str, Any] | None]:
    states = prop.get("states") if isinstance(prop.get("states"), dict) else {}
    if declared_state:
        state = states.get(declared_state)
        return declared_state, state if isinstance(state, dict) else None
    if "default" in states and isinstance(states.get("default"), dict):
        return "default", states["default"]
    return None, None


def _prop_reference_path(prop: dict[str, Any], state: dict[str, Any] | None) -> str | None:
    refs = prop.get("canonical_refs") if isinstance(prop.get("canonical_refs"), list) else []
    if not refs:
        return None
    ref_key = (state or {}).get("ref_key") if isinstance(state, dict) else None
    chosen = None
    if isinstance(ref_key, str) and ref_key:
        for ref in refs:
            if isinstance(ref, dict) and (ref.get("angle") == ref_key or ref.get("path") == ref_key):
                chosen = ref
                break
    if chosen is None:
        chosen = refs[0] if isinstance(refs[0], dict) else {"path": refs[0]}
    path = chosen.get("path") if isinstance(chosen, dict) else None
    return str(path) if path else None


def _lint_declared_props(board: dict[str, Any], storyboard_dir: Path) -> list[str]:
    from opsis.schema import load_props_bible_doc

    errors: list[str] = []
    shots = [shot for shot in board.get("shots") or [] if isinstance(shot, dict) and shot.get("props")]
    if not shots:
        return errors
    bible_file = props_bible_path(board, storyboard_dir)
    if bible_file is None:
        for shot in shots:
            errors.append(f"{shot.get('id')}: props declared but no props bible found; add props.json or set props_bible")
        return errors
    try:
        raw = json.loads(bible_file.read_text(encoding="utf-8"))
        bible, _warnings = load_props_bible_doc(raw)
    except Exception:
        bible = {"props": {}}
    props = bible.get("props") if isinstance(bible.get("props"), dict) else {}
    bible_dir = bible_file.resolve().parent
    for shot in shots:
        sid = str(shot.get("id") or "?")
        declared = shot.get("props")
        if not isinstance(declared, list):
            continue
        for item in declared:
            if not isinstance(item, dict):
                continue
            prop_id = str(item.get("id") or "")
            prop = props.get(prop_id)
            if not isinstance(prop, dict):
                errors.append(f"{sid}: unknown prop id {prop_id}")
                continue
            state_name = item.get("state") if isinstance(item.get("state"), str) else None
            states = prop.get("states") if isinstance(prop.get("states"), dict) else {}
            if state_name and state_name not in states:
                known = ", ".join(states) if states else ""
                errors.append(f"{sid}: prop {prop_id} has no state {state_name}; known states: {known}")
                continue
            _name, state = _active_prop_state(prop, state_name)
            refs = prop.get("canonical_refs") if isinstance(prop.get("canonical_refs"), list) else []
            if not refs:
                errors.append(f"{sid}: prop {prop_id} has no reference image")
                continue
            rel = _prop_reference_path(prop, state)
            if not rel:
                errors.append(f"{sid}: prop {prop_id} has no reference image")
                continue
            ref_path = Path(rel)
            resolved = ref_path if ref_path.is_absolute() else bible_dir / ref_path
            if not resolved.is_file():
                errors.append(f"{sid}: prop {prop_id} reference not found: {rel}")
    return errors


def lint_storyboard(board: dict[str, Any], *, storyboard_dir: str | Path | None = None) -> list[str]:
    """Prescriptive continuity errors for a storyboard, before rendering."""
    errors: list[str] = []
    bible = load_props_bible(board, Path(storyboard_dir or "."))
    if storyboard_dir is not None:
        errors.extend(_lint_declared_props(board, Path(storyboard_dir)))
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
        handoff = shot.get("prop_handoff")
        if handoff is not None:
            if not isinstance(handoff, dict) or not all(str(handoff.get(k) or "").strip() for k in ("giver", "receiver", "prop")):
                errors.append(
                    f"{sid}: prop_handoff must be an object with giver, receiver, and prop. "
                    "The prompt will read 'X gives Y to Z, Z keeps it'."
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


PROP_LIMIT_ROWS = (
    {
        "id": "#22",
        "capability": "moving props",
        "reliability": "sometimes",
        "workaround": "Hold the prop still and move the camera, or cut on the action.",
        "pattern": re.compile(r"\b(swings?|waves?|throws?|tosses|spins?|twirls?|brandish\w*)\b", re.IGNORECASE),
    },
    {
        "id": "#23",
        "capability": "brief occlusion",
        "reliability": "sometimes",
        "workaround": "Keep the prop visible, or cut on the action and show it again in the next shot.",
        "pattern": re.compile(
            r"behind (his|her|their|the) back|\b(hides?|hidden|covers?|pockets?)\b|out of (frame|sight|view)",
            re.IGNORECASE,
        ),
    },
    {
        "id": "N1",
        "capability": "fine markings or small text while moving",
        "reliability": "not yet",
        "workaround": "Insert a static close-up of the prop.",
        "pattern": re.compile(r"\b(engraving|inscription|markings?|logo|lettering)\b", re.IGNORECASE),
        "needs_motion": True,
    },
    {
        "id": "N2",
        "capability": "two-handed manipulation",
        "reliability": "not yet",
        "workaround": "Cut on the action; show the before state and the after state in separate shots.",
        "pattern": re.compile(
            r"\b(cuts?|cutting|slices?|slicing|carves?|carving|sheathes|sheathing|unsheath\w*|ties|tying|unscrews?|unscrewing)\b"
            r"|draws? the (knife|blade)",
            re.IGNORECASE,
        ),
    },
    {
        "id": "N3",
        "capability": "prop handoffs between people",
        "reliability": "not yet",
        "workaround": "Cut on the action; show the giver holding it, then the receiver holding it.",
        "pattern": re.compile(
            r"hands? (it|the \w+) to|passes (it|the \w+) to|gives (it|the \w+) to",
            re.IGNORECASE,
        ),
    },
)


FIGURATIVE_RE = re.compile(
    r"\bcut(?:s|ting)? through the (?:darkness|night|gloom|shadows?|air)\b"
    r"|\bsheath of (?:light|darkness|cloud)\b",
    re.IGNORECASE,
)
STATIC_PROP_STATES = {"worn", "resting"}
N2_VERB_RE = re.compile(
    r"\b(cuts?|cutting|slices?|slicing|carves?|carving|sheathes|sheathing|unsheath\w*|ties|tying|unscrews?|unscrewing)\b"
    r"|draws? the (knife|blade)",
    re.IGNORECASE,
)


def _hero_props(shot: dict[str, Any], bible: dict[str, Any]) -> list[dict[str, Any]]:
    props_map = bible.get("props") if isinstance(bible.get("props"), dict) else {}
    found: list[dict[str, Any]] = []
    for item in shot.get("props") or []:
        if not isinstance(item, dict):
            continue
        prop_id = str(item.get("id") or "")
        prop = props_map.get(prop_id) if isinstance(props_map.get(prop_id), dict) else {}
        role = item.get("role") if item.get("role") in {"hero", "supporting", "background"} else prop.get("tier")
        if role == "hero" and prop_id:
            found.append({
                "id": prop_id,
                "state": item.get("state") if isinstance(item.get("state"), str) else None,
                "prop": prop,
            })
    return found


def _prop_aliases(prop_id: str, prop: dict[str, Any]) -> list[str]:
    names = [prop_id, prop_id.replace("-", " ")]
    if isinstance(prop.get("name"), str) and prop["name"].strip():
        names.append(prop["name"].strip())
    for label in prop.get("detect_labels") or []:
        if isinstance(label, str) and label.strip():
            names.append(label.strip())
    # Longer names first so "fixed-blade knife" wins over "knife".
    unique: list[str] = []
    for name in sorted(set(names), key=len, reverse=True):
        if name and name not in unique:
            unique.append(name)
    return unique


def _alias_pattern(aliases: list[str]) -> re.Pattern[str] | None:
    if not aliases:
        return None
    parts = [re.escape(alias) for alias in aliases]
    return re.compile(r"\b(?:" + "|".join(parts) + r")\b", re.IGNORECASE)


def _clause_around(text: str, start: int, end: int) -> str:
    left = max(text.rfind(".", 0, start), text.rfind(";", 0, start), text.rfind(",", 0, start))
    rights = [pos for pos in (text.find(".", end), text.find(";", end), text.find(",", end)) if pos != -1]
    right = min(rights) if rights else len(text)
    return text[left + 1:right]


def _n2_targets_prop(text: str, aliases: list[str]) -> bool:
    alias_re = _alias_pattern(aliases)
    if alias_re is None:
        return False
    cleaned = FIGURATIVE_RE.sub(" ", text)
    for match in N2_VERB_RE.finditer(cleaned):
        clause = _clause_around(cleaned, match.start(), match.end())
        if alias_re.search(clause):
            return True
    return False


def prop_limit_advisories(board: dict[str, Any], *, storyboard_dir: str | Path | None = None) -> list[str]:
    """Warn-only advisories for hero-prop shots that ask for unreliable actions."""
    bible: dict[str, Any] = {"props": {}}
    if storyboard_dir is not None:
        raw = load_props_bible(board, Path(storyboard_dir))
        if raw:
            from opsis.schema import load_props_bible_doc

            try:
                bible, _warnings = load_props_bible_doc(raw)
            except Exception:  # noqa: BLE001
                bible = {"props": {}}
    advisories: list[str] = []
    motion = PROP_LIMIT_ROWS[0]["pattern"]
    for shot in board.get("shots") or []:
        if not isinstance(shot, dict):
            continue
        heroes = _hero_props(shot, bible)
        if not heroes:
            continue
        text = FIGURATIVE_RE.sub(" ", _text(shot, "keyframe_prompt", "motion_prompt", "acting_beats"))
        sid = str(shot.get("id") or "?")
        for row in PROP_LIMIT_ROWS:
            for hero in heroes:
                prop_id = str(hero["id"])
                aliases = _prop_aliases(prop_id, hero.get("prop") or {})
                if row["id"] == "N2":
                    matched = _n2_targets_prop(text, aliases)
                    state = str(hero.get("state") or "").strip().lower()
                    if state in STATIC_PROP_STATES and not matched:
                        matched = False
                else:
                    matched = bool(row["pattern"].search(text))
                    if row.get("needs_motion") and not motion.search(text):
                        matched = False
                    if row["id"] == "N3" and isinstance(shot.get("prop_handoff"), dict):
                        matched = True
                if not matched:
                    continue
                advisories.append(
                    f"{sid}: warning: hero prop {prop_id} asks for {row['capability']} "
                    f"(docs/PROP-LIMITS.md row {row['id']}, {row['reliability']}). "
                    f"Suggested workaround: {row['workaround']}"
                )
    return advisories


def lint_warnings(board: dict[str, Any], *, storyboard_dir: str | Path | None = None) -> list[str]:
    """Deprecation warnings for legacy prop flags. These are not lint errors."""
    found: list[str] = []
    for shot in board.get("shots") or []:
        if isinstance(shot, dict) and _legacy_prop_flags(shot):
            found.append(f"{shot.get('id')}: {LEGACY_PROP_WARNING}")
    from opsis.persona_direction import mood_adjective_warnings, preset_name, resolve_direction

    found.extend(mood_adjective_warnings(board))
    if preset_name(board):
        try:
            resolve_direction(board, storyboard_dir=storyboard_dir)
        except (OSError, ValueError) as exc:
            found.append(f"persona_direction: warning: {exc}")
    return found
