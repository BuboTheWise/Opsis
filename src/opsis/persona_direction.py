"""Project-level persona demeanor, injected as actions rather than mood adjectives."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

# Canon: the video model obeys mood adjectives literally, and they stack.
MOOD_ADJECTIVE_RE = re.compile(
    r"\b(?:sultry|seductive|sexy|deadpan|knowing|dry)\b|\bmock innocence\b",
    re.IGNORECASE,
)
PRESET_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*/[a-z0-9]+(?:-[a-z0-9]+)*$")

_HANDS_ONLY_RE = re.compile(
    r"no face or head in frame|hands[- ]only|close-up of (?:her |his |the )?hands|"
    r"\bhands assembling\b",
    re.IGNORECASE,
)
_FACE_OR_BODY_RE = re.compile(
    r"\b(?:face|eyes|gaze|head|body|standing|seated|sitting|walking|close-up|"
    r"medium shot|medium close-up|full[- ]length|full body|portrait)\b",
    re.IGNORECASE,
)


def preset_name(board: dict[str, Any]) -> str | None:
    raw = board.get("persona_direction")
    if isinstance(raw, str) and PRESET_RE.match(raw.strip()):
        return raw.strip()
    if isinstance(raw, dict):
        preset = raw.get("preset")
        if isinstance(preset, str) and PRESET_RE.match(preset.strip()):
            return preset.strip()
    return None


def load_preset(name: str, *, storyboard_dir: str | Path | None = None) -> dict[str, Any]:
    """Load ``persona/preset`` from the persona folder, then the bundled copy."""
    from opsis.personas import PersonaError, bundled_personas_dir, resolve_persona

    persona_id, preset_id = name.split("/", 1)
    candidates: list[Path] = []
    try:
        persona = resolve_persona(persona_id, storyboard_dir=storyboard_dir)
        folder = persona.get("_dir")
        if folder:
            candidates.append(Path(str(folder)) / "directions" / f"{preset_id}.json")
    except PersonaError:
        pass
    candidates.append(bundled_personas_dir() / persona_id / "directions" / f"{preset_id}.json")
    if storyboard_dir is not None:
        candidates.append(Path(storyboard_dir) / "personas" / persona_id / "directions" / f"{preset_id}.json")
    seen: set[Path] = set()
    for path in candidates:
        resolved = path.resolve() if path.exists() else path
        if resolved in seen:
            continue
        seen.add(resolved)
        if not path.is_file():
            continue
        doc = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(doc, dict):
            doc["_preset"] = name
            return doc
    raise FileNotFoundError(f"persona direction preset not found: {name}")


def resolve_direction(
    board: dict[str, Any],
    *,
    storyboard_dir: str | Path | None = None,
) -> dict[str, Any] | None:
    raw = board.get("persona_direction")
    preset = preset_name(board)
    loaded: dict[str, Any] = {}
    if preset:
        loaded = load_preset(preset, storyboard_dir=storyboard_dir)
    inline = raw if isinstance(raw, dict) else {}
    baseline = str(inline.get("baseline") or loaded.get("baseline") or "").strip()
    guardrails = str(inline.get("guardrails") or loaded.get("guardrails") or "").strip()
    source_beats = inline.get("beats") if isinstance(inline.get("beats"), list) else loaded.get("beats")
    beats = [str(item).strip() for item in (source_beats or []) if str(item).strip()]
    closer = str(inline.get("closer") or loaded.get("closer") or "").strip()
    if not baseline and not beats and not closer:
        return None
    return {
        "baseline": baseline,
        "guardrails": guardrails,
        "beats": beats,
        "closer": closer,
        "preset": preset,
    }


def shot_shows_face_or_body(shot: dict[str, Any], board: dict[str, Any]) -> bool:
    """True when this persona shot shows a face or a body, not only hands."""
    from opsis.continuity import shot_has_persona

    if not shot_has_persona(shot, board):
        return False
    text = " ".join(
        str(shot.get(key) or "")
        for key in ("keyframe_prompt", "motion_prompt", "framing", "shot_type")
    )
    if _HANDS_ONLY_RE.search(text) and not _FACE_OR_BODY_RE.search(text):
        return False
    if re.search(r"no face or head in frame", text, re.IGNORECASE):
        return False
    return True


def scene_key(shot: dict[str, Any], board: dict[str, Any]) -> str:
    if isinstance(shot.get("scene_id"), str) and shot["scene_id"].strip():
        return shot["scene_id"].strip()
    sid = str(shot.get("id") or "")
    for scene in board.get("scenes") or []:
        if isinstance(scene, dict) and sid in (scene.get("shot_ids") or []):
            return str(scene.get("id") or sid)
    return sid


def assign_beats(board: dict[str, Any], direction: dict[str, Any]) -> dict[str, str]:
    """Assign one beat per eligible shot. Do not repeat a beat inside a scene."""
    beats = list(direction.get("beats") or [])
    closer = str(direction.get("closer") or "")
    used: dict[str, set[str]] = {}
    assigned: dict[str, str] = {}
    cursor = 0
    for shot in board.get("shots") or []:
        if not isinstance(shot, dict) or not shot_shows_face_or_body(shot, board):
            continue
        sid = str(shot.get("id") or "")
        scene = scene_key(shot, board)
        taken = used.setdefault(scene, set())
        override = shot.get("beat")
        choice = ""
        if isinstance(override, str) and override.strip().lower() == "closer" and closer:
            choice = closer
        elif isinstance(override, int) and not isinstance(override, bool) and beats:
            choice = beats[override % len(beats)]
        elif isinstance(override, str) and override.strip():
            wanted = override.strip()
            choice = wanted
        elif beats:
            for offset in range(len(beats)):
                candidate = beats[(cursor + offset) % len(beats)]
                if candidate not in taken:
                    choice = candidate
                    cursor = (cursor + offset + 1) % len(beats)
                    break
            if not choice:
                choice = beats[cursor % len(beats)]
                cursor = (cursor + 1) % len(beats)
        if choice:
            assigned[sid] = choice
            if choice != closer:
                taken.add(choice)
    return assigned


def direction_clause(direction: dict[str, Any], beat: str) -> str:
    parts = [part for part in (direction.get("baseline"), direction.get("guardrails"), beat) if part]
    return ". ".join(str(part) for part in parts)


def append_direction(text: str, clause: str) -> str:
    if not clause:
        return text
    if clause.lower() in (text or "").lower():
        return text
    base = (text or "").rstrip(" .,;")
    return (base + ". " + clause).strip() if base else clause


def mood_adjective_warnings(board: dict[str, Any]) -> list[str]:
    """Warn when a prompt uses mood adjectives instead of describing an action."""
    found: list[str] = []
    direction = board.get("persona_direction")
    blobs: list[tuple[str, str]] = []
    if isinstance(direction, dict):
        blobs.append((
            "persona_direction",
            " ".join(
                [str(direction.get("baseline") or ""), str(direction.get("closer") or "")]
                + [str(item) for item in (direction.get("beats") or [])]
            ),
        ))
    for shot in board.get("shots") or []:
        if not isinstance(shot, dict):
            continue
        blobs.append((
            str(shot.get("id") or "?"),
            " ".join(
                str(shot.get(key) or "")
                for key in ("keyframe_prompt", "motion_prompt", "acting_beats", "beat")
            ),
        ))
    for label, blob in blobs:
        hits = _unique_hits(blob)
        if not hits:
            continue
        if label == "persona_direction":
            found.append(
                "persona_direction: warning: mood adjectives "
                + ", ".join(hits)
                + " instead of an action. Describe what she does."
            )
        elif len(hits) >= 2:
            found.append(
                f"{label}: warning: prompt stacks mood adjectives "
                + ", ".join(hits)
                + " instead of an action. Describe what she does."
            )
        else:
            found.append(
                f"{label}: warning: prompt uses the mood adjective "
                + hits[0]
                + " instead of an action. Describe what she does."
            )
    return found


def _unique_hits(text: str) -> list[str]:
    hits: list[str] = []
    for match in MOOD_ADJECTIVE_RE.finditer(text or ""):
        token = re.sub(r"\s+", " ", match.group(0).lower())
        if token not in hits:
            hits.append(token)
    return hits
