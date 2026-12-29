"""Deterministic beat-locked storyboard builder.

Reads a Melos manifest, an audio file, or both, and writes an
opsis-storyboard/1 shot list of 5-8 second clips.
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any

from opsis.provenance import safe_relpath
from opsis.schema import STORYBOARD_SCHEMA, validate_storyboard

MIN_SHOT_S = 5.0
MAX_SHOT_S = 8.0
TARGET_SHOT_S = 6.5

PROFILE_SIZE = {
    "24gb-3090": (832, 480),
    "16gb": (832, 480),
    "plan-only": (832, 480),
    "nvidia-24g": (832, 480),
    "nvidia-16g": (832, 480),
    "nvidia-12g": (832, 480),
    "amd-rocm-24g": (832, 480),
    "amd-rocm-16g": (832, 480),
    "bc250-16g": (832, 480),
    "cpu-orchestrator": (832, 480),
}

SMALL_PROFILES = {
    "16gb",
    "nvidia-16g",
    "nvidia-12g",
    "amd-rocm-16g",
    "bc250-16g",
    "cpu-orchestrator",
}

_TIME_RE = re.compile(r"^\[(\d{1,2}):(\d{2})(?:\.(\d+))?\]\s*(.*)$")
_CLOSEUP_RE = re.compile(r"\[(?:close-up|closeup|vocal close-up)\]", re.IGNORECASE)


def probe_duration(path: str | Path) -> float | None:
    try:
        proc = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1",
                str(path),
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0:
        return None
    try:
        return float(proc.stdout.strip())
    except ValueError:
        return None


def _dig_duration(doc: Any) -> float | None:
    if not isinstance(doc, dict):
        return None
    for key in ("duration_s", "duration", "audio_duration_s"):
        value = doc.get(key)
        if isinstance(value, (int, float)) and value > 0:
            return float(value)
    for key in ("audio", "track", "analysis", "render", "output"):
        nested = doc.get(key)
        found = _dig_duration(nested)
        if found:
            return found
    return None


def _dig_bpm(doc: Any) -> float | None:
    if not isinstance(doc, dict):
        return None
    value = doc.get("bpm")
    if isinstance(value, (int, float)) and value > 0:
        return float(value)
    for key in ("audio", "track", "analysis", "job", "profile"):
        found = _dig_bpm(doc.get(key))
        if found:
            return found
    return None


def _dig_beats(doc: Any) -> list[float]:
    if not isinstance(doc, dict):
        return []
    grid = doc.get("beat_grid")
    if isinstance(grid, dict) and isinstance(grid.get("beats_s"), list):
        return [float(x) for x in grid["beats_s"] if isinstance(x, (int, float))]
    if isinstance(doc.get("beats_s"), list):
        return [float(x) for x in doc["beats_s"] if isinstance(x, (int, float))]
    if isinstance(doc.get("beats"), list) and doc["beats"] and isinstance(doc["beats"][0], (int, float)):
        return [float(x) for x in doc["beats"]]
    for key in ("audio", "analysis", "track"):
        found = _dig_beats(doc.get(key))
        if found:
            return found
    return []


def _manifest_audio_candidates(manifest_path: Path, doc: dict[str, Any]) -> list[Path]:
    names: list[str] = []
    outputs = doc.get("outputs")
    if isinstance(outputs, dict):
        names.extend(str(k) for k in outputs)
    for key in ("audio", "output", "mix"):
        value = doc.get(key)
        if isinstance(value, str):
            names.append(value)
        elif isinstance(value, dict):
            for sub in ("path", "file", "mix"):
                if isinstance(value.get(sub), str):
                    names.append(value[sub])
    found: list[Path] = []
    for name in names:
        p = Path(name)
        if not p.is_absolute():
            p = manifest_path.parent / p
        if p.suffix.lower() in {".wav", ".mp3", ".flac", ".ogg", ".m4a"} and p.exists():
            found.append(p)
    return found


def parse_lyrics(text: str) -> list[dict[str, Any]]:
    lines: list[dict[str, Any]] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = _TIME_RE.match(line)
        if match:
            minutes = int(match.group(1))
            seconds = int(match.group(2))
            frac = match.group(3) or "0"
            t = minutes * 60 + seconds + float(f"0.{frac}")
            body = match.group(4).strip()
        else:
            t = None
            body = line
        lines.append({
            "time_s": t,
            "text": body,
            "close_up": bool(_CLOSEUP_RE.search(line)),
        })
    return lines


def _snap(t: float, beats: list[float], lo: float, hi: float) -> float:
    if not beats:
        return t
    candidates = [b for b in beats if lo <= b <= hi]
    if not candidates:
        return t
    return min(candidates, key=lambda b: (abs(b - t), b))


def split_shots(duration_s: float, beats: list[float] | None = None) -> list[tuple[float, float]]:
    """Split a timeline into contiguous shots, each ideally 5-8 seconds."""
    beats = beats or []
    if duration_s <= 0:
        raise ValueError("duration must be positive")
    if duration_s <= MAX_SHOT_S:
        return [(0.0, round(duration_s, 3))]

    bounds = [0.0]
    t = 0.0
    guard = 0
    while duration_s - t > MAX_SHOT_S + 1e-6:
        guard += 1
        if guard > 10000:
            raise RuntimeError("shot split did not converge")
        end = t + TARGET_SHOT_S
        remaining = duration_s - end
        if remaining < MIN_SHOT_S:
            end = duration_s - MIN_SHOT_S
        lo = t + MIN_SHOT_S
        hi = min(t + MAX_SHOT_S, duration_s - MIN_SHOT_S if duration_s - t > MAX_SHOT_S else duration_s)
        if hi < lo:
            hi = lo
        end = _snap(end, beats, lo, hi)
        end = min(max(end, lo), hi)
        if end <= t + 0.05:
            end = min(t + TARGET_SHOT_S, duration_s)
        bounds.append(round(end, 3))
        t = end

    bounds.append(round(duration_s, 3))
    shots = [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]

    # Merge a short tail into the previous shot when the union still fits.
    if len(shots) >= 2:
        last_start, last_end = shots[-1]
        prev_start, prev_end = shots[-2]
        if (last_end - last_start) < MIN_SHOT_S and (last_end - prev_start) <= MAX_SHOT_S + 1e-6:
            shots[-2] = (prev_start, last_end)
            shots.pop()
    return shots


def _lyric_for_window(lines: list[dict[str, Any]], start: float, end: float, duration: float) -> tuple[str | None, bool]:
    if not lines:
        return None, False
    timed = [ln for ln in lines if ln["time_s"] is not None]
    if timed:
        chosen = [ln for ln in timed if start - 1e-6 <= float(ln["time_s"]) < end - 1e-9]
        if not chosen:
            # nearest preceding line
            prev = [ln for ln in timed if float(ln["time_s"]) <= start]
            chosen = prev[-1:] if prev else []
    else:
        # Spread untimed lines evenly across the song.
        n = len(lines)
        chosen = []
        for i, ln in enumerate(lines):
            a = duration * i / n
            b = duration * (i + 1) / n
            if a < end and b > start:
                chosen.append(ln)
    if not chosen:
        return None, False
    text = " / ".join(ln["text"] for ln in chosen if ln["text"])
    close = any(ln["close_up"] for ln in chosen)
    return (text or None), close


def build_storyboard(
    *,
    melos_manifest: str | Path | None = None,
    audio: str | Path | None = None,
    lyrics: str | Path | None = None,
    beats_path: str | Path | None = None,
    profile: str = "24gb-3090",
    fps: int = 24,
    seed: int = 1000,
    style_prompt: str = "original cinematic scene, coherent lighting, natural motion",
    lip_sync_vocals: bool = False,
    base_dir: str | Path | None = None,
) -> dict[str, Any]:
    doc: dict[str, Any] = {}
    source_kind = "manual"
    source_path: str | None = None
    duration: float | None = None
    bpm: float | None = None
    beats: list[float] = []

    if melos_manifest is not None:
        mp = Path(melos_manifest)
        doc = json.loads(mp.read_text(encoding="utf-8"))
        if not isinstance(doc, dict):
            raise ValueError("Melos manifest must be a JSON object")
        source_kind = "melos-manifest"
        source_path = safe_relpath(mp, base_dir or mp.parent)
        duration = _dig_duration(doc)
        bpm = _dig_bpm(doc)
        beats = _dig_beats(doc)
        if duration is None:
            for cand in _manifest_audio_candidates(mp, doc):
                duration = probe_duration(cand)
                if duration:
                    break

    if audio is not None:
        ap = Path(audio)
        probed = probe_duration(ap)
        if probed:
            duration = probed
        if source_kind == "manual":
            source_kind = "audio"
            source_path = safe_relpath(ap, base_dir or ap.parent)

    if beats_path is not None:
        beat_doc = json.loads(Path(beats_path).read_text(encoding="utf-8"))
        if isinstance(beat_doc, list):
            beats = [float(x) for x in beat_doc]
        else:
            beats = _dig_beats(beat_doc) or beats

    if duration is None:
        raise ValueError("could not determine duration; pass --audio or a Melos manifest with duration_s")

    lyric_lines: list[dict[str, Any]] = []
    if lyrics is not None:
        lyric_lines = parse_lyrics(Path(lyrics).read_text(encoding="utf-8"))

    width, height = PROFILE_SIZE.get(profile, (832, 480))
    windows = split_shots(float(duration), beats)
    shots: list[dict[str, Any]] = []
    for i, (start, end) in enumerate(windows):
        lyric, close = _lyric_for_window(lyric_lines, start, end, float(duration))
        lip = bool(close or (lip_sync_vocals and lyric))
        snippet = f" Scene cue: {lyric}." if lyric else ""
        shots.append({
            "id": f"shot-{i + 1:03d}",
            "index": i,
            "start_s": round(start, 3),
            "end_s": round(end, 3),
            "duration_s": round(end - start, 3),
            "seed": int(seed) + i * 17,
            "keyframe_prompt": f"{style_prompt}. Still keyframe for seconds {start:.2f}-{end:.2f}.{snippet}",
            "motion_prompt": f"{style_prompt}. Gentle continuous camera motion, stable subject.{snippet}",
            "mode": "s2v" if lip else "i2v",
            "lip_sync": lip,
            "model": "wan2.2-s2v-14b" if lip and profile not in SMALL_PROFILES else ("wan2.2-ti2v-5b" if profile in SMALL_PROFILES or lip else "wan2.2-i2v-a14b"),
            "lyric": lyric,
            "guidance_scale": 5.0,
        })

    board = {
        "schema": STORYBOARD_SCHEMA,
        "source": {"kind": source_kind, "path": source_path},
        "duration_s": round(float(duration), 3),
        "bpm": bpm,
        "fps": int(fps),
        "width": width,
        "height": height,
        "aspect": "16:9",
        "profile": profile,
        "shots": shots,
    }
    return validate_storyboard(board)


# ---------------------------------------------------------------------------
# Persona, look, acting-beat, and negative-prompt composition
# ---------------------------------------------------------------------------

_CLOSE_RE = re.compile(r"\b(close[- ]?up|closeup|extreme close|tight close|macro)\b", re.IGNORECASE)
_WIDE_RE = re.compile(r"\b(wide|full[- ]length|aerial|establishing|long shot)\b", re.IGNORECASE)


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip().lower().rstrip(".")


def _contains(haystack: str, needle: str) -> bool:
    n = _norm(needle)
    return bool(n) and n in _norm(haystack)


def _join_unique(parts: list[str], sep: str = ". ") -> str:
    out: list[str] = []
    for part in parts:
        text = (part or "").strip()
        if not text:
            continue
        if any(_contains(existing, text) for existing in out):
            continue
        out = [existing for existing in out if not _contains(text, existing)]
        out.append(text)
    cleaned = [p.rstrip(" .,;") for p in out]
    return sep.join(cleaned)


def beats_text(beats: Any) -> str:
    if beats is None:
        return ""
    if isinstance(beats, str):
        return beats.strip()
    if isinstance(beats, list):
        return "; ".join(str(b).strip().rstrip(".") for b in beats if str(b).strip())
    return ""


def split_negative(text: Any) -> list[str]:
    if not isinstance(text, str):
        return []
    return [part.strip() for part in text.split(",") if part.strip()]


def merge_negative(*texts: Any) -> str:
    seen: set[str] = set()
    out: list[str] = []
    for text in texts:
        items = text if isinstance(text, list) else split_negative(text)
        for item in items:
            key = _norm(str(item))
            if key and key not in seen:
                seen.add(key)
                out.append(str(item).strip())
    return ", ".join(out)


def _custom_looks(board: dict[str, Any]) -> dict[str, dict[str, Any]]:
    from opsis.personas import normalize_looks

    return normalize_looks(board.get("custom_looks"))


def shot_persona_name(shot: dict[str, Any], board: dict[str, Any], cli_persona: str | None) -> str | None:
    """Per-shot persona (null opts out) wins over CLI, which wins over the storyboard default."""
    if "persona" in shot:
        value = shot.get("persona")
        return value if isinstance(value, str) and value.strip() else None
    if cli_persona:
        return cli_persona
    value = board.get("persona")
    return value if isinstance(value, str) and value.strip() else None


def resolve_look(
    shot: dict[str, Any],
    board: dict[str, Any],
    persona: dict[str, Any] | None,
    cli_look: str | None,
) -> tuple[str | None, str, str | None]:
    """Return (look name, wardrobe text, warning).

    Priority: shot wardrobe text > shot look > CLI --look > storyboard look >
    storyboard wardrobe > persona default_look. Custom looks in the storyboard
    override persona looks with the same name.
    """
    from opsis.personas import slugify

    looks: dict[str, dict[str, Any]] = {}
    if persona:
        looks.update(persona.get("looks") or {})
    looks.update(_custom_looks(board))

    if isinstance(shot.get("wardrobe"), str) and shot["wardrobe"].strip():
        return shot.get("look"), shot["wardrobe"].strip(), None
    name = None
    for candidate in (shot.get("look"), cli_look, board.get("look")):
        if isinstance(candidate, str) and candidate.strip():
            name = candidate.strip()
            break
    if name is None and isinstance(board.get("wardrobe"), str) and board["wardrobe"].strip():
        return None, board["wardrobe"].strip(), None
    if name is None and persona and isinstance(persona.get("default_look"), str):
        name = persona["default_look"]
    if name is None:
        return None, "", None
    key = slugify(name)
    look = looks.get(key)
    if look is None:
        # An unknown look name is used as literal wardrobe text if it has spaces.
        if " " in name:
            return None, name, None
        return name, "", f"look '{name}' is not defined in the persona or custom_looks"
    text = str(look.get("description") or "").strip()
    accessories = look.get("accessories")
    if isinstance(accessories, list) and accessories:
        text = _join_unique([text, ", ".join(str(a) for a in accessories)], sep=", ")
    elif isinstance(accessories, str) and accessories.strip():
        text = _join_unique([text, accessories], sep=", ")
    return key, text, None


def identity_for_shot(persona: dict[str, Any], shot: dict[str, Any]) -> str:
    full = str(persona.get("identity_full") or "").strip()
    short = str(persona.get("identity_short") or "").strip() or full
    prompt = str(shot.get("keyframe_prompt") or "")
    if shot.get("mode") == "s2v" or shot.get("lip_sync"):
        return full
    if _WIDE_RE.search(prompt) and not _CLOSE_RE.search(prompt.split(",")[0]):
        return short
    if _CLOSE_RE.search(prompt):
        return full
    return full


def compose_prompt(identity: str, wardrobe: str, shot_prompt: str, beats: str, persona_name: str | None = None) -> str:
    """[identity] + [look/wardrobe] + [shot prompt] + [acting beats], without duplicating text."""
    base = (shot_prompt or "").strip()
    prefix: list[str] = []
    if identity and not _contains(base, identity):
        label = (persona_name or "").strip()
        if label and not label.startswith(("/", ".")) and "/" not in label:
            prefix.append(f"{label[:1].upper() + label[1:]}, {identity}" if not _contains(identity, label) else identity)
        else:
            prefix.append(identity)
    if wardrobe and not _contains(base, wardrobe):
        prefix.append("wearing " + wardrobe if not _norm(wardrobe).startswith("wearing") else wardrobe)
    pieces = []
    if prefix:
        pieces.append(", ".join(p.rstrip(" .,;") for p in prefix))
    if base:
        pieces.append(base)
    text = ". ".join(p.rstrip(" .,;") for p in pieces if p)
    if beats and not _contains(text, beats):
        text = (text.rstrip(" .,;") + ". Acting: " + beats.rstrip(" .,;")).lstrip(". ")
    return text + ("." if text and not text.endswith((".", "!", "?")) else "")


def prepare_board(
    board: dict[str, Any],
    *,
    storyboard_dir: str | Path,
    persona: str | None = None,
    look: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return a copy of the board whose shots carry composed prompts and attachments.

    Adds to each shot: composed_prompt, composed_keyframe_prompt,
    composed_negative_prompt, and _opsis (resolution notes). The original
    prompt fields are left untouched so QA retries can still edit motion_prompt.
    """
    import copy

    from opsis.personas import PersonaError, reference_image_path, resolve_persona

    out = copy.deepcopy(board)
    base = Path(storyboard_dir)
    cache: dict[str, dict[str, Any] | None] = {}
    warnings: list[str] = []
    notes: dict[str, Any] = {}

    def load(name: str) -> dict[str, Any] | None:
        if name not in cache:
            try:
                cache[name] = resolve_persona(name, storyboard_dir=base)
            except PersonaError as exc:
                cache[name] = None
                warnings.append(str(exc))
        return cache[name]

    for shot in out["shots"]:
        pname = shot_persona_name(shot, out, persona)
        pdoc = load(pname) if pname else None
        opted_out = "persona" in shot and not pname
        if opted_out and not (shot.get("look") or shot.get("wardrobe")):
            look_name, wardrobe, warn = None, "", None
        else:
            # Works with or without a loaded persona: custom_looks live in the storyboard.
            look_name, wardrobe, warn = resolve_look(shot, out, pdoc, look)
        if warn:
            warnings.append(f"{shot['id']}: {warn}")
        identity = identity_for_shot(pdoc, shot) if pdoc else ""
        beats = beats_text(shot.get("acting_beats"))
        display = (pdoc.get("name") if pdoc else None) or (pname if pname and "/" not in pname else None)
        motion = str(shot.get("motion_prompt") or shot.get("keyframe_prompt") or "")
        keyframe_prompt = str(shot.get("keyframe_prompt") or motion)
        if pdoc or wardrobe or beats:
            shot["composed_prompt"] = compose_prompt(identity, wardrobe, motion, beats, display)
            shot["composed_keyframe_prompt"] = compose_prompt(identity, wardrobe, keyframe_prompt, "", display)
        negative = merge_negative(
            out.get("negative_prompt") or out.get("negative_prompt_default"),
            shot.get("negative_prompt"),
            (pdoc or {}).get("never_list") if pdoc else None,
        )
        if negative:
            shot["composed_negative_prompt"] = negative
        face = reference_image_path(pdoc, "face_sheet") if pdoc else None
        body = reference_image_path(pdoc, "reference_sheet") if pdoc else None
        portrait = reference_image_path(pdoc, "portrait") if pdoc else None
        shot["_opsis"] = {
            "persona": (pdoc.get("id") if pdoc else None),
            "persona_requested": pname,
            "persona_found": bool(pdoc) if pname else None,
            "look": look_name,
            "wardrobe": wardrobe or None,
            "acting_beats": beats or None,
            "portrait": str(portrait) if portrait else None,
            "face_sheet": str(face) if face else None,
            "reference_sheet": str(body) if body else None,
            "storyboard_dir": str(base.resolve()),
        }
    from opsis.continuity import apply_continuity
    from opsis.persona_direction import append_direction, assign_beats, direction_clause, resolve_direction

    apply_continuity(out, storyboard_dir=base, personas={k: v for k, v in cache.items() if v})
    try:
        direction = resolve_direction(out, storyboard_dir=base)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        direction = None
        warnings.append(str(exc))
    if direction:
        assigned = assign_beats(out, direction)
        for shot in out["shots"]:
            beat = assigned.get(str(shot.get("id") or ""))
            if not beat:
                continue
            clause = direction_clause(direction, beat)
            shot["composed_prompt"] = append_direction(str(shot.get("composed_prompt") or ""), clause)
            shot["composed_keyframe_prompt"] = append_direction(str(shot.get("composed_keyframe_prompt") or ""), clause)
            info = dict(shot.get("_opsis") or {})
            info["persona_direction"] = clause
            info["persona_beat"] = beat
            if direction.get("preset"):
                info["persona_direction_preset"] = direction["preset"]
            shot["_opsis"] = info
    for name, doc in cache.items():
        notes[name] = {"found": doc is not None, "location": (doc or {}).get("_location")}
    report = {
        "personas": notes,
        "cli_persona": persona,
        "cli_look": look,
        "warnings": sorted(set(warnings)),
    }
    return out, report
