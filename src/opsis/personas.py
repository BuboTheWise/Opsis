"""Generic, portable persona and look system for Opsis.

A persona is a small offline bundle: persona.json (schema opsis-persona/1)
plus its reference images. Opsis itself is persona-agnostic. Named remote
sources (such as the public Claudia canon) are thin importer adapters
registered in IMPORTERS.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

PERSONA_SCHEMA = "opsis-persona/1"
_SLUG_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
_USER_AGENT = "opsis-persona-importer/1 (+https://github.com/BuboTheWise/Opsis)"


class PersonaError(ValueError):
    """Raised when a persona cannot be found, read, or validated."""


def cache_root() -> Path:
    """Offline cache root: $OPSIS_CACHE_DIR, else $XDG_CACHE_HOME/opsis, else ~/.cache/opsis."""
    explicit = os.environ.get("OPSIS_CACHE_DIR")
    if explicit:
        return Path(explicit).expanduser()
    xdg = os.environ.get("XDG_CACHE_HOME")
    if xdg:
        return Path(xdg).expanduser() / "opsis"
    return Path.home() / ".cache" / "opsis"


def personas_cache_dir() -> Path:
    return cache_root() / "personas"


def bundled_personas_dir() -> Path:
    """Personas shipped inside the installed package (works offline, no network)."""
    return Path(__file__).resolve().parent / "data" / "personas"


def slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", str(text).strip().lower()).strip("-")
    return slug or "persona"


def _text(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, dict):
        for key in ("text", "description", "prompt", "value"):
            if isinstance(value.get(key), str):
                return value[key].strip()
    return ""


def _string_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    out: list[str] = []
    if isinstance(value, dict):
        value = list(value.values())
    if isinstance(value, list):
        for item in value:
            text = _text(item)
            if text:
                out.append(text)
    return out


def normalize_looks(value: Any) -> dict[str, dict[str, Any]]:
    """Accept a dict of name -> description/object, or a list of look objects."""
    looks: dict[str, dict[str, Any]] = {}
    if isinstance(value, dict):
        items = list(value.items())
    elif isinstance(value, list):
        items = []
        for entry in value:
            if isinstance(entry, dict):
                name = entry.get("id") or entry.get("name") or entry.get("slug")
                if name:
                    items.append((str(name), entry))
            elif isinstance(entry, str):
                items.append((entry, entry))
    else:
        return looks
    for name, entry in items:
        key = slugify(name)
        if isinstance(entry, str):
            looks[key] = {"description": entry.strip()}
        elif isinstance(entry, dict):
            look: dict[str, Any] = {"description": _text(entry)}
            for extra in ("name", "accessories", "mic", "role", "reference_image", "negative_prompt"):
                if extra in entry:
                    look[extra] = entry[extra]
            looks[key] = look
    return looks


def validate_persona(doc: Any) -> dict[str, Any]:
    errors: list[str] = []
    if not isinstance(doc, dict):
        raise PersonaError("persona must be a JSON object")
    if doc.get("schema_version") != PERSONA_SCHEMA:
        errors.append(f"schema_version must be {PERSONA_SCHEMA}")
    pid = doc.get("id")
    if not isinstance(pid, str) or not _SLUG_RE.match(pid):
        errors.append("id must be a kebab-case slug")
    if not isinstance(doc.get("identity_full"), str) or not doc.get("identity_full", "").strip():
        errors.append("identity_full must be a non-empty string")
    if "identity_short" in doc and not isinstance(doc["identity_short"], str):
        errors.append("identity_short must be a string")
    if "never_list" in doc and not (
        isinstance(doc["never_list"], list) and all(isinstance(x, str) for x in doc["never_list"])
    ):
        errors.append("never_list must be a list of strings")
    refs = doc.get("reference_images")
    if refs is not None and not isinstance(refs, (dict, list)):
        errors.append("reference_images must be an object or list")
    looks = doc.get("looks")
    if looks is not None and not isinstance(looks, (dict, list)):
        errors.append("looks must be an object or list")
    if errors:
        raise PersonaError("; ".join(errors))
    return doc


def _reference_map(refs: Any) -> dict[str, str]:
    out: dict[str, str] = {}
    if isinstance(refs, dict):
        for key, value in refs.items():
            if isinstance(value, str):
                out[slugify(key).replace("-", "_")] = value
            elif isinstance(value, dict) and isinstance(value.get("path"), str):
                out[slugify(key).replace("-", "_")] = value["path"]
    elif isinstance(refs, list):
        for i, value in enumerate(refs):
            if isinstance(value, str):
                out["face_sheet" if i == 0 else f"reference_{i + 1}"] = value
            elif isinstance(value, dict) and isinstance(value.get("path"), str):
                key = value.get("id") or value.get("name") or ("face_sheet" if i == 0 else f"reference_{i + 1}")
                out[slugify(str(key)).replace("-", "_")] = value["path"]
    return out


def _atomic_write(path: Path, content: bytes) -> None:
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(content)
        os.chmod(name, 0o644)
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def _sync_cached_references(path: Path, doc: dict[str, Any], persona: dict[str, Any]) -> None:
    """Add newly bundled reference images to an existing cached official persona.

    Existing custom references are preserved. Project folders and distributed
    snapshots are left unchanged.
    """
    pid = str(persona.get("id") or "")
    if path.name != "persona.json" or not _SLUG_RE.fullmatch(pid):
        return
    directory = path.parent.resolve()
    if directory.parent != personas_cache_dir().resolve():
        return
    bundled = bundled_personas_dir() / pid
    bundled_json = bundled / "persona.json"
    if directory == bundled.resolve() or not bundled_json.is_file():
        return
    try:
        bundled_doc = json.loads(bundled_json.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return
    if not isinstance(bundled_doc, dict):
        return

    refs = dict(persona.get("reference_images") or {})
    bundled_refs = _reference_map(bundled_doc.get("reference_images"))
    source = persona.get("source")
    source = source if isinstance(source, dict) else {}
    official_source = bool(source.get("bundled")) or (
        pid == "claudia" and str(source.get("url") or "").startswith("https://claudia.gallery/")
    )
    face = refs.get("face_sheet")
    # A custom face image takes priority over the bundled portrait.
    if face and face != bundled_refs.get("face_sheet"):
        return
    if not face and not official_source:
        body = refs.get("reference_sheet")
        if not body or body != bundled_refs.get("reference_sheet"):
            return

    bundled_hashes = bundled_doc.get("reference_sha256")
    bundled_hashes = bundled_hashes if isinstance(bundled_hashes, dict) else {}
    hashes = persona.get("reference_sha256")
    hashes = dict(hashes) if isinstance(hashes, dict) else {}
    changed = False
    for key, rel in bundled_refs.items():
        rel_path = Path(rel)
        if rel_path.is_absolute() or ".." in rel_path.parts:
            continue
        src = bundled / rel_path
        if not src.is_file():
            continue
        existing = refs.get(key)
        if existing:
            existing_path = Path(existing)
            if not existing_path.is_absolute():
                existing_path = directory / existing_path
            if existing_path.is_file() or existing != rel:
                continue
        try:
            content = src.read_bytes()
            digest = hashlib.sha256(content).hexdigest()
            expected = bundled_hashes.get(rel)
            if expected and digest != expected:
                continue
            target_rel = rel
            target = directory / target_rel
            if target.exists() or target.is_symlink():
                if not (target.is_file() and hashlib.sha256(target.read_bytes()).hexdigest() == digest):
                    # Never overwrite a different file already in the cache.
                    target_rel = str(rel_path.with_name(f"{rel_path.stem}-{digest[:12]}{rel_path.suffix}"))
                    target = directory / target_rel
                    if target.exists() or target.is_symlink():
                        if not (target.is_file() and hashlib.sha256(target.read_bytes()).hexdigest() == digest):
                            refs[key] = str(src.resolve())
                            continue
            if not target.is_file():
                target.parent.mkdir(parents=True, exist_ok=True)
                _atomic_write(target, content)
            refs[key] = target_rel
            if expected:
                hashes.setdefault(target_rel, expected)
            changed = True
        except OSError:
            # A read-only cache can still render with the bundled image.
            refs[key] = str(src.resolve())

    persona["reference_images"] = refs
    if changed:
        if hashes:
            persona["reference_sha256"] = hashes
        saved = dict(doc)
        original = _reference_map(doc.get("reference_images"))
        saved["reference_images"] = {
            k: v for k, v in refs.items()
            if not Path(v).is_absolute() or original.get(k) == v
        }
        if hashes:
            saved["reference_sha256"] = hashes
        try:
            _atomic_write(path, (json.dumps(saved, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
        except OSError:
            pass


def _load_persona_file(path: Path) -> dict[str, Any]:
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PersonaError(f"cannot read persona file: {exc}") from exc
    validate_persona(doc)
    persona = dict(doc)
    # Cached or previously imported copies of the official Claudia canon take
    # precedence over the bundled persona. Upgrade only the exact legacy wording,
    # in memory, leaving customized identities and the files on disk untouched.
    if persona.get("id") == "claudia":
        legacy = {
            "identity_full": (
                (
                    "a 28-year-old Caucasian American woman with a grown-up angular face, defined cheekbones and a strong jawline, pale skin and light freckles, a glossy black blunt jaw-length bob with heavy straight bangs and one clay-orange streak through the bangs, a small flat clay-orange eight-pointed star hair clip, a thin headset microphone at her cheek",
                    "a 28-year-old Caucasian American woman with a grown-up angular face, defined cheekbones and a strong jawline, pale skin and light freckles, a glossy black blunt jaw-length bob with heavy straight bangs to the brows and one clay-orange streak through the bangs on her left side (viewer's right in a front view), beside a small flat clay-orange eight-pointed star hair clip on her left side above the ear, a thin headset microphone at her cheek",
                    "a 28-year-old Caucasian American woman with a grown-up angular face, defined cheekbones and a strong jawline, pale skin with light natural freckles across her nose and cheeks, calm blue-grey eyes, a glossy black blunt jaw-length bob with heavy straight bangs to the brows and one clay-orange streak through the bangs on her left side (viewer's right in a front view), beside a small flat clay-orange eight-pointed star hair clip on her left side above the ear, a thin headset microphone at her cheek",
                ),
                "a 28-year-old Caucasian American woman with smooth pale skin, clear natural freckles across her nose and cheeks, calm blue-grey eyes, a glossy black blunt jaw-length bob with heavy straight bangs to the brows and one clay-orange streak through the bangs on her left side (viewer's right in a front view), beside a small flat clay-orange eight-pointed star hair clip on her left side above the ear, a thin headset microphone at her cheek",
            ),
            "identity_short": (
                (
                    "a Caucasian American woman in her late twenties with pale skin and a glossy black blunt bob with heavy straight bangs and one clay-orange streak, a thin headset microphone",
                    "a Caucasian American woman in her late twenties with pale skin and a glossy black blunt jaw-length bob with heavy straight bangs and one clay-orange streak on her left side (viewer's right in a front view) beside a small flat clay-orange eight-pointed star hair clip above her left ear, a thin headset microphone",
                ),
                "a Caucasian American woman in her late twenties with pale skin, light natural freckles across her nose and cheeks, calm blue-grey eyes, and a glossy black blunt jaw-length bob with heavy straight bangs and one clay-orange streak on her left side (viewer's right in a front view) beside a small flat clay-orange eight-pointed star hair clip above her left ear, a thin headset microphone",
            ),
        }
        for key, (befores, after) in legacy.items():
            if persona.get(key) in befores:
                persona[key] = after
        constants = persona.get("constants")
        if isinstance(constants, list):
            persona["constants"] = [
                dict(item, text="A 28-year-old woman in her late twenties, with smooth pale skin, clear natural freckles across her nose and cheeks, and calm blue-grey eyes. Prompt her age and never the word \"young\".")
                if isinstance(item, dict) and item.get("key") == "Age" and item.get("text") == "A grown woman in her late twenties, with an angular adult face, defined cheekbones and a strong jaw. Midjourney drifts her toward a teenage face; prompt her age and never the word \"young\"."
                else item
                for item in constants
            ]
    persona["looks"] = normalize_looks(doc.get("looks"))
    persona["never_list"] = _string_list(doc.get("never_list"))
    persona["reference_images"] = _reference_map(doc.get("reference_images"))
    _sync_cached_references(path, doc, persona)
    persona["_dir"] = str(path.parent.resolve())
    return persona


def persona_from_dir(directory: Path) -> dict[str, Any]:
    path = directory / "persona.json"
    if not path.is_file():
        raise PersonaError(f"no persona.json in {directory.name}")
    return _load_persona_file(path)


def _project_dirs(storyboard_dir: str | Path | None) -> list[Path]:
    dirs: list[Path] = []
    starts: list[Path] = []
    if storyboard_dir is not None:
        starts.append(Path(storyboard_dir).resolve())
    starts.append(Path.cwd().resolve())
    for start in starts:
        for parent in [start, *start.parents]:
            candidate = parent / "personas"
            if candidate not in dirs:
                dirs.append(candidate)
            if (parent / ".git").exists():
                break
    return dirs


def resolve_persona(name: str, *, storyboard_dir: str | Path | None = None) -> dict[str, Any]:
    """Find a persona by explicit path, project-local folder, offline cache, or bundled copy."""
    if not name:
        raise PersonaError("empty persona name")
    candidate = Path(name).expanduser()
    looks_like_path = (
        candidate.is_absolute()
        or "/" in name
        or name.endswith(".json")
        or (candidate.exists() and (candidate.is_dir() or candidate.suffix == ".json"))
    )
    if looks_like_path:
        if candidate.is_file() or candidate.is_dir():
            persona = persona_from_dir(candidate) if candidate.is_dir() else _load_persona_file(candidate)
            persona["_location"] = "path"
            return persona
        raise PersonaError(f"persona path not found: {name}")
    slug = slugify(name)
    for folder in _project_dirs(storyboard_dir):
        target = folder / slug
        if (target / "persona.json").is_file():
            persona = persona_from_dir(target)
            persona["_location"] = "project"
            return persona
    target = personas_cache_dir() / slug
    if (target / "persona.json").is_file():
        persona = persona_from_dir(target)
        persona["_location"] = "cache"
        return persona
    bundled = bundled_personas_dir() / slug
    if (bundled / "persona.json").is_file():
        persona = persona_from_dir(bundled)
        persona["_location"] = "bundled"
        return persona
    if slug in IMPORTERS:
        hint = f"Run: opsis persona pull {slug}"
    else:
        hint = f"Run: opsis persona import <folder-or-json> --id {slug}"
    raise PersonaError(f"persona '{slug}' not found. {hint}")


def reference_image_path(persona: dict[str, Any] | None, key: str = "face_sheet") -> Path | None:
    if not persona:
        return None
    refs = persona.get("reference_images") or {}
    rel = refs.get(key)
    if rel is None and key == "face_sheet" and refs:
        rel = next(iter(refs.values()))
    if not rel:
        return None
    path = Path(rel)
    if not path.is_absolute():
        path = Path(persona.get("_dir") or ".") / path
    return path if path.is_file() else None


def list_personas(*, storyboard_dir: str | Path | None = None) -> list[dict[str, Any]]:
    found: dict[str, dict[str, Any]] = {}
    locations: list[tuple[str, Path]] = [("project", folder) for folder in _project_dirs(storyboard_dir)]
    locations.append(("cache", personas_cache_dir()))
    locations.append(("bundled", bundled_personas_dir()))
    for location, folder in locations:
        if not folder.is_dir():
            continue
        for child in sorted(folder.iterdir()):
            if not (child / "persona.json").is_file():
                continue
            try:
                persona = persona_from_dir(child)
            except PersonaError:
                continue
            pid = str(persona.get("id") or child.name)
            if pid in found:
                continue
            found[pid] = {
                "id": pid,
                "name": persona.get("name") or pid,
                "location": location,
                "looks": sorted((persona.get("looks") or {}).keys()),
                "reference_images": sorted((persona.get("reference_images") or {}).keys()),
            }
    return list(found.values())


def public_persona(persona: dict[str, Any]) -> dict[str, Any]:
    """Persona dict without private loader keys."""
    out = {k: v for k, v in persona.items() if not k.startswith("_")}
    out["location"] = persona.get("_location")
    refs = persona.get("reference_images") or {}
    out["reference_images_present"] = {key: bool(reference_image_path(persona, key)) for key in refs}
    return out


def _fetch(url: str, dest: Path, *, force: bool = False, timeout: float = 60.0) -> bool:
    """Download url to dest. Returns True if a download happened."""
    if dest.is_file() and dest.stat().st_size > 0 and not force:
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        data = response.read()
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.write_bytes(data)
    tmp.replace(dest)
    return True


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_persona(directory: Path, persona: dict[str, Any]) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    clean = {k: v for k, v in persona.items() if not k.startswith("_")}
    path = directory / "persona.json"
    path.write_text(json.dumps(clean, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


CLAUDIA_CANON_URL = "https://claudia.gallery/api/canon.json"
CLAUDIA_FACE_SHEET_URL = "https://claudia.gallery/kit/claudia-face-sheet.png"
CLAUDIA_REFERENCE_SHEET_URL = "https://claudia.gallery/kit/claudia-reference-sheet.png"


def normalize_claudia_canon(canon: Any, *, fetched_at: str | None = None) -> dict[str, Any]:
    """Convert claudia.gallery canon.json into an opsis-persona/1 document.

    Known keys: name, identity.full.text, identity.far.text, never (list),
    looks (list of {id, name, text}), constants. Falls back gracefully when
    keys are missing or shaped differently.
    """
    if not isinstance(canon, dict):
        canon = {}
    identity = canon.get("identity")
    full = ""
    short = ""
    if isinstance(identity, dict):
        full = _text(identity.get("full")) or _text(identity.get("close")) or _text(identity.get("text"))
        short = _text(identity.get("far")) or _text(identity.get("short")) or _text(identity.get("wide"))
    elif isinstance(identity, str):
        full = identity.strip()
    if not full:
        full = " ".join(_string_list(canon.get("constants"))) or _text(canon.get("summary")) or _text(canon.get("name"))
    if not short:
        short = full
    never = _string_list(canon.get("never") or canon.get("never_list") or canon.get("avoid"))
    looks = normalize_looks(canon.get("looks"))
    name = _text(canon.get("name")) or "Claudia"
    return {
        "schema_version": PERSONA_SCHEMA,
        "id": "claudia",
        "name": name,
        "identity_full": full,
        "identity_short": short,
        "never_list": never,
        "reference_images": {"face_sheet": "claudia-face-sheet.png"},
        "looks": looks,
        "source": {
            "url": CLAUDIA_CANON_URL,
            "reference_image_url": CLAUDIA_FACE_SHEET_URL,
            "license": "See the source site terms; cached locally for personal reference use.",
            "fetched_at": fetched_at or _now(),
        },
    }


def pull_claudia(*, force: bool = False) -> dict[str, Any]:
    directory = personas_cache_dir() / "claudia"
    canon_path = directory / "canon.json"
    sheet_path = directory / "claudia-face-sheet.png"
    persona_path = directory / "persona.json"
    downloaded: list[str] = []
    if persona_path.is_file() and sheet_path.is_file() and canon_path.is_file() and not force:
        persona = persona_from_dir(directory)
        persona["_location"] = "cache"
        return {"ok": True, "id": "claudia", "cached": True, "downloaded": [], "persona": public_persona(persona)}
    try:
        if _fetch(CLAUDIA_CANON_URL, canon_path, force=force):
            downloaded.append("canon.json")
        if _fetch(CLAUDIA_FACE_SHEET_URL, sheet_path, force=force):
            downloaded.append("claudia-face-sheet.png")
    except OSError as exc:
        return _install_bundled_claudia(directory, str(exc))
    try:
        canon = json.loads(canon_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        if (bundled_personas_dir() / "claudia" / "persona.json").is_file():
            return _install_bundled_claudia(directory, f"cached canon.json is not valid JSON: {exc}")
        raise PersonaError(f"cached canon.json is not valid JSON: {exc}") from exc
    persona = normalize_claudia_canon(canon)
    refs: dict[str, str] = {}
    if sheet_path.is_file():
        refs["face_sheet"] = sheet_path.name
    body_path = directory / "claudia-reference-sheet.png"
    try:
        if _fetch(CLAUDIA_REFERENCE_SHEET_URL, body_path, force=force):
            downloaded.append(body_path.name)
    except OSError:
        # Optional sheet: fall back to the bundled copy when the site cannot serve it.
        bundled_body = bundled_personas_dir() / "claudia" / body_path.name
        if not body_path.is_file() and bundled_body.is_file():
            shutil.copy2(bundled_body, body_path)
    if body_path.is_file():
        refs["reference_sheet"] = body_path.name
    persona["reference_images"] = refs
    _write_persona(directory, persona)
    loaded = persona_from_dir(directory)
    loaded["_location"] = "cache"
    return {"ok": True, "id": "claudia", "cached": False, "downloaded": downloaded, "persona": public_persona(loaded)}


def _install_bundled_claudia(directory: Path, reason: str) -> dict[str, Any]:
    """Copy the bundled Claudia persona into the cache (offline fallback)."""
    bundled = bundled_personas_dir() / "claudia"
    if not (bundled / "persona.json").is_file():
        raise PersonaError(f"could not fetch the Claudia canon: {reason}")
    directory.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []
    for item in sorted(bundled.rglob("*")):
        if not item.is_file():
            continue
        rel = item.relative_to(bundled)
        dest = directory / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(item, dest)
        copied.append(rel.as_posix())
    loaded = persona_from_dir(directory)
    loaded["_location"] = "cache"
    return {
        "ok": True,
        "id": "claudia",
        "cached": False,
        "downloaded": [],
        "source": "bundled",
        "fallback": True,
        "copied": copied,
        "note": f"claudia.gallery was not reachable ({reason}); installed the bundled Claudia persona instead.",
        "persona": public_persona(loaded),
    }


IMPORTERS: dict[str, Callable[..., dict[str, Any]]] = {
    "claudia": pull_claudia,
}


def pull_persona(name: str, *, force: bool = False) -> dict[str, Any]:
    slug = slugify(name)
    importer = IMPORTERS.get(slug)
    if importer is None:
        raise PersonaError(
            f"no built-in importer for '{slug}'. Known importers: {', '.join(sorted(IMPORTERS))}. "
            "Use opsis persona import <folder-or-json> for any other persona."
        )
    return importer(force=force)


def _looks_like_canon(doc: Any) -> bool:
    return isinstance(doc, dict) and doc.get("schema_version") != PERSONA_SCHEMA and (
        "identity" in doc or "never" in doc or "constants" in doc
    )


def import_persona(source: str, *, persona_id: str | None = None, force: bool = False) -> dict[str, Any]:
    """Import a persona folder, persona.json, or canon-style JSON (local path or URL) into the cache."""
    src_dir: Path | None = None
    if re.match(r"^https?://", source):
        path = cache_root() / "downloads" / (Path(source.split("?")[0]).name or "persona.json")
        try:
            _fetch(source, path, force=True)
        except OSError as exc:
            raise PersonaError(f"could not download persona: {exc}") from exc
    else:
        path = Path(source).expanduser()
        if not path.exists():
            raise PersonaError(f"persona source not found: {source}")
    if path.is_dir():
        src_dir = path
        if (path / "persona.json").is_file():
            path = path / "persona.json"
        elif (path / "canon.json").is_file():
            path = path / "canon.json"
        else:
            raise PersonaError("folder has no persona.json or canon.json")
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PersonaError(f"persona source is not valid JSON: {exc}") from exc

    if _looks_like_canon(doc):
        persona = normalize_claudia_canon(doc)
        persona["id"] = slugify(persona_id or _text(doc.get("name")) or path.stem)
        persona["source"] = {
            "url": source if source.startswith("http") else None,
            "imported_from": Path(source).name,
            "fetched_at": _now(),
        }
    else:
        validate_persona(doc)
        persona = dict(doc)
        if persona_id:
            persona["id"] = slugify(persona_id)
        persona["looks"] = normalize_looks(doc.get("looks"))
    pid = slugify(str(persona.get("id")))
    persona["id"] = pid
    dest = personas_cache_dir() / pid
    if dest.exists() and any(dest.iterdir()) and not force:
        raise PersonaError(f"persona '{pid}' is already cached. Pass --force to replace it.")
    dest.mkdir(parents=True, exist_ok=True)
    refs = _reference_map(persona.get("reference_images"))
    base = src_dir or path.parent
    copied: dict[str, str] = {}
    for key, rel in refs.items():
        src_img = Path(rel) if Path(rel).is_absolute() else base / rel
        if src_img.is_file():
            target = dest / src_img.name
            if src_img.resolve() != target.resolve():
                shutil.copy2(src_img, target)
            copied[key] = src_img.name
    persona["reference_images"] = copied
    _write_persona(dest, persona)
    loaded = persona_from_dir(dest)
    loaded["_location"] = "cache"
    return {"ok": True, "id": pid, "persona": public_persona(loaded)}
