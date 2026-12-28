"""Single-portrait identity reference and upgrades of existing Claudia caches."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pytest

from opsis import keyframes, personas
from opsis.storyboard import prepare_board

BUNDLE = Path(personas.__file__).resolve().parent / "data" / "personas" / "claudia"

LEGACY_FULL = (
    "a 28-year-old Caucasian American woman with a grown-up angular face, defined cheekbones and a strong jawline, pale skin and light freckles, a glossy black blunt jaw-length bob with heavy straight bangs and one clay-orange streak through the bangs, a small flat clay-orange eight-pointed star hair clip, a thin headset microphone at her cheek",
    "a 28-year-old Caucasian American woman with a grown-up angular face, defined cheekbones and a strong jawline, pale skin and light freckles, a glossy black blunt jaw-length bob with heavy straight bangs to the brows and one clay-orange streak through the bangs on her left side (viewer's right in a front view), beside a small flat clay-orange eight-pointed star hair clip on her left side above the ear, a thin headset microphone at her cheek",
    "a 28-year-old Caucasian American woman with a grown-up angular face, defined cheekbones and a strong jawline, pale skin with light natural freckles across her nose and cheeks, calm blue-grey eyes, a glossy black blunt jaw-length bob with heavy straight bangs to the brows and one clay-orange streak through the bangs on her left side (viewer's right in a front view), beside a small flat clay-orange eight-pointed star hair clip on her left side above the ear, a thin headset microphone at her cheek",
)


@pytest.fixture
def project(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("OPSIS_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("OPSIS_METRICS", "0")
    monkeypatch.chdir(tmp_path)

    def offline(*args, **kwargs):
        raise OSError("network unreachable")

    monkeypatch.setattr(personas, "_fetch", offline)
    return tmp_path


def _old_cache(identity: str | None = None, *, canon_import: bool = False) -> Path:
    target = personas.personas_cache_dir() / "claudia"
    shutil.copytree(BUNDLE, target)
    (target / "claudia-portrait.png").unlink()
    doc = json.loads((target / "persona.json").read_text())
    doc["reference_images"].pop("portrait")
    doc["reference_sha256"].pop("claudia-portrait.png")
    doc["identity_full"] = LEGACY_FULL[-1] if identity is None else identity
    if canon_import:
        doc["source"] = personas.normalize_claudia_canon({})["source"]
        doc.pop("reference_sha256")
        doc["reference_images"].pop("reference_sheet")
        (target / "claudia-reference-sheet.png").unlink()
    (target / "persona.json").write_text(json.dumps(doc))
    return target


def _prepare(project: Path, prompt: str = "close-up of her face") -> dict:
    board = {
        "schema": "opsis-storyboard/1",
        "fps": 24,
        "width": 160,
        "height": 96,
        "persona": "claudia",
        "shots": [{
            "id": "shot-001", "start_s": 0.0, "end_s": 6.0, "duration_s": 6.0,
            "seed": 1, "mode": "i2v", "keyframe_prompt": prompt,
            "motion_prompt": "Slow push-in.",
        }],
    }
    prepared, _ = prepare_board(board, storyboard_dir=project)
    return prepared


def test_bundled_portrait_is_registered():
    doc = json.loads((BUNDLE / "persona.json").read_text())
    assert doc["reference_images"]["portrait"] == "claudia-portrait.png"
    portrait = BUNDLE / "claudia-portrait.png"
    content = portrait.read_bytes()
    assert content[:8] == b"\x89PNG\r\n\x1a\n"
    assert hashlib.sha256(content).hexdigest() == doc["reference_sha256"]["claudia-portrait.png"]
    width = int.from_bytes(content[16:20], "big")
    height = int.from_bytes(content[20:24], "big")
    assert (width, height) == (900, 1125)


@pytest.mark.parametrize("canon_import", [False, True])
def test_existing_cache_receives_bundled_portrait(project: Path, canon_import: bool):
    target = _old_cache(canon_import=canon_import)
    before = json.loads((target / "persona.json").read_text())

    loaded = personas.resolve_persona("claudia")
    assert loaded["_location"] == "cache"
    portrait = target / "claudia-portrait.png"
    assert portrait.read_bytes() == (BUNDLE / "claudia-portrait.png").read_bytes()
    assert loaded["reference_images"]["portrait"] == "claudia-portrait.png"
    assert personas.reference_image_path(loaded, "portrait") == portrait.resolve()

    saved = json.loads((target / "persona.json").read_text())
    assert saved["reference_images"]["portrait"] == "claudia-portrait.png"
    assert saved["reference_images"]["face_sheet"] == before["reference_images"]["face_sheet"]
    assert saved["reference_sha256"]["claudia-portrait.png"] == hashlib.sha256(portrait.read_bytes()).hexdigest()
    assert saved["looks"] == before["looks"]

    snapshot = (target / "persona.json").read_bytes()
    again = personas.resolve_persona(str(target))
    assert again["reference_images"] == loaded["reference_images"]
    assert (target / "persona.json").read_bytes() == snapshot

    prepared = _prepare(project)
    assert prepared["shots"][0]["_opsis"]["portrait"] == str(portrait.resolve())
    settings = keyframes.keyframe_settings(prepared["shots"][0], prepared)
    assert settings["image_refs"] == [str(portrait.resolve())]


def test_cache_sync_preserves_custom_references(project: Path):
    target = _old_cache()
    path = target / "persona.json"
    doc = json.loads(path.read_text())
    shutil.copyfile(BUNDLE / "claudia-reference-sheet.png", target / "custom.png")
    doc["reference_images"]["portrait"] = "custom.png"
    path.write_text(json.dumps(doc))
    assert personas.resolve_persona("claudia")["reference_images"]["portrait"] == "custom.png"

    doc["reference_images"] = {"face_sheet": "custom.png"}
    path.write_text(json.dumps(doc))
    loaded = personas.resolve_persona("claudia")
    assert loaded["reference_images"] == {"face_sheet": "custom.png"}
    prepared = _prepare(project)
    assert keyframes.keyframe_settings(prepared["shots"][0], prepared)["image_refs"] == [str((target / "custom.png").resolve())]


def test_read_only_cache_uses_bundled_portrait(project: Path, monkeypatch):
    _old_cache()

    def fail(*args, **kwargs):
        raise PermissionError("read-only cache")

    monkeypatch.setattr(personas, "_atomic_write", fail)
    loaded = personas.resolve_persona("claudia")
    assert personas.reference_image_path(loaded, "portrait") == (BUNDLE / "claudia-portrait.png").resolve()


def test_keyframe_settings_prefer_portrait_and_keep_fallbacks(project: Path):
    prepared = _prepare(project)
    shot = prepared["shots"][0]
    info = shot["_opsis"]
    portrait = str((BUNDLE / "claudia-portrait.png").resolve())
    face = str((BUNDLE / "claudia-face-sheet.png").resolve())
    body = str((BUNDLE / "claudia-reference-sheet.png").resolve())
    assert info["portrait"] == portrait
    assert info["face_sheet"] == face
    assert info["reference_sheet"] == body
    assert keyframes.keyframe_settings(shot, prepared)["image_refs"] == [portrait]

    wide = _prepare(project, "full-length wide shot of her on a rooftop")
    assert keyframes.keyframe_settings(wide["shots"][0], wide)["image_refs"] == [portrait, body]

    info.pop("portrait")
    assert keyframe_refs(shot, prepared) == [face]
    info["face_sheet"] = None
    assert keyframe_refs(shot, prepared) == [body]


def keyframe_refs(shot: dict, board: dict) -> list[str]:
    return keyframes.keyframe_settings(shot, board)["image_refs"]


@pytest.mark.parametrize("legacy", LEGACY_FULL)
def test_legacy_claudia_identity_upgrades(project: Path, legacy: str):
    _old_cache(legacy)
    bundled = json.loads((BUNDLE / "persona.json").read_text())
    loaded = personas.resolve_persona("claudia")
    assert loaded["identity_full"] == bundled["identity_full"]
    identity = loaded["identity_full"]
    assert identity.startswith("a 28-year-old Caucasian American woman")
    assert "clear natural freckles" in identity
    assert "young" not in identity.lower()
    assert "angular" not in identity and "cheekbones" not in identity and "strong jawline" not in identity
    prepared = _prepare(project)
    assert identity in prepared["shots"][0]["composed_keyframe_prompt"]


def test_custom_claudia_identity_is_preserved(project: Path):
    _old_cache("a customized adult identity")
    assert personas.resolve_persona("claudia")["identity_full"] == "a customized adult identity"
