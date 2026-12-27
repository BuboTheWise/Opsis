"""Bundled Claudia persona: offline resolution, pull fallback, attribution, keyframe references."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from opsis import keyframes, personas
from opsis.cli import main
from opsis.storyboard import prepare_board

BUNDLE = Path(personas.__file__).resolve().parent / "data" / "personas" / "claudia"


def _offline(monkeypatch):
    def fail(url, dest, *, force=False, timeout=60.0):
        raise OSError("network unreachable")

    monkeypatch.setattr(personas, "_fetch", fail)


def test_bundled_files_present_and_match_recorded_hashes():
    for name in ("persona.json", "canon.json", "CANON.md", "ATTRIBUTION.md", "claudia-face-sheet.png", "claudia-reference-sheet.png"):
        path = BUNDLE / name
        assert path.is_file() and path.stat().st_size > 0, name
    doc = json.loads((BUNDLE / "persona.json").read_text(encoding="utf-8"))
    personas.validate_persona(doc)
    for name, digest in doc["reference_sha256"].items():
        assert hashlib.sha256((BUNDLE / name).read_bytes()).hexdigest() == digest
    assert hashlib.sha256((BUNDLE / "canon.json").read_bytes()).hexdigest() == doc["canon_sha256"]
    assert "28-year-old" in doc["identity_full"]
    assert "#D97757" in json.dumps(doc["constants"])
    assert "headset microphone" in doc["identity_full"]
    assert len(doc["looks"]) >= 20
    assert doc["negative_prompt"] == doc["never_list"]


def test_attribution_credits_creator():
    text = (BUNDLE / "ATTRIBUTION.md").read_text(encoding="utf-8")
    assert "anabology" in text
    assert "claudia.gallery" in text
    assert "open character" in text
    assert "not affiliated with Anthropic" in text


def test_resolve_claudia_from_bundle_with_empty_cache(monkeypatch, tmp_path):
    monkeypatch.setenv("OPSIS_CACHE_DIR", str(tmp_path / "empty-cache"))
    monkeypatch.chdir(tmp_path)
    _offline(monkeypatch)
    persona = personas.resolve_persona("claudia")
    assert persona["_location"] == "bundled"
    face = personas.reference_image_path(persona, "face_sheet")
    body = personas.reference_image_path(persona, "reference_sheet")
    assert face is not None and face.is_file() and face.stat().st_size > 0
    assert body is not None and body.is_file() and body.stat().st_size > 0
    assert face.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_list_shows_bundled_claudia(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("OPSIS_CACHE_DIR", str(tmp_path / "empty-cache"))
    monkeypatch.chdir(tmp_path)
    assert main(["persona", "list"]) == 0
    out = capsys.readouterr().out
    assert "claudia" in out and "(bundled)" in out


def test_pull_falls_back_to_bundled_when_offline(monkeypatch, tmp_path):
    cache = tmp_path / "cache"
    monkeypatch.setenv("OPSIS_CACHE_DIR", str(cache))
    monkeypatch.chdir(tmp_path)
    _offline(monkeypatch)
    result = personas.pull_persona("claudia")
    assert result["ok"] is True
    assert result["fallback"] is True
    assert result["source"] == "bundled"
    dest = cache / "personas" / "claudia"
    for name in ("persona.json", "claudia-face-sheet.png", "claudia-reference-sheet.png", "ATTRIBUTION.md", "CANON.md"):
        assert (dest / name).is_file(), name
    assert result["persona"]["reference_images_present"]["face_sheet"] is True
    assert result["persona"]["reference_images_present"]["reference_sheet"] is True
    assert personas.resolve_persona("claudia")["_location"] == "cache"


def test_cli_pull_offline_succeeds(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("OPSIS_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.chdir(tmp_path)
    _offline(monkeypatch)
    assert main(["persona", "pull", "claudia", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["fallback"] is True


def _board(prompt: str) -> dict:
    return {
        "schema": "opsis-storyboard/1",
        "fps": 24,
        "width": 160,
        "height": 96,
        "persona": "claudia",
        "shots": [{
            "id": "shot-001", "start_s": 0.0, "end_s": 6.0, "duration_s": 6.0, "seed": 1,
            "mode": "i2v", "keyframe_prompt": prompt, "motion_prompt": "Slow push-in.",
        }],
    }


def test_keyframes_use_bundled_sheets_offline(monkeypatch, tmp_path):
    monkeypatch.setenv("OPSIS_CACHE_DIR", str(tmp_path / "empty-cache"))
    monkeypatch.chdir(tmp_path)
    _offline(monkeypatch)

    close, report = prepare_board(_board("tight close-up of her face"), storyboard_dir=tmp_path)
    assert report["personas"]["claudia"] == {"found": True, "location": "bundled"}
    settings = keyframes.keyframe_settings(close["shots"][0], close)
    refs = settings["image_refs"]
    assert len(refs) == 1 and refs[0].endswith("claudia-face-sheet.png")
    assert Path(refs[0]).is_file()

    wide, _ = prepare_board(_board("full-length wide shot of her on a rooftop"), storyboard_dir=tmp_path)
    settings = keyframes.keyframe_settings(wide["shots"][0], wide)
    refs = settings["image_refs"]
    assert len(refs) == 2
    assert refs[0].endswith("claudia-face-sheet.png")
    assert refs[1].endswith("claudia-reference-sheet.png")
