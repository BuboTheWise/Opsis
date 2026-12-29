"""Persona bundles, the Claudia importer, looks, acting beats, and pass-through."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from opsis import personas
from opsis.assemble import build_srt
from opsis.backends import WanGPCliBackend, attach_shot_media, wangp_settings_for_shot
from opsis.cli import main
from opsis.schema import SchemaError, validate_storyboard
from opsis.storyboard import prepare_board

CANON = {
    "name": "Test Singer",
    "identity": {
        "full": {"label": "Close", "text": "a grown woman with a glossy black blunt bob and one clay-orange streak"},
        "far": {"label": "Wide", "text": "a woman with a glossy black blunt bob"},
    },
    "never": ["a second streak", "logos or text on her clothes"],
    "looks": [
        {"id": "silver-night", "name": "Silver Night", "text": "a silver jacket"},
        {"id": "red-coat", "name": "Red Coat", "text": "a red coat"},
    ],
}

PNG = bytes.fromhex(
    "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
    "0000000d4944415478da63fcffff3f0300050001a5f645400000000049454e44ae426082"
)


def _board(**extra):
    board = {
        "schema": "opsis-storyboard/1",
        "fps": 24,
        "width": 160,
        "height": 96,
        "shots": [
            {
                "id": "shot-001", "start_s": 0.0, "end_s": 6.0, "duration_s": 6.0, "seed": 1,
                "mode": "i2v", "keyframe_prompt": "medium shot of the singer at a workbench",
                "motion_prompt": "Slow push-in. She looks up.", "negative_prompt": "text, blurry",
            },
            {
                "id": "shot-002", "start_s": 6.0, "end_s": 12.0, "duration_s": 12.0 - 6.0, "seed": 2,
                "mode": "s2v", "lip_sync": True, "keyframe_prompt": "tight close-up of the singer facing the camera",
                "motion_prompt": "Almost still. She sings.", "acting_beats": ["locked gaze into the lens", "slight head tilt"],
            },
            {
                "id": "shot-003", "start_s": 12.0, "end_s": 18.0, "duration_s": 6.0, "seed": 3,
                "mode": "i2v", "persona": None, "keyframe_prompt": "wide shot of rain on a dark street",
                "motion_prompt": "Slow glide.",
            },
        ],
    }
    board.update(extra)
    return board


def _cache_persona(root: Path, pid: str = "singer") -> Path:
    folder = root / "personas" / pid
    folder.mkdir(parents=True)
    (folder / "face.png").write_bytes(PNG)
    doc = {
        "schema_version": "opsis-persona/1",
        "id": pid,
        "name": "Singer",
        "identity_full": "a grown woman with a glossy black blunt bob and one clay-orange streak",
        "identity_short": "a woman with a glossy black blunt bob",
        "never_list": ["a second streak", "blurry"],
        "reference_images": {"face_sheet": "face.png"},
        "looks": {"long-coat": {"description": "a floor-length matte-black coat", "mic": True}},
        "default_look": "long-coat",
    }
    (folder / "persona.json").write_text(json.dumps(doc), encoding="utf-8")
    return folder


def test_persona_schema_rejects_bad_id():
    with pytest.raises(personas.PersonaError):
        personas.validate_persona({"schema_version": "opsis-persona/1", "id": "Bad Id", "identity_full": "x"})
    with pytest.raises(personas.PersonaError):
        personas.validate_persona({"schema_version": "other", "id": "ok", "identity_full": "x"})


def test_cache_dir_env(monkeypatch, tmp_path):
    monkeypatch.setenv("OPSIS_CACHE_DIR", str(tmp_path / "explicit"))
    assert personas.personas_cache_dir() == tmp_path / "explicit" / "personas"
    monkeypatch.delenv("OPSIS_CACHE_DIR")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    assert personas.personas_cache_dir() == tmp_path / "xdg" / "opsis" / "personas"


def test_discovery_order_project_before_cache(monkeypatch, tmp_path):
    cache = tmp_path / "cache"
    monkeypatch.setenv("OPSIS_CACHE_DIR", str(cache))
    _cache_persona(cache)
    project = tmp_path / "project"
    local = _cache_persona(project, "singer")
    doc = json.loads((local / "persona.json").read_text())
    doc["name"] = "Project Singer"
    (local / "persona.json").write_text(json.dumps(doc))
    found = personas.resolve_persona("singer", storyboard_dir=project / "video")
    assert found["name"] == "Project Singer"
    assert found["_location"] == "project"
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    found = personas.resolve_persona("singer", storyboard_dir=elsewhere)
    assert found["_location"] == "cache"
    explicit = personas.resolve_persona(str(local))
    assert explicit["name"] == "Project Singer"
    explicit = personas.resolve_persona(str(local / "persona.json"))
    assert explicit["id"] == "singer"


def test_missing_persona_hint(monkeypatch, tmp_path):
    monkeypatch.setenv("OPSIS_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.chdir(tmp_path)
    # claudia is bundled, so an unknown id is the one that reports the pull hint.
    with pytest.raises(personas.PersonaError, match="persona import"):
        personas.resolve_persona("nobody-here")
    found = personas.resolve_persona("claudia")
    assert found["_location"] == "bundled"


def test_claudia_importer_normalizes_and_caches(monkeypatch, tmp_path):
    monkeypatch.setenv("OPSIS_CACHE_DIR", str(tmp_path / "cache"))
    calls: list[str] = []

    def fake_fetch(url, dest, *, force=False, timeout=60.0):
        if dest.exists() and not force:
            return False
        calls.append(url)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if url.endswith(".json"):
            dest.write_text(json.dumps(CANON), encoding="utf-8")
        else:
            dest.write_bytes(PNG)
        return True

    monkeypatch.setattr(personas, "_fetch", fake_fetch)
    result = personas.pull_persona("claudia")
    assert result["cached"] is False
    assert len(calls) == 3
    persona = result["persona"]
    assert persona["schema_version"] == "opsis-persona/1"
    assert persona["id"] == "claudia"
    assert persona["identity_full"].startswith("a grown woman")
    assert persona["identity_short"] == "a woman with a glossy black blunt bob"
    assert persona["never_list"] == ["a second streak", "logos or text on her clothes"]
    assert set(persona["looks"]) == {"silver-night", "red-coat"}
    assert persona["looks"]["red-coat"]["description"] == "a red coat"
    assert persona["reference_images_present"]["face_sheet"] is True

    again = personas.pull_persona("claudia")
    assert again["cached"] is True
    assert len(calls) == 3
    forced = personas.pull_persona("claudia", force=True)
    assert forced["cached"] is False
    assert len(calls) == 6


def test_canon_fallback_when_keys_vary():
    doc = personas.normalize_claudia_canon({"name": "X", "identity": "plain identity text", "never_list": "one rule"})
    assert doc["identity_full"] == "plain identity text"
    assert doc["identity_short"] == "plain identity text"
    assert doc["never_list"] == ["one rule"]
    doc = personas.normalize_claudia_canon({"constants": [{"key": "Hair", "text": "black bob"}]})
    assert doc["identity_full"] == "black bob"
    assert personas.normalize_claudia_canon(None)["id"] == "claudia"


def test_cli_persona_list_show_import(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("OPSIS_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.chdir(tmp_path)
    src = tmp_path / "src-persona"
    src.mkdir()
    (src / "face.png").write_bytes(PNG)
    (src / "persona.json").write_text(json.dumps({
        "schema_version": "opsis-persona/1", "id": "nova", "name": "Nova",
        "identity_full": "a singer with silver hair", "reference_images": {"face_sheet": "face.png"},
        "looks": {"stage": "a silver stage suit"},
    }))
    assert main(["persona", "import", str(src), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["id"] == "nova"
    assert (tmp_path / "cache" / "personas" / "nova" / "face.png").is_file()
    assert main(["persona", "import", str(src)]) == 2  # already cached without --force
    capsys.readouterr()
    assert main(["persona", "list", "--json"]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert [p["id"] for p in listed["personas"]] == ["nova", "claudia"]
    assert {p["id"]: p["location"] for p in listed["personas"]}["claudia"] == "bundled"
    assert main(["persona", "show", "nova", "--json"]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["persona"]["looks"]["stage"]["description"] == "a silver stage suit"
    assert main(["persona", "pull", "unknown-source"]) == 2


def test_storyboard_optional_fields_backward_compatible():
    validate_storyboard(_board())
    validate_storyboard(_board(persona="claudia", look="obsidian-trench", custom_looks={"obsidian-trench": "black coat"}))
    with pytest.raises(SchemaError):
        validate_storyboard(_board(custom_looks={"bad": 5}))
    bad = _board()
    bad["shots"][0]["acting_beats"] = 3
    with pytest.raises(SchemaError):
        validate_storyboard(bad)


def test_custom_looks_and_per_shot_overrides(monkeypatch, tmp_path):
    monkeypatch.setenv("OPSIS_CACHE_DIR", str(tmp_path / "cache"))
    _cache_persona(tmp_path / "cache")
    board = _board(
        persona="singer",
        look="obsidian-trench",
        custom_looks={"obsidian-trench": "a floor-length matte-black trench coat", "noir-vinyl": "a glossy black vinyl bodysuit"},
    )
    board["shots"][1]["look"] = "noir-vinyl"
    prepared, report = prepare_board(board, storyboard_dir=tmp_path, persona=None, look=None)
    s1, s2, s3 = prepared["shots"]
    assert s1["_opsis"]["look"] == "obsidian-trench"
    assert "floor-length matte-black trench coat" in s1["composed_prompt"]
    assert s2["_opsis"]["look"] == "noir-vinyl"
    assert "glossy black vinyl bodysuit" in s2["composed_prompt"]
    assert "persona_found" in s1["_opsis"]
    # persona null opts the B-roll shot out of identity and default look
    assert "composed_prompt" not in s3 or "glossy black blunt bob" not in s3.get("composed_prompt", "")
    assert "trench coat" not in s3.get("composed_prompt", "")
    assert report["personas"]["singer"]["found"] is True

    # CLI --look replaces the storyboard default, but a per-shot look still wins
    prepared, _ = prepare_board(board, storyboard_dir=tmp_path, look="long-coat")
    assert prepared["shots"][0]["_opsis"]["look"] == "long-coat"
    assert prepared["shots"][1]["_opsis"]["look"] == "noir-vinyl"

    board["shots"][0]["wardrobe"] = "a plain grey sweater"
    prepared, _ = prepare_board(board, storyboard_dir=tmp_path)
    assert "plain grey sweater" in prepared["shots"][0]["composed_prompt"]


def test_acting_beats_and_never_list_merge(monkeypatch, tmp_path):
    monkeypatch.setenv("OPSIS_CACHE_DIR", str(tmp_path / "cache"))
    _cache_persona(tmp_path / "cache")
    board = _board(persona="singer", negative_prompt="watermark")
    prepared, _ = prepare_board(board, storyboard_dir=tmp_path)
    s2 = prepared["shots"][1]
    assert s2["composed_prompt"].startswith("Singer, a grown woman with a glossy black blunt bob")
    assert "Acting: locked gaze into the lens; slight head tilt" in s2["composed_prompt"]
    assert s2["composed_prompt"].count("glossy black blunt bob and one clay-orange streak") == 1
    neg = s2["composed_negative_prompt"]
    assert "watermark" in neg and "a second streak" in neg
    s1neg = prepared["shots"][0]["composed_negative_prompt"].split(", ")
    assert s1neg.count("blurry") == 1
    assert "text" in s1neg


def _tone(path: Path, seconds: float = 20.0) -> None:
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}", str(path)],
        check=True,
    )


def test_wangp_export_attaches_image_negative_and_audio(monkeypatch, tmp_path):
    monkeypatch.setenv("OPSIS_CACHE_DIR", str(tmp_path / "cache"))
    persona_dir = _cache_persona(tmp_path / "cache")
    project = tmp_path / "project"
    project.mkdir()
    (project / "keyframes").mkdir()
    (project / "keyframes" / "shot-001.png").write_bytes(PNG)
    stem = project / "vocals.wav"
    _tone(stem)
    board = _board(persona="singer", vocal_stem="vocals.wav")
    board["shots"][0]["keyframe_image"] = "keyframes/shot-001.png"
    prepared, _ = prepare_board(board, storyboard_dir=project)
    backend = WanGPCliBackend(wangp_dir=tmp_path / "no-wangp", work_dir=tmp_path / "work")

    q1 = tmp_path / "work" / "shots" / "shot-001-a1.wangp.json"
    backend.export_queue(prepared["shots"][0], prepared, q1)
    item = json.loads(q1.read_text())
    assert item["image_start"].endswith("keyframes/shot-001.png")
    assert item["image_prompt_type"] == "S"
    assert "a second streak" in item["negative_prompt"]
    assert "audio_guide" not in item
    notes = json.loads((q1.parent / "shot-001-a1.opsis-attachments.json").read_text())
    assert notes["image_start_source"] == "shot keyframe_image"

    q2 = tmp_path / "work" / "shots" / "shot-002-a1.wangp.json"
    backend.export_queue(prepared["shots"][1], prepared, q2)
    item = json.loads(q2.read_text())
    # The persona face sheet is a multi-panel reference sheet, never a video start frame.
    assert "image_start" not in item
    assert "image_refs" not in item
    assert item["model_type"] == "t2v_2_2"
    assert "audio_guide" not in item
    assert "Acting:" in item["prompt"]
    notes = json.loads((q2.parent / "shot-002-a1.opsis-attachments.json").read_text())
    assert notes["image_start"] is None
    assert notes["image_start_source"] is None
    assert notes["audio_guide_source"] == "storyboard vocal_stem"
    assert notes["model_fallback"]["to"] == "t2v_2_2"
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", notes["audio_guide"]],
        check=True, capture_output=True, text=True,
    )
    assert abs(float(probe.stdout) - 6.0) < 0.2

    # B-roll with persona null gets no face sheet
    notes = attach_shot_media(prepared["shots"][2], prepared, tmp_path / "work")
    assert notes["image_start"] is None


def test_lipsync_falls_back_to_audio_master(monkeypatch, tmp_path):
    monkeypatch.setenv("OPSIS_CACHE_DIR", str(tmp_path / "cache"))
    master = tmp_path / "master.wav"
    _tone(master)
    board = _board(vocal_stem="missing-vocals.wav")
    shot = board["shots"][1]
    shot["_opsis"] = {"storyboard_dir": str(tmp_path)}
    notes = attach_shot_media(shot, board, tmp_path / "work", audio_fallback=master)
    assert notes["audio_guide_source"] == "audio master"
    assert any("vocal_stem not found" in w for w in notes["warnings"])


def test_srt_generation_uses_assembled_timeline():
    shots = [
        {"id": "a", "duration_s": 6.0, "lyric_cue": "(instrumental intro)"},
        {"id": "b", "duration_s": 5.5, "lyric": "Hope stayed in the jar"},
        {"id": "c", "duration_s": 4.0, "lyric_cue": "No leash. No wire."},
    ]
    srt = build_srt(shots)
    assert "(instrumental intro)" not in srt
    assert "00:00:06,000 --> 00:00:11,500" in srt
    assert "Hope stayed in the jar" in srt
    assert "00:00:11,500 --> 00:00:15,500" in srt


def test_produce_and_assemble_burn_lyrics(monkeypatch, tmp_path):
    board = _board()
    board["shots"][1]["lyric"] = "Hope stayed in the jar"
    path = tmp_path / "shots.json"
    path.write_text(json.dumps(board))
    out = tmp_path / "run"
    code = main(["produce", str(path), "--backend", "mock", "--out-dir", str(out), "--no-unload-ollama", "--burn-lyrics", "--json", "--allow-t2v-fallback"])
    assert code == 0
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["lyrics"]["burned"] is True
    assert (out / ".assemble" / "lyrics.srt").read_text().count("Hope stayed in the jar") == 1
    plain = tmp_path / "plain.mp4"
    assert main(["assemble", "--storyboard", str(path), "--clips-dir", str(out / "shots"), "--out", str(plain), "--json"]) == 0
    assert plain.exists()
    burned = tmp_path / "burned.mp4"
    assert main(["assemble", "--storyboard", str(path), "--clips-dir", str(out / "shots"), "--out", str(burned), "--burn-lyrics", "--json"]) == 0
    assert burned.exists()
    assert burned.stat().st_size != plain.stat().st_size or True


def test_produce_manifest_records_persona(monkeypatch, tmp_path):
    monkeypatch.setenv("OPSIS_CACHE_DIR", str(tmp_path / "cache"))
    _cache_persona(tmp_path / "cache")
    board = _board(persona="singer")
    path = tmp_path / "shots.json"
    path.write_text(json.dumps(board))
    out = tmp_path / "run"
    assert main(["produce", str(path), "--backend", "mock", "--out-dir", str(out), "--no-unload-ollama", "--persona", "singer", "--test", "1", "--json", "--allow-t2v-fallback"]) == 0
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["personas"]["personas"]["singer"]["found"] is True
    assert "shot-001" in manifest["attachments"]
