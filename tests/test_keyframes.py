"""Per-shot prop references for keyframe generation."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest

from opsis import distributed, keyframes, personas
from opsis.storyboard import prepare_board


def _image(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        source = Path(personas.__file__).resolve().parent / "data" / "personas" / "claudia" / "claudia-face-sheet.png"
        shutil.copyfile(source, path)
    return path


@pytest.fixture
def project(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("OPSIS_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("OPSIS_METRICS", "0")
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    return tmp_path


def _write(project: Path, shots: list[dict]) -> Path:
    folder = project / "story" / "nested"
    folder.mkdir(parents=True, exist_ok=True)
    board = {
        "schema": "opsis-storyboard/1",
        "fps": 24,
        "width": 160,
        "height": 96,
        "duration_s": float(len(shots)),
        "shots": [],
    }
    for i, extra in enumerate(shots):
        shot = {
            "id": f"shot-{i + 1:03d}",
            "start_s": float(i),
            "end_s": float(i + 1),
            "duration_s": 1.0,
            "seed": 10 + i,
            "mode": "i2v",
            "keyframe_prompt": "close-up of a tool on a rainy concrete table",
            "motion_prompt": "slow camera move",
        }
        shot.update(extra)
        board["shots"].append(shot)
    path = folder / "shots.json"
    path.write_text(json.dumps(board), encoding="utf-8")
    return path


def _settings(board: Path, index: int = 0) -> dict:
    doc = json.loads(board.read_text())
    prepared, _ = prepare_board(doc, storyboard_dir=board.parent)
    return keyframes.keyframe_settings(prepared["shots"][index], prepared)


def _face() -> str:
    persona = personas.resolve_persona("claudia")
    return str(personas.reference_image_path(persona, "portrait").resolve())


def _assert_edit(settings: dict, expected: list[str]) -> None:
    assert settings["model_type"] == "qwen_image_edit_plus2_20B"
    assert settings["video_prompt_type"] == "I"
    assert settings["image_refs"] == expected


def _assert_portable(value) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            _assert_portable(key)
            _assert_portable(item)
    elif isinstance(value, list):
        for item in value:
            _assert_portable(item)
    elif isinstance(value, str):
        assert not value.startswith("/")
        assert "/home/" not in value


def test_persona_and_prop_images(project: Path):
    prop = _image(project / "props" / "tool.png")
    board = _write(project, [{"persona": "claudia", "prop_images": ["../../props/tool.png"]}])
    settings = _settings(board)
    _assert_edit(settings, [_face(), str(prop.resolve())])
    assert "second reference image" in settings["prompt"]


@pytest.mark.parametrize("single", [False, True])
def test_prop_images_without_persona(project: Path, single: bool):
    prop = _image(project / "story" / "nested" / "tool.png")
    value = "tool.png" if single else ["tool.png"]
    board = _write(project, [{"persona": None, "prop_images": value}])
    _assert_edit(_settings(board), [str(prop.resolve())])


@pytest.mark.parametrize("extra", [{}, {"prop_images": []}, {"prop_images": None}])
def test_no_references_uses_text_to_image(project: Path, extra: dict):
    settings = _settings(_write(project, [extra]))
    assert settings["model_type"] == "qwen_image_2512_20B"
    assert settings["video_prompt_type"] == ""
    assert "image_refs" not in settings


def test_persona_without_props_is_unchanged(project: Path):
    _assert_edit(_settings(_write(project, [{"persona": "claudia"}])), [_face()])


def test_wide_shot_keeps_prop_second_and_body_reference(project: Path):
    prop = _image(project / "tool.png")
    board = _write(project, [{
        "persona": "claudia",
        "keyframe_prompt": "wide shot of her on a rooftop",
        "prop_images": [str(prop)],
    }])
    refs = _settings(board)["image_refs"]
    assert refs[:2] == [_face(), str(prop.resolve())]
    assert len(refs) == 3 and refs[2].endswith("claudia-reference-sheet.png")


def test_resolution_priority_cwd_fallback_and_deduplication(project: Path):
    local = _image(project / "story" / "nested" / "tool.png")
    _image(project / "cwd" / "tool.png")
    _image(project / "cwd" / "fallback.png")
    face = _face()
    board = _write(project, [{
        "persona": "claudia",
        "prop_images": [
            "tool.png",
            str(local),
            "fallback.png",
            face,
            "../nested/tool.png",
        ],
    }])
    # Relative paths resolve only against the storyboard directory. A cwd copy
    # of fallback.png must not hide a missing storyboard-relative file.
    found, missing = keyframes.resolve_prop_images(
        json.loads(board.read_text())["shots"][0], board.parent
    )
    assert found == [local.resolve(), Path(face)]
    assert missing == ["fallback.png"]


def test_manifest_records_only_prop_basenames(project: Path):
    first = _image(project / "private-assets" / "tool.png")
    second = _image(project / "private-assets" / "lantern.png")
    board = _write(project, [
        {"persona": "claudia", "prop_images": [str(first), str(second), str(first)]},
        {"persona": None, "prop_images": str(second)},
        {"persona": None},
    ])
    manifest, code = keyframes.generate_keyframes(board, backend_name="mock", unload_ollama=False)
    assert code == 0, manifest
    text = (board.parent / "keyframes" / "manifest.json").read_text()
    saved = json.loads(text)
    records = saved["keyframes"]
    assert records["shot-001"]["prop_refs"] == ["tool.png", "lantern.png"]
    assert records["shot-001"]["reference"] == "portrait"
    assert records["shot-002"]["prop_refs"] == ["lantern.png"]
    assert records["shot-002"]["reference"] is None
    assert "prop_refs" not in records["shot-003"]
    assert str(project) not in text
    assert "private-assets" not in text
    _assert_portable(saved)


@pytest.mark.parametrize("kind", ["missing", "directory", "invalid"])
def test_missing_prop_fails_only_that_shot(project: Path, kind: str):
    missing = project / "private-assets" / "missing.png"
    missing.parent.mkdir()
    if kind == "directory":
        missing.mkdir()
    value = [42] if kind == "invalid" else [str(missing)]
    board = _write(project, [
        {"persona": "claudia", "prop_images": value},
        {"persona": None},
    ])
    manifest, code = keyframes.generate_keyframes(board, backend_name="mock", unload_ollama=False)
    assert code == 3
    assert manifest["failed_shots"] == ["shot-001"]
    assert manifest["keyframes"]["shot-002"]["status"] == "passed"
    assert not (board.parent / "keyframes" / "shot-001.png").exists()
    text = (board.parent / "keyframes" / "manifest.json").read_text()
    assert "prop reference image not found" in text
    assert str(project) not in text
    _assert_portable(json.loads(text))


def test_wangp_receives_prop_references(project: Path, monkeypatch):
    engine = project / "engine"
    (engine / "defaults").mkdir(parents=True)
    (engine / "defaults" / "qwen_image_edit_plus2_20B.json").write_text("{}")
    (engine / "wgp.py").write_text(
        "import json, subprocess, sys\n"
        "from pathlib import Path\n"
        "settings = json.loads(Path(sys.argv[sys.argv.index('--process') + 1]).read_text())\n"
        "out = Path(sys.argv[sys.argv.index('--output-dir') + 1])\n"
        "with (Path(__file__).parent / 'calls.jsonl').open('a') as f:\n"
        "    f.write(json.dumps(settings) + '\\n')\n"
        "subprocess.run(['ffmpeg', '-y', '-v', 'error', '-f', 'lavfi', '-i', "
        "'testsrc2=size=160x96:rate=1', '-frames:v', '1', str(out / 'result.jpg')], check=True)\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("OPSIS_WANGP_DIR", str(engine))
    monkeypatch.setenv("OPSIS_WANGP_PYTHON", sys.executable)
    monkeypatch.setenv("OPSIS_QUIET", "1")
    prop = _image(project / "tool.png")
    board = _write(project, [
        {"persona": "claudia", "prop_images": [str(prop)]},
        {"persona": None, "prop_images": str(prop)},
    ])
    manifest, code = keyframes.generate_keyframes(board, backend_name="wangp-cli", unload_ollama=False)
    assert code == 0, manifest
    calls = [json.loads(line) for line in (engine / "calls.jsonl").read_text().splitlines()]
    assert len(calls) == 2
    _assert_edit(calls[0], [_face(), str(prop.resolve())])
    _assert_edit(calls[1], [str(prop.resolve())])


def _nested_prop_project(project: Path) -> tuple[Path, Path, Path]:
    story = project / "tracks" / "song" / "video" / "cut"
    refs = project / "props" / "references"
    first = _image(refs / "utility-knife-crop.jpg")
    second = _image(refs / "crossdraw-knife.jpg")
    (project / "props" / "props.json").write_text(
        json.dumps({"props": {"crossdraw": {"id": "crossdraw", "reference": "references/crossdraw-knife.jpg"}}}),
        encoding="utf-8",
    )
    board = {
        "schema": "opsis-storyboard/1",
        "fps": 24,
        "width": 160,
        "height": 96,
        "duration_s": 1.0,
        "props_bible": "../../../../props/props.json",
        "shots": [{
            "id": "shot-001",
            "start_s": 0.0,
            "end_s": 1.0,
            "duration_s": 1.0,
            "seed": 10,
            "mode": "i2v",
            "persona": None,
            "uses_knife": True,
            "knife_visible": True,
            "keyframe_prompt": "hands hold a single sheathed knife worn horizontally",
            "motion_prompt": "slow camera move",
            "prop_images": [
                "../../../../props/references/utility-knife-crop.jpg",
                "../../../../props/references/crossdraw-knife.jpg",
            ],
        }],
    }
    story.mkdir(parents=True, exist_ok=True)
    path = story / "shots.json"
    path.write_text(json.dumps(board), encoding="utf-8")
    return path, first, second


def test_nested_prop_images_resolve_from_storyboard_dir_not_cwd(project: Path, monkeypatch):
    board, first, second = _nested_prop_project(project)
    other = project / "other-cwd"
    other.mkdir()
    decoy = _image(other / "crossdraw-knife.jpg")
    monkeypatch.chdir(other)
    prepared, _ = prepare_board(json.loads(board.read_text()), storyboard_dir=board.parent)
    found, missing = keyframes.resolve_prop_images(prepared["shots"][0], board.parent)
    assert missing == []
    assert found == [first.resolve(), second.resolve()]
    assert decoy.resolve() not in found
    settings = keyframes.keyframe_settings(prepared["shots"][0], prepared, storyboard_dir=board.parent)
    assert settings["image_refs"] == [str(first.resolve()), str(second.resolve())]
    manifest, code = keyframes.generate_keyframes(
        board, project / "renders-out", backend_name="mock", unload_ollama=False
    )
    assert code == 0, manifest
    assert manifest["keyframes"]["shot-001"]["status"] == "passed"
    assert manifest["keyframes"]["shot-001"]["prop_refs"] == ["utility-knife-crop.jpg", "crossdraw-knife.jpg"]


def test_detached_worker_resolves_nested_prop_images(project: Path, monkeypatch):
    board, first, second = _nested_prop_project(project)
    other = project / "worker-cwd"
    other.mkdir()
    monkeypatch.chdir(other)
    queue = project / "queue"
    distributed.init_queue(board, queue, stage="keyframes")
    saved = json.loads((queue / "shots.json").read_text())
    refs = saved["shots"][0]["prop_images"]
    assert len(refs) == 2
    assert (queue / refs[0]).read_bytes() == first.read_bytes()
    assert (queue / refs[1]).read_bytes() == second.read_bytes()
    first.unlink()
    second.unlink()
    manifest, code = keyframes.generate_keyframes(
        queue / "shots.json", backend_name="mock", unload_ollama=False
    )
    assert code == 0, manifest
    assert manifest["keyframes"]["shot-001"]["status"] == "passed"
    assert manifest["keyframes"]["shot-001"]["prop_refs"] == ["utility-knife-crop.jpg", "crossdraw-knife.jpg"]


def test_distributed_queue_copies_prop_images(project: Path):
    first = _image(project / "a" / "tool.png")
    second = project / "b" / "tool.png"
    second.parent.mkdir()
    second.write_bytes(b"different prop")
    board = _write(project, [
        {"persona": None, "prop_images": [str(first), str(second), str(first)]},
        {"persona": None, "prop_images": str(first)},
        {"persona": None, "prop_images": str(project / "missing.png")},
    ])
    queue = project / "queue"
    distributed.init_queue(board, queue, stage="keyframes")
    text = (queue / "shots.json").read_text()
    assert str(project) not in text
    saved = json.loads(text)
    refs = saved["shots"][0]["prop_images"]
    assert len(refs) == 2
    assert all(not Path(ref).is_absolute() for ref in refs)
    assert saved["shots"][1]["prop_images"] == [refs[0]]
    assert (queue / refs[0]).read_bytes() == first.read_bytes()
    assert (queue / refs[1]).read_bytes() == second.read_bytes()

    first.unlink()
    second.unlink()
    manifest, code = keyframes.generate_keyframes(queue / "shots.json", backend_name="mock", unload_ollama=False)
    assert code == 3
    assert manifest["keyframes"]["shot-001"]["prop_refs"] == ["tool.png", "tool.png"]
    assert manifest["keyframes"]["shot-002"]["status"] == "passed"
    assert manifest["failed_shots"] == ["shot-003"]


def test_claudia_hair_placement_applies_to_bundled_and_cached_personas(project: Path):
    bundle = Path(personas.__file__).resolve().parent / "data" / "personas" / "claudia"
    bundled = json.loads((bundle / "persona.json").read_text())
    canon = json.loads((bundle / "canon.json").read_text())
    for key in ("identity_full", "identity_short"):
        assert "on her left side (viewer's right in a front view)" in bundled[key]
        assert "eight-pointed star hair clip" in bundled[key]

    target = personas.personas_cache_dir() / "claudia"
    shutil.copytree(bundle, target)
    cached = dict(bundled)
    cached["identity_full"] = canon["identity"]["full"]["text"]
    cached["identity_short"] = canon["identity"]["far"]["text"]
    path = target / "persona.json"
    path.write_text(json.dumps(cached))
    resolved = personas.resolve_persona("claudia")
    assert resolved["_location"] == "cache"
    assert resolved["identity_full"] == bundled["identity_full"]
    assert resolved["identity_short"] == bundled["identity_short"]
    assert json.loads(path.read_text())["identity_full"] == cached["identity_full"]

    cached["identity_full"] = "a customized identity"
    path.write_text(json.dumps(cached))
    assert personas.resolve_persona("claudia")["identity_full"] == "a customized identity"
