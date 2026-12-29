"""Automated contact sheets, incremental rendering, and per-shot keyframes."""

from __future__ import annotations

import builtins
import json
import subprocess
import sys
from pathlib import Path

import pytest

from opsis import backends, contact_sheet, keyframes
from opsis.backends import MockVideoBackend, WanGPCliBackend, attach_shot_media, wangp_settings_for_shot
from opsis.cli import main, select_assembly_clips
from opsis.qa_loop import produce
from opsis.storyboard import prepare_board

FIXTURE = Path(__file__).parent / "fixtures" / "wangp-v24.01-keyframes.json"


def _run(cmd):
    subprocess.run(cmd, check=True, capture_output=True)


def _board(tmp_path: Path, count: int = 3, **extra) -> Path:
    shots = []
    for i in range(count):
        shots.append({
            "id": f"shot-{i + 1:03d}",
            "index": i,
            "start_s": float(i),
            "end_s": float(i + 1),
            "duration_s": 1.0,
            "seed": 10 + i,
            "mode": "i2v",
            "model": "wan2.2-i2v-a14b",
            "keyframe_prompt": f"rainy concrete scene {i + 1}",
            "motion_prompt": "slow camera move",
        })
    board = {
        "schema": "opsis-storyboard/1",
        "fps": 24,
        "width": 160,
        "height": 96,
        "duration_s": float(count),
        "shots": shots,
    }
    board.update(extra)
    path = tmp_path / "shots.json"
    path.write_text(json.dumps(board), encoding="utf-8")
    return path


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _jpeg(path: Path) -> tuple[int, int]:
    data = path.read_bytes()
    assert data[:2] == b"\xff\xd8" and data[-2:] == b"\xff\xd9"
    proc = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream=codec_name,width,height", "-of", "json", str(path)],
        check=True, capture_output=True, text=True,
    )
    stream = json.loads(proc.stdout)["streams"][0]
    assert stream["codec_name"] == "mjpeg"
    return int(stream["width"]), int(stream["height"])


def _duration(path: Path) -> float:
    proc = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        check=True, capture_output=True, text=True,
    )
    return float(proc.stdout.strip())


def _audio(path: Path, seconds: float = 3.0) -> Path:
    _run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}", str(path)])
    return path


def _streams(path: Path) -> list[str]:
    proc = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream=codec_type", "-of", "csv=p=0", str(path)],
        check=True, capture_output=True, text=True,
    )
    return proc.stdout.split()


def _persona(root: Path) -> Path:
    folder = root / "personas" / "claudia"
    folder.mkdir(parents=True)
    face = folder / "face.png"
    _run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=64x64:rate=1", "-frames:v", "1", str(face)])
    doc = {
        "schema_version": "opsis-persona/1",
        "id": "claudia",
        "name": "Claudia",
        "identity_full": "an adult singer with a dark bob and a headset microphone",
        "identity_short": "an adult singer",
        "reference_images": {"face_sheet": "face.png"},
        "looks": {"noir": {"description": "a long black coat"}},
        "default_look": "noir",
    }
    (folder / "persona.json").write_text(json.dumps(doc), encoding="utf-8")
    return face


class Recording(MockVideoBackend):
    def __init__(self):
        self.calls: list[tuple[str, int]] = []

    def render_shot(self, shot, out_path, attempt, board):
        self.calls.append((str(shot["id"]), attempt))
        return super().render_shot(shot, out_path, attempt, board)


@pytest.fixture
def project(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("OPSIS_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("OPSIS_METRICS", "0")
    return tmp_path


def test_contact_sheets_for_renders_keyframes_and_video(project: Path, monkeypatch):
    board = _board(project)
    out = project / "renders"
    manifest, code = produce(board, out, backend_name="mock", unload_ollama=False, allow_t2v_fallback=True)
    assert code == 0
    assert manifest["outputs"]["contact_sheet"] == "contact-sheet.jpg"
    _jpeg(out / "contact-sheet.jpg")

    seen = []
    original = contact_sheet.render_tiles

    def capture(tiles, dest, **kwargs):
        seen.append([(t.label, t.path.name if t.path else None, t.failed) for t in tiles])
        return original(tiles, dest, **kwargs)

    monkeypatch.setattr(contact_sheet, "render_tiles", capture)
    (out / "contact-sheet.jpg").unlink()
    assert main(["contact-sheet", str(out / "shots"), "--cols", "2", "--tile-width", "200", "--json"]) == 0
    width, _ = _jpeg(out / "contact-sheet.jpg")
    assert width == 6 + 2 * (200 + 6)
    assert [t[0] for t in seen[-1]] == ["shot-001", "shot-002", "shot-003"]
    assert _load(out / "manifest.json")["outputs"]["contact_sheet"] == "contact-sheet.jpg"

    assert main(["keyframes", str(board), "--backend", "mock", "--json"]) == 0
    kf = project / "keyframes"
    custom = project / "review.jpg"
    assert main(["contact-sheet", str(kf), "--out", str(custom)]) == 0
    _jpeg(custom)
    assert [t[1] for t in seen[-1]] == ["shot-001.png", "shot-002.png", "shot-003.png"]

    video_sheet = project / "timeline.jpg"
    assert main(["contact-sheet", str(out / "final.mp4"), "--out", str(video_sheet)]) == 0
    _jpeg(video_sheet)
    assert len(seen[-1]) == 12
    assert seen[-1][0][0] == "00:00.1"
    assert all(":" in t[0] for t in seen[-1])


def test_contact_sheet_marks_best_effort_and_works_without_pillow(project: Path, monkeypatch):
    board = _board(project, count=2)
    doc = _load(board)
    doc["shots"][1]["mock_always_fail"] = True
    doc["shots"][1]["mock_fail_mode"] = "frozen"
    board.write_text(json.dumps(doc))
    out = project / "renders"
    manifest, code = produce(board, out, backend_name="mock", max_attempts=1, allow_best_effort=True, unload_ollama=False, allow_t2v_fallback=True)
    assert code == 0
    assert manifest["status"] == "best_effort"
    tiles, _ = contact_sheet.collect_tiles(out)
    assert [(t.label, t.failed) for t in tiles] == [("shot-001", False), ("shot-002", True)]

    real_import = builtins.__import__

    def no_pillow(name, *args, **kwargs):
        if name == "PIL" or name.startswith("PIL."):
            raise ImportError("Pillow unavailable")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_pillow)
    dest = contact_sheet.make_contact_sheet(out, out=project / "fallback.jpg")
    _jpeg(dest)


def test_partial_and_failed_runs_still_make_contact_sheet(project: Path):
    board = _board(project)
    out = project / "preview"
    manifest, code = produce(board, out, backend_name="mock", test_count=1, unload_ollama=False, allow_t2v_fallback=True)
    assert code == 0
    _jpeg(out / "contact-sheet.jpg")

    doc = _load(board)
    doc["shots"][0]["mock_always_fail"] = True
    doc["shots"][0]["mock_fail_mode"] = "missing"
    board.write_text(json.dumps(doc))
    failed = project / "failed"
    manifest, code = produce(board, failed, backend_name="mock", max_attempts=1, unload_ollama=False, allow_t2v_fallback=True)
    assert code == 3
    assert manifest["outputs"]["contact_sheet"] == "contact-sheet.jpg"
    tiles, _ = contact_sheet.collect_tiles(failed)
    assert tiles[0].failed


def test_contact_sheet_error_does_not_fail_render(project: Path, monkeypatch, capsys):
    board = _board(project, count=1)

    def broken(*args, **kwargs):
        raise RuntimeError("contact sheet exploded")

    monkeypatch.setattr(contact_sheet, "render_tiles", broken)
    out = project / "renders"
    manifest, code = produce(board, out, backend_name="mock", unload_ollama=False, allow_t2v_fallback=True)
    assert code == 0
    assert (out / "final.mp4").is_file()
    assert "contact_sheet" not in manifest["outputs"]
    assert "contact sheet exploded" in capsys.readouterr().err


def test_assemble_cli_generates_contact_sheet_and_preserves_resume_data(project: Path):
    board = _board(project, count=2)
    out = project / "renders"
    _, code = produce(board, out, backend_name="mock", unload_ollama=False, allow_t2v_fallback=True)
    assert code == 0
    (out / "contact-sheet.jpg").unlink()
    assert main([
        "assemble", "--storyboard", str(board), "--clips-dir", str(out / "shots"),
        "--out", str(out / "final.mp4"), "--json",
    ]) == 0
    _jpeg(out / "contact-sheet.jpg")
    manifest = _load(out / "manifest.json")
    assert manifest["outputs"]["contact_sheet"] == "contact-sheet.jpg"
    assert len(manifest["attempts"]) == 2
    assert set(manifest["selected_clips"]) == {"shot-001", "shot-002"}


def test_resume_renders_only_missing_and_failed_shots(project: Path, capsys):
    board = _board(project)
    doc = _load(board)
    doc["shots"][2]["mock_always_fail"] = True
    doc["shots"][2]["mock_fail_mode"] = "frozen"
    board.write_text(json.dumps(doc))
    out = project / "renders"
    audio = _audio(project / "song.wav")
    _, code = produce(board, out, backend_name="mock", max_attempts=1, allow_best_effort=True, audio=audio, unload_ollama=False, allow_t2v_fallback=True)
    assert code == 0
    first = (out / "shots" / "shot-001-a1.mp4").read_bytes()
    (out / "shots" / "shot-002-a1.mp4").unlink()

    doc["shots"][2].pop("mock_always_fail")
    board.write_text(json.dumps(doc))
    (out / "final.mp4").unlink()
    (out / "contact-sheet.jpg").unlink()
    capsys.readouterr()

    engine = Recording()
    manifest, code = produce(board, out, backend=engine, resume=True, unload_ollama=False, allow_t2v_fallback=True)
    assert code == 0, manifest
    assert engine.calls == [("shot-002", 2), ("shot-003", 2)]
    assert "[opsis] reusing 1 existing shot(s); rendering 2 shot(s): shot-002, shot-003" in capsys.readouterr().err
    assert (out / "shots" / "shot-001-a1.mp4").read_bytes() == first
    assert manifest["status"] == "passed"
    assert abs(_duration(out / "final.mp4") - 3.0) < 0.15
    assert "audio" in _streams(out / "final.mp4")
    _jpeg(out / "contact-sheet.jpg")

    again = Recording()
    manifest, code = produce(board, out, backend=again, resume=True, unload_ollama=False, allow_t2v_fallback=True)
    assert code == 0
    assert again.calls == []


def test_resume_without_manifest_checks_clips_on_disk(project: Path):
    board = _board(project, count=2)
    out = project / "renders"
    _, code = produce(board, out, backend_name="mock", unload_ollama=False, allow_t2v_fallback=True)
    assert code == 0
    (out / "manifest.json").unlink()
    engine = Recording()
    _, code = produce(board, out, backend=engine, resume=True, unload_ollama=False, allow_t2v_fallback=True)
    assert code == 0
    assert engine.calls == []


def test_rerender_changes_only_requested_shot_and_rebuilds_full_cut(project: Path, capsys):
    board = _board(project)
    out = project / "renders"
    audio = _audio(project / "song.wav")
    _, code = produce(board, out, backend_name="mock", audio=audio, quality="draft", unload_ollama=False, allow_t2v_fallback=True)
    assert code == 0
    untouched = {
        name: ((out / "shots" / name).read_bytes(), (out / "shots" / name).stat().st_mtime_ns)
        for name in ("shot-001-a1.mp4", "shot-003-a1.mp4")
    }
    (out / "contact-sheet.jpg").unlink()
    capsys.readouterr()

    # No --backend: the CLI continues with the backend recorded by the previous run.
    code = main(["produce", str(board), "--out-dir", str(out), "--rerender", "002", "--no-unload-ollama", "--json", "--allow-t2v-fallback"])
    assert code == 0
    captured = capsys.readouterr()
    assert "[opsis] reusing 2 existing shot(s); rendering 1 shot(s): shot-002" in captured.err
    manifest = _load(out / "manifest.json")
    assert manifest["quality"] == "draft"
    assert manifest["selected_clips"]["shot-002"]["output"] == "shots/shot-002-a2.mp4"
    assert (out / "shots" / "shot-002-a2.mp4").is_file()
    for name, (data, mtime) in untouched.items():
        path = out / "shots" / name
        assert path.read_bytes() == data
        assert path.stat().st_mtime_ns == mtime
    assert sorted(p.name for p in (out / "shots").glob("*.mp4")) == [
        "shot-001-a1.mp4", "shot-002-a1.mp4", "shot-002-a2.mp4", "shot-003-a1.mp4",
    ]
    assert abs(_duration(out / "final.mp4") - 3.0) < 0.15
    assert "audio" in _streams(out / "final.mp4")
    _jpeg(out / "contact-sheet.jpg")
    clips, _, refusal = select_assembly_clips(_load(board), out / "shots")
    assert refusal is None
    assert clips["shot-002"].name == "shot-002-a2.mp4"

    old_seed = next(a["seed"] for a in manifest["previous_attempts"] if a["shot_id"] == "shot-002")
    new_seed = next(a["seed"] for a in manifest["attempts"] if a["shot_id"] == "shot-002")
    assert old_seed != new_seed


def test_rerender_keeps_other_best_effort_shots(project: Path):
    board = _board(project)
    doc = _load(board)
    doc["shots"][0]["mock_always_fail"] = True
    doc["shots"][0]["mock_fail_mode"] = "frozen"
    board.write_text(json.dumps(doc))
    out = project / "renders"
    _, code = produce(board, out, backend_name="mock", max_attempts=1, allow_best_effort=True, unload_ollama=False, allow_t2v_fallback=True)
    assert code == 0
    engine = Recording()
    manifest, code = produce(board, out, backend=engine, rerender="shot-003", max_attempts=1, unload_ollama=False, allow_t2v_fallback=True)
    assert code == 0
    assert engine.calls == [("shot-003", 2)]
    assert manifest["status"] == "best_effort"
    assert manifest["selected_clips"]["shot-001"]["status"] == "failed"
    assert (out / "final.mp4").is_file()


def test_rerender_rejects_unknown_or_conflicting_selection(project: Path):
    board = _board(project, count=1)
    out = project / "renders"
    assert main(["produce", str(board), "--out-dir", str(out), "--backend", "mock", "--rerender", "099", "--json", "--allow-t2v-fallback"]) == 2
    assert main(["produce", str(board), "--out-dir", str(out), "--backend", "mock", "--rerender", "001", "--test", "1", "--json", "--allow-t2v-fallback"]) == 2
    assert main(["produce", str(board), "--out-dir", str(out), "--backend", "mock", "--rerender", "", "--json", "--allow-t2v-fallback"]) == 2


def test_interrupted_run_can_resume(project: Path):
    board = _board(project)

    class Interrupt(Recording):
        def render_shot(self, shot, out_path, attempt, board):
            if shot["id"] == "shot-002":
                raise KeyboardInterrupt()
            return super().render_shot(shot, out_path, attempt, board)

    out = project / "renders"
    with pytest.raises(KeyboardInterrupt):
        produce(board, out, backend=Interrupt(), unload_ollama=False, allow_t2v_fallback=True)
    engine = Recording()
    _, code = produce(board, out, backend=engine, resume=True, unload_ollama=False, allow_t2v_fallback=True)
    assert code == 0
    assert [sid for sid, _ in engine.calls] == ["shot-002", "shot-003"]


def test_mock_keyframes_skip_overwrite_and_feed_video(project: Path):
    _persona(project / "cache")
    board = _board(project, persona="claudia")
    doc = _load(board)
    doc["shots"][1].update({"mode": "s2v", "lip_sync": True, "model": "wan2.2-s2v-14b"})
    doc["shots"][2]["persona"] = None
    board.write_text(json.dumps(doc))

    assert main(["keyframes", str(board), "--backend", "mock", "--test", "1", "--json"]) == 0
    kf = project / "keyframes"
    assert sorted(p.name for p in kf.glob("shot-*.png")) == ["shot-001.png"]

    assert main(["keyframes", str(board), "--backend", "mock", "--json"]) == 0
    manifest = _load(kf / "manifest.json")
    assert manifest["skipped"] == ["shot-001"]
    assert manifest["generated"] == ["shot-002", "shot-003"]
    assert manifest["outputs"]["contact_sheet"] == "contact-sheet.jpg"
    _jpeg(kf / "contact-sheet.jpg")
    for i in range(1, 4):
        assert (kf / f"shot-{i:03d}.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    before = {p.name: p.stat().st_mtime_ns for p in kf.glob("shot-*.png")}
    assert main(["keyframes", str(board), "--backend", "mock", "--json"]) == 0
    assert _load(kf / "manifest.json")["generated"] == []
    assert before == {p.name: p.stat().st_mtime_ns for p in kf.glob("shot-*.png")}

    assert main(["keyframes", str(board), "--backend", "mock", "--shots", "002", "--overwrite", "--json"]) == 0
    manifest = _load(kf / "manifest.json")
    assert manifest["generated"] == ["shot-002"]
    assert manifest["keyframes"]["shot-002"]["generation"] == 2

    prepared, _ = prepare_board(_load(board), storyboard_dir=project)
    audio = _audio(project / "song.wav")
    settings = []
    for shot in prepared["shots"]:
        attach_shot_media(shot, prepared, project / "work", audio_fallback=audio)
        settings.append(wangp_settings_for_shot(shot, prepared))
    assert settings[0]["model_type"] == "i2v_2_2"
    assert settings[0]["image_start"] == str((kf / "shot-001.png").resolve())
    assert settings[1]["model_type"] == "infinitetalk"
    assert settings[1]["image_refs"] == [str((kf / "shot-002.png").resolve())]
    assert settings[1]["audio_guide"]
    assert settings[2]["model_type"] == "i2v_2_2"


def test_keyframe_discovery_priority_and_legacy_location(project: Path):
    board = _board(project, count=1)
    doc = _load(board)
    doc["shots"][0]["model"] = "wan2.2-t2v-a14b"
    legacy = project / "shot-001.png"
    legacy.write_bytes(b"legacy")
    prepared, _ = prepare_board(doc, storyboard_dir=project)
    shot = prepared["shots"][0]
    notes = attach_shot_media(shot, prepared, project / "work")
    assert notes["image_start"] == str(legacy.resolve())
    assert wangp_settings_for_shot(shot, prepared)["model_type"] == "i2v_2_2"

    custom = project / "custom-stills"
    assert main(["keyframes", str(board), "--backend", "mock", "--out-dir", str(custom), "--json"]) == 0
    notes = attach_shot_media(shot, prepared, project / "work")
    assert notes["image_start"] == str((custom / "shot-001.png").resolve())

    shot["keyframe_image"] = str(legacy)
    notes = attach_shot_media(shot, prepared, project / "work")
    assert notes["image_start"] == str(legacy.resolve())
    assert notes["image_start_source"] == "shot keyframe_image"


def _fake_wangp(root: Path, *, black: bool = False) -> Path:
    fixture = _load(FIXTURE)
    engine = root / "engine"
    (engine / "defaults").mkdir(parents=True)
    for key, model in fixture["models"].items():
        (engine / "defaults" / f"{key}.json").write_text(json.dumps({"model": model}))
    source = "color=c=black:s=160x96:r=1" if black else "testsrc2=size=160x96:r=1"
    script = f"""import json, subprocess, sys
from pathlib import Path
args = sys.argv[1:]
settings = json.loads(Path(args[args.index("--process") + 1]).read_text())
out = Path(args[args.index("--output-dir") + 1])
with (Path(__file__).parent / "calls.jsonl").open("a") as f:
    f.write(json.dumps(settings) + "\\n")
subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", {source!r}, "-frames:v", "1", str(out / "result.jpg")], check=True)
"""
    (engine / "wgp.py").write_text(script, encoding="utf-8")
    return engine


def test_wangp_keyframe_settings_match_pinned_models(project: Path):
    fixture = _load(FIXTURE)
    pins = _load(Path(__file__).resolve().parents[1] / "pins.json")
    assert fixture["commit"] == pins["engine"]["commit"]
    face = _persona(project / "cache")
    board = _board(project, count=2, persona="claudia")
    doc = _load(board)
    doc["shots"][1]["persona"] = None
    prepared, _ = prepare_board(doc, storyboard_dir=project)
    edit = keyframes.keyframe_settings(prepared["shots"][0], prepared)
    still = keyframes.keyframe_settings(prepared["shots"][1], prepared)

    assert edit["model_type"] == "qwen_image_edit_plus2_20B"
    assert still["model_type"] == "qwen_image_2512_20B"
    assert edit["image_refs"] == [str(face.resolve())]
    assert edit["video_prompt_type"] == "I"
    assert edit["video_prompt_type"] in fixture["edit_video_prompt_types"]
    assert "image_refs" not in still
    assert still["video_prompt_type"] == ""
    assert "a long black coat" in edit["prompt"]
    for settings in (edit, still):
        assert settings["model_type"] in fixture["models"]
        assert set(settings) - {"model_type"} <= set(fixture["settings_keys"])
        assert settings["image_mode"] == 1
        assert settings["image_prompt_type"] == ""
        assert "image_start" not in settings
        assert "single cinematic film still" in settings["prompt"]
        assert "collage" in settings["negative_prompt"]

    # When the pinned engine is available locally, compare against its actual lookup files.
    import os
    installed = os.environ.get("OPSIS_WANGP_DIR")
    if installed and (Path(installed) / "defaults").is_dir():
        for key in keyframes.KEYFRAME_MODELS:
            assert (Path(installed) / "defaults" / f"{key}.json").is_file()


def test_wangp_keyframes_convert_output_and_unload_ollama(project: Path, monkeypatch):
    face = _persona(project / "cache")
    board = _board(project, count=2, persona="claudia")
    doc = _load(board)
    doc["shots"][1]["persona"] = None
    board.write_text(json.dumps(doc))
    engine = _fake_wangp(project)
    monkeypatch.setenv("OPSIS_WANGP_DIR", str(engine))
    monkeypatch.setenv("OPSIS_WANGP_PYTHON", sys.executable)
    monkeypatch.setenv("OPSIS_QUIET", "1")
    events = []

    from contextlib import contextmanager

    @contextmanager
    def handoff(**kwargs):
        events.append(kwargs["enabled"])
        yield {"unloaded": [], "reachable": True}

    monkeypatch.setattr(keyframes, "vram_handoff", handoff)
    manifest, code = keyframes.generate_keyframes(board, backend_name="wangp-cli")
    assert code == 0, manifest
    assert events == [True]
    calls = [json.loads(line) for line in (engine / "calls.jsonl").read_text().splitlines()]
    assert [c["model_type"] for c in calls] == ["qwen_image_edit_plus2_20B", "qwen_image_2512_20B"]
    assert calls[0]["image_refs"] == [str(face.resolve())]
    for i in (1, 2):
        path = project / "keyframes" / f"shot-{i:03d}.png"
        assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    _jpeg(project / "keyframes" / "contact-sheet.jpg")


def test_black_keyframe_fails_and_preserves_previous_image(project: Path, monkeypatch):
    board = _board(project, count=1)
    assert main(["keyframes", str(board), "--backend", "mock", "--json"]) == 0
    dest = project / "keyframes" / "shot-001.png"
    previous = dest.read_bytes()
    engine = _fake_wangp(project, black=True)
    monkeypatch.setenv("OPSIS_WANGP_DIR", str(engine))
    monkeypatch.setenv("OPSIS_WANGP_PYTHON", sys.executable)
    monkeypatch.setenv("OPSIS_QUIET", "1")
    manifest, code = keyframes.generate_keyframes(board, backend_name="wangp-cli", overwrite=True, unload_ollama=False)
    assert code == 3
    assert manifest["failed_shots"] == ["shot-001"]
    assert "black" in manifest["keyframes"]["shot-001"]["error"]
    assert dest.read_bytes() == previous


def test_keyframes_refuse_missing_wangp_model(project: Path, monkeypatch):
    board = _board(project, count=1)
    engine = _fake_wangp(project)
    (engine / "defaults" / "qwen_image_2512_20B.json").unlink()
    monkeypatch.setenv("OPSIS_WANGP_DIR", str(engine))
    with pytest.raises(ValueError, match="qwen_image_2512_20B"):
        keyframes.generate_keyframes(board, backend_name="wangp-cli", unload_ollama=False)
    assert not (engine / "calls.jsonl").exists()
