"""default_backend, save_config preservation, and --backend auto."""

from __future__ import annotations

import json
from pathlib import Path

from opsis.cli import main
from opsis.hardware import auto_backend, default_backend, load_config, resolve_render_backend, save_config
from opsis.ui_manifest import load_state


def _write_config(path: Path, doc: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc), encoding="utf-8")


def test_default_backend_reads_known_render_backend(tmp_path: Path, monkeypatch) -> None:
    config = tmp_path / "config.json"
    monkeypatch.setenv("OPSIS_CONFIG", str(config))
    assert default_backend("wangp-cli") == "wangp-cli"
    _write_config(config, {"render_backend": "comfyui"})
    assert default_backend("mock") == "comfyui"
    _write_config(config, {"render_backend": "sdcpp"})
    assert default_backend("wangp-cli") == "sdcpp"
    _write_config(config, {"render_backend": "not-a-backend"})
    assert default_backend("mock") == "mock"


def test_auto_backend_never_mock(tmp_path: Path, monkeypatch) -> None:
    config = tmp_path / "config.json"
    monkeypatch.setenv("OPSIS_CONFIG", str(config))
    _write_config(config, {"render_backend": "mock"})
    assert auto_backend() == "wangp-cli"
    assert resolve_render_backend("auto", omitted_default="mock") == "wangp-cli"
    _write_config(config, {"render_backend": "wangp-cli"})
    assert resolve_render_backend("auto", omitted_default="mock") == "wangp-cli"


def test_omitted_backend_uses_manifest_then_render_backend(tmp_path: Path, monkeypatch) -> None:
    config = tmp_path / "config.json"
    monkeypatch.setenv("OPSIS_CONFIG", str(config))
    _write_config(config, {"render_backend": "wangp-cli"})
    assert resolve_render_backend(None, omitted_default="mock", recorded="mock") == "mock"
    assert resolve_render_backend(None, omitted_default="mock") == "wangp-cli"
    assert resolve_render_backend("mock", omitted_default="wangp-cli") == "mock"


def test_omitted_without_render_backend_keeps_fallback(tmp_path: Path, monkeypatch) -> None:
    config = tmp_path / "config.json"
    monkeypatch.setenv("OPSIS_CONFIG", str(config))
    _write_config(config, {"profile": "nvidia-24g"})
    assert resolve_render_backend(None, omitted_default="mock") == "mock"
    assert resolve_render_backend(None, omitted_default="wangp-cli") == "wangp-cli"


def test_save_config_preserves_render_dirs(tmp_path: Path, monkeypatch) -> None:
    config = tmp_path / "cfg" / "config.json"
    monkeypatch.setenv("OPSIS_CONFIG", str(config))
    save_config({
        "profile": "nvidia-24g",
        "gpu_index": 0,
        "backend": "cuda",
        "device_env": {},
        "render_backend": "comfyui",
        "comfy_dir": str(tmp_path / "ComfyUI"),
        "sdcpp_dir": str(tmp_path / "sdcpp"),
        "sdcpp_models": {"video": "a.gguf"},
    })
    save_config({
        "profile": "nvidia-24g",
        "gpu_index": 0,
        "backend": "cuda",
        "device_env": {},
    })
    loaded = load_config()
    assert loaded is not None
    assert loaded["render_backend"] == "comfyui"
    assert loaded["comfy_dir"] == str(tmp_path / "ComfyUI")
    assert loaded["sdcpp_dir"] == str(tmp_path / "sdcpp")
    assert loaded["sdcpp_models"] == {"video": "a.gguf"}


def test_produce_accepts_auto_and_omitted_stays_mock(tmp_path: Path, monkeypatch, capsys) -> None:
    config = tmp_path / "config.json"
    monkeypatch.setenv("OPSIS_CONFIG", str(config))
    shots = tmp_path / "shots.json"
    shots.write_text(
        '{"schema":"opsis-storyboard/1","duration_s":2.0,"fps":24,"width":160,"height":96,'
        '"aspect":"16:9","profile":"cpu-orchestrator","shots":[{"id":"shot-001","index":0,'
        '"start_s":0.0,"end_s":2.0,"duration_s":2.0,"seed":1,"keyframe_prompt":"original scene",'
        '"motion_prompt":"slow camera move","mode":"t2v","lip_sync":false,"model":"wan2.2-ti2v-5b"}]}',
        encoding="utf-8",
    )
    code = main([
        "produce", str(shots), "--out-dir", str(tmp_path / "renders"),
        "--quality", "draft", "--no-audio", "--json", "--allow-t2v-fallback",
    ])
    payload = json.loads(capsys.readouterr().out)
    assert code == 0
    assert payload.get("backend") == "mock"

    _write_config(config, {"render_backend": "mock"})
    from opsis.cli import _resolve_produce_inputs
    import argparse

    args = argparse.Namespace(input=str(shots), backend="auto", max_attempts=None, audio=None)
    _, backend, _, _ = _resolve_produce_inputs(args)
    assert backend == "wangp-cli"


def test_keyframes_auto_maps_off_mock(tmp_path: Path, monkeypatch) -> None:
    config = tmp_path / "config.json"
    monkeypatch.setenv("OPSIS_CONFIG", str(config))
    _write_config(config, {"render_backend": "mock"})
    assert resolve_render_backend("auto", omitted_default="wangp-cli") == "wangp-cli"


def test_tui_snapshot_auto_and_manifest(tmp_path: Path, monkeypatch) -> None:
    config = tmp_path / "config.json"
    monkeypatch.setenv("OPSIS_CONFIG", str(config))
    shots = tmp_path / "shots.json"
    shots.write_text(json.dumps({
        "schema": "opsis-storyboard/1",
        "duration_s": 2.0,
        "fps": 24,
        "width": 160,
        "height": 96,
        "profile": "cpu-orchestrator",
        "shots": [{"id": "shot-001", "index": 0, "start_s": 0.0, "end_s": 2.0, "duration_s": 2.0, "seed": 1, "mode": "t2v"}],
    }), encoding="utf-8")
    state = load_state(shots, tmp_path / "renders", backend="auto")
    assert state["options"]["backend"] == "wangp-cli"
    _write_config(config, {"render_backend": "mock"})
    state = load_state(shots, tmp_path / "renders")
    assert state["options"]["backend"] == "mock"
