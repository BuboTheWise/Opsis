"""Path discovery, projects listing, and human-readable where/projects output."""

from __future__ import annotations

import json
from pathlib import Path

from opsis.cli import main
from opsis.paths import discover_paths, format_projects, format_where, list_projects


def test_discover_paths_uses_env_and_writes_config(tmp_path: Path, monkeypatch) -> None:
    home = tmp_path / "home"
    home.mkdir()
    opsis = tmp_path / "Opsis"
    (opsis / "skills" / "opsis").mkdir(parents=True)
    (opsis / "bootstrap.sh").write_text("#!/bin/sh\n", encoding="utf-8")
    (opsis / "skills" / "opsis" / "SKILL.md").write_text("# opsis\n", encoding="utf-8")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home / ".config"))
    monkeypatch.setenv("OPSIS_HOME", str(opsis))
    monkeypatch.delenv("MELOS_HOME", raising=False)
    report = discover_paths(create_config=True)
    assert report["ok"] is True
    assert report["opsis_home"] == str(opsis.resolve())
    assert report["sources"]["opsis_home"] == "env:OPSIS_HOME"
    cfg = home / ".config" / "bubo" / "paths.toml"
    assert cfg.is_file()
    text = cfg.read_text(encoding="utf-8")
    assert "opsis_home" in text
    assert report["next_command"] == "opsis projects"


def test_list_projects_finds_shots(tmp_path: Path, monkeypatch) -> None:
    project = tmp_path / "film"
    project.mkdir()
    (project / "shots.json").write_text("{}", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    payload = list_projects({
        "project_roots": [str(tmp_path)],
    })
    assert payload["ok"] is True
    assert any(item["shots"].endswith("shots.json") for item in payload["projects"])
    text = format_projects(payload)
    assert "Step 1/2" in text
    assert "PASS" in text
    assert "next:" in text


def test_where_cli_human_and_json_share_exit_code(tmp_path: Path, monkeypatch, capsys) -> None:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home / ".config"))
    monkeypatch.setenv("OPSIS_HOME", str(Path(__file__).resolve().parent.parent))
    code = main(["where"])
    human = capsys.readouterr().out
    assert "Step 1/3" in human
    assert "PASS" in human or "FAIL" in human
    assert "next:" in human
    code_json = main(["where", "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert code == code_json
    assert "opsis_home" in payload
    assert payload.get("human_command", "").startswith("opsis where")
    assert "--json" not in payload.get("human_command", "")
    assert payload.get("next_command")
    text = format_where(payload)
    assert "next:" in text


def test_produce_json_includes_detach_and_reattach(tmp_path: Path, capsys) -> None:
    shots = tmp_path / "shots.json"
    shots.write_text(
        '{"schema":"opsis-storyboard/1","duration_s":2.0,"fps":24,"width":160,"height":96,'
        '"aspect":"16:9","profile":"cpu-orchestrator","shots":[{"id":"shot-001","index":0,'
        '"start_s":0.0,"end_s":2.0,"duration_s":2.0,"seed":1,"keyframe_prompt":"original scene",'
        '"motion_prompt":"slow camera move","mode":"i2v","lip_sync":false,"model":"wan2.2-ti2v-5b"}]}',
        encoding="utf-8",
    )
    code = main(["produce", str(shots), "--out-dir", str(tmp_path / "renders"), "--backend", "mock", "--json", "--allow-t2v-fallback"])
    payload = json.loads(capsys.readouterr().out)
    assert code == 0
    assert "human_command" in payload
    assert str(shots.resolve()) in payload["human_command"]
    assert payload["detach_command"].endswith(" &")
    assert payload["reattach_command"].startswith("opsis tui ")


def _hw_config(tmp_path: Path, monkeypatch, doc: dict) -> Path:
    config = tmp_path / "opsis-config.json"
    config.write_text(json.dumps(doc), encoding="utf-8")
    monkeypatch.setenv("OPSIS_CONFIG", str(config))
    return config


def test_where_reports_wangp_render_backend(tmp_path: Path, monkeypatch) -> None:
    home = tmp_path / "home"
    home.mkdir()
    wangp = tmp_path / "Wan2GP"
    wangp.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home / ".config"))
    monkeypatch.setenv("OPSIS_HOME", str(Path(__file__).resolve().parent.parent))
    _hw_config(tmp_path, monkeypatch, {"wangp_dir": str(wangp)})
    report = discover_paths(create_config=False)
    assert report["render_backend"] == "wangp-cli"
    assert report["engine_dir"] == str(wangp.resolve())
    assert "wangp_dir" in report
    assert "wangp_dir" not in report["missing"]


def test_where_comfyui_does_not_require_wangp(tmp_path: Path, monkeypatch) -> None:
    home = tmp_path / "home"
    home.mkdir()
    comfy = tmp_path / "ComfyUI"
    comfy.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home / ".config"))
    monkeypatch.setenv("OPSIS_HOME", str(Path(__file__).resolve().parent.parent))
    monkeypatch.delenv("OPSIS_WANGP_DIR", raising=False)
    _hw_config(tmp_path, monkeypatch, {"render_backend": "comfyui", "comfy_dir": str(comfy)})
    report = discover_paths(create_config=False)
    assert report["render_backend"] == "comfyui"
    assert report["engine_dir"] == str(comfy.resolve())
    assert "wangp_dir" not in report["missing"]
    assert "comfy_dir" not in report["missing"]


def test_where_sdcpp_reports_sdcpp_dir(tmp_path: Path, monkeypatch) -> None:
    home = tmp_path / "home"
    home.mkdir()
    engine = tmp_path / "sdcpp"
    engine.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home / ".config"))
    monkeypatch.setenv("OPSIS_HOME", str(Path(__file__).resolve().parent.parent))
    _hw_config(tmp_path, monkeypatch, {"render_backend": "sdcpp", "sdcpp_dir": str(engine)})
    report = discover_paths(create_config=False)
    assert report["render_backend"] == "sdcpp"
    assert report["engine_dir"] == str(engine.resolve())
    assert "wangp_dir" not in report["missing"]
    payload = json.loads(json.dumps(report))
    text = format_where(payload)
    assert "engine_dir" in text


def test_projects_cli_human_output(tmp_path: Path, monkeypatch, capsys) -> None:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home / ".config"))
    monkeypatch.setenv("OPSIS_HOME", str(Path(__file__).resolve().parent.parent))
    code = main(["projects"])
    out = capsys.readouterr().out
    assert code == 0
    assert "Step 1/2" in out
    assert "next:" in out
