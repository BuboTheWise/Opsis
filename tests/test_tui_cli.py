"""opsis tui CLI entry, snapshot, and missing Textual handling."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from opsis.cli import main


def _board(tmp_path: Path) -> Path:
    board = {
        "schema": "opsis-storyboard/1",
        "duration_s": 2.0,
        "fps": 24,
        "width": 832,
        "height": 480,
        "profile": "24gb-3090",
        "shots": [
            {"id": "shot-001", "start_s": 0.0, "end_s": 2.0, "duration_s": 2.0, "seed": 1, "mode": "i2v"}
        ],
    }
    path = tmp_path / "shots.json"
    path.write_text(json.dumps(board), encoding="utf-8")
    return path


def test_pyproject_tui_extra() -> None:
    if sys.version_info < (3, 11):
        return
    import tomllib

    data = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
    assert data["project"]["optional-dependencies"]["tui"] == ["textual>=0.86,<9"]
    assert data["project"]["dependencies"] == [
        "mitos @ git+https://github.com/BuboTheWise/Mitos.git@v0.1.0",
    ]
    assert data["project"]["optional-dependencies"]["dev"] == ["pytest>=8.0"]


def test_snapshot_without_textual(tmp_path: Path, capsys, monkeypatch) -> None:
    shots = _board(tmp_path)
    monkeypatch.setitem(sys.modules, "textual", None)
    code = main(["tui", str(shots), "--out-dir", str(tmp_path / "renders"), "--snapshot", "--quality", "fast"])
    captured = capsys.readouterr()
    assert code == 0, captured.err
    state = json.loads(captured.out)
    assert state["schema"] == "ui-state/1"
    assert state["options"]["quality"] == "fast"


def test_invalid_input_and_non_terminal(tmp_path: Path, capsys) -> None:
    code = main(["tui", str(tmp_path / "missing.json"), "--snapshot"])
    captured = capsys.readouterr()
    assert code == 2
    assert captured.err.startswith("opsis tui:")
    shots = _board(tmp_path)
    code = main(["tui", str(shots), "--out-dir", str(tmp_path / "renders")])
    captured = capsys.readouterr()
    assert code == 2
    assert "interactive terminal" in captured.err


def test_missing_textual_message(tmp_path: Path, capsys, monkeypatch) -> None:
    shots = _board(tmp_path)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "textual" or name.startswith("textual."):
            raise ImportError("missing")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    code = main(["tui", str(shots)])
    captured = capsys.readouterr()
    assert code == 2
    assert captured.err.strip() == (
        'opsis tui requires the optional Textual dependency. Install it from the Opsis checkout with: python -m pip install -e ".[tui]"'
    )


def test_handler_launches_dashboard(tmp_path: Path, monkeypatch) -> None:
    shots = _board(tmp_path)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    seen = {}

    def fake_run(config):
        seen.update(config)
        return 0

    monkeypatch.setattr("opsis.tui.run_app", fake_run)
    code = main(["tui", str(shots), "--out-dir", str(tmp_path / "renders"), "--backend", "mock"])
    assert code == 0
    assert seen["backend"] == "mock"
    assert Path(seen["input"]).is_absolute()
