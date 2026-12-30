import json
from pathlib import Path

from mitos.testing import check_app

from opsis.cli import main
from opsis.mitos_guide import OpsisGuide


def _board(tmp_path: Path) -> Path:
    path = tmp_path / "shots.json"
    path.write_text(
        json.dumps(
            {
                "schema": "opsis-storyboard/1",
                "duration_s": 2.0,
                "fps": 24,
                "width": 832,
                "height": 480,
                "profile": "24gb-3090",
                "shots": [{"id": "shot-001", "start_s": 0.0, "end_s": 2.0, "duration_s": 2.0, "seed": 1, "mode": "i2v"}],
            }
        ),
        encoding="utf-8",
    )
    return path


def test_opsis_guide_conforms(tmp_path: Path) -> None:
    board = _board(tmp_path)
    app = OpsisGuide({"input": str(board), "out_dir": str(tmp_path / "renders")})
    report = check_app(app)
    assert report["ok"] is True
    assert report["tool"] == "opsis"
    assert report["active_step"] == "keyframes"


def test_opsis_next_json(tmp_path: Path, capsys) -> None:
    board = _board(tmp_path)
    code = main(["next", str(board), "--out-dir", str(tmp_path / "renders"), "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert code == 0
    assert payload["schema"] == "mitos-next/1"
    assert payload["tool"] == "opsis"
