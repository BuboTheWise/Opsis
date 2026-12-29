"""Lint advisories for unreliable hero-prop actions."""

from __future__ import annotations

import json
from pathlib import Path

from opsis.cli import main
from opsis.continuity import prop_limit_advisories

PNG = bytes.fromhex(
    "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
    "0000000d4944415478da63fcffff3f0300050001a5f645400000000049454e44ae426082"
)

CASES = {
    "#22": "the lead swings the lantern",
    "#23": "the lantern is hidden behind the bench",
    "N1": "the lantern spins so the engraving is visible",
    "N2": "the lead cuts the cord with the lantern",
    "N3": "the lead hands the lantern to the other person",
}


def _write(tmp_path: Path, prompt: str, *, role: str | None, props: bool = True) -> Path:
    story = tmp_path / "story"
    refs = story / "props" / "references"
    refs.mkdir(parents=True)
    (refs / "lantern.png").write_bytes(PNG)
    (story / "keyframes").mkdir()
    (story / "keyframes" / "shot-001.png").write_bytes(PNG)
    (story / "props" / "props.json").write_text(json.dumps({
        "schema": "opsis-props/2",
        "props": {
            "lantern": {
                "name": "lantern",
                "tier": "hero" if role == "hero" else "supporting",
                "canonical_refs": ["references/lantern.png"],
            }
        },
    }), encoding="utf-8")
    shot = {
        "id": "shot-001",
        "start_s": 0.0,
        "end_s": 5.0,
        "duration_s": 5.0,
        "seed": 1,
        "mode": "i2v",
        "keyframe_prompt": prompt,
        "motion_prompt": prompt,
    }
    if props:
        item = {"id": "lantern"}
        if role:
            item["role"] = role
        shot["props"] = [item]
    board = {
        "schema": "opsis-storyboard/1",
        "duration_s": 5.0,
        "fps": 24,
        "width": 160,
        "height": 96,
        "props_bible": "props/props.json",
        "shots": [shot],
    }
    path = story / "shots.json"
    path.write_text(json.dumps(board), encoding="utf-8")
    return path


def test_each_row_advises_hero_prop(tmp_path: Path) -> None:
    for row, prompt in CASES.items():
        path = _write(tmp_path / row.replace("#", "r"), prompt, role="hero")
        board = json.loads(path.read_text())
        advisories = prop_limit_advisories(board, storyboard_dir=path.parent)
        joined = "\n".join(advisories)
        assert f"row {row}" in joined
        assert "Suggested workaround:" in joined
        assert main(["lint", str(path)]) == 0


def test_non_hero_and_propless_shots_are_silent(tmp_path: Path) -> None:
    path = _write(tmp_path / "support", CASES["N2"], role="supporting")
    board = json.loads(path.read_text())
    assert prop_limit_advisories(board, storyboard_dir=path.parent) == []
    path = _write(tmp_path / "none", CASES["N2"], role=None, props=False)
    board = json.loads(path.read_text())
    assert prop_limit_advisories(board, storyboard_dir=path.parent) == []


def test_worn_sheath_and_figurative_cutting_are_not_n2(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "worn",
        "a cross-draw sheath worn on the belt, cutting through the darkness",
        role="hero",
    )
    board = json.loads(path.read_text())
    board["shots"][0]["props"][0]["state"] = "worn"
    path.write_text(json.dumps(board), encoding="utf-8")
    advisories = prop_limit_advisories(board, storyboard_dir=path.parent)
    assert not any("row N2" in item for item in advisories)

    path = _write(tmp_path / "resting", "the lantern rests on the bench, cutting through the darkness", role="hero")
    board = json.loads(path.read_text())
    board["shots"][0]["props"][0]["state"] = "resting"
    path.write_text(json.dumps(board), encoding="utf-8")
    advisories = prop_limit_advisories(board, storyboard_dir=path.parent)
    assert not any("row N2" in item for item in advisories)


def test_worn_prop_still_flags_explicit_manipulation(tmp_path: Path) -> None:
    path = _write(tmp_path / "draw", "the lead unsheathes the lantern", role="hero")
    board = json.loads(path.read_text())
    board["shots"][0]["props"][0]["state"] = "worn"
    path.write_text(json.dumps(board), encoding="utf-8")
    advisories = prop_limit_advisories(board, storyboard_dir=path.parent)
    assert any("row N2" in item for item in advisories)


def test_existing_lint_error_still_exits_one(tmp_path: Path) -> None:
    path = _write(tmp_path / "sing", "the lead sings while holding the lantern", role="hero")
    assert main(["lint", str(path)]) == 1
