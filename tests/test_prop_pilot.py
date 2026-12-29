"""Prop pilot runner records incomplete results instead of inventing a pass."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

PNG = bytes.fromhex(
    "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
    "0000000d4944415478da63fcffff3f0300050001a5f645400000000049454e44ae426082"
)


def test_pilot_runner_does_not_invent_a_pass(tmp_path: Path) -> None:
    story = tmp_path / "story"
    refs = story / "props" / "references"
    refs.mkdir(parents=True)
    (refs / "lantern.png").write_bytes(PNG)
    (story / "props" / "props.json").write_text(json.dumps({
        "schema": "opsis-props/2",
        "props": {
            "lantern": {
                "name": "lantern",
                "tier": "hero",
                "canonical_refs": ["references/lantern.png"],
            }
        },
    }), encoding="utf-8")
    shots = []
    for index, sid in enumerate(("shot-001", "shot-002", "shot-003")):
        shots.append({
            "id": sid,
            "start_s": float(index),
            "end_s": float(index + 1),
            "duration_s": 1.0,
            "seed": 1,
            "mode": "i2v",
            "keyframe_prompt": "a lantern on the table",
            "motion_prompt": "slow camera move",
            "props": [{"id": "lantern", "role": "hero"}],
        })
    board = {
        "schema": "opsis-storyboard/1",
        "duration_s": 3.0,
        "fps": 24,
        "width": 64,
        "height": 64,
        "props_bible": "props/props.json",
        "shots": shots,
    }
    (story / "shots.json").write_text(json.dumps(board), encoding="utf-8")
    script = Path(__file__).resolve().parents[1] / "scripts" / "prop_pilot.py"
    proc = subprocess.run(
        [
            sys.executable, str(script), str(story / "shots.json"),
            "--shots", "001,002,003",
            "--seeds", "11,22,33",
            "--out-dir", str(tmp_path / "pilot"),
            "--backend", "mock",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    report = json.loads((tmp_path / "pilot" / "prop-pilot-report.json").read_text(encoding="utf-8"))
    assert report["verdict"] == "incomplete"
    assert report["incomplete"]
    assert proc.returncode != 0
    assert len(report["rows"]) == 18
    checkpoint = json.loads((tmp_path / "pilot" / "checkpoint.json").read_text(encoding="utf-8"))
    assert checkpoint["attempts"]
    again = subprocess.run(
        [
            sys.executable, str(script), str(story / "shots.json"),
            "--shots", "001,002,003",
            "--seeds", "11,22,33",
            "--out-dir", str(tmp_path / "pilot"),
            "--backend", "mock",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    resumed = json.loads((tmp_path / "pilot" / "prop-pilot-report.json").read_text(encoding="utf-8"))
    assert resumed["verdict"] == "incomplete"
    assert again.returncode != 0
