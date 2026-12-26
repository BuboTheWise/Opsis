"""Storyboard generation."""

from __future__ import annotations

import json
from pathlib import Path

from opsis.schema import validate_storyboard
from opsis.storyboard import build_storyboard, split_shots


def test_split_shots_stays_in_range() -> None:
    shots = split_shots(32.0)
    assert shots[0][0] == 0.0
    assert abs(shots[-1][1] - 32.0) < 1e-6
    for start, end in shots:
        dur = end - start
        assert 5.0 - 1e-6 <= dur <= 8.0 + 1e-6
    for i in range(1, len(shots)):
        assert abs(shots[i][0] - shots[i - 1][1]) < 1e-6


def test_storyboard_from_melos_manifest(tmp_path: Path) -> None:
    manifest = {
        "schema": "melos-provenance/1",
        "duration_s": 26.0,
        "bpm": 120,
        "beat_grid": {"beats_s": [round(i * 0.5, 3) for i in range(60)]},
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    lyrics = tmp_path / "lyrics.txt"
    lyrics.write_text("[00:00] opening line\n[00:12] [close-up] hold the note\n", encoding="utf-8")
    board = build_storyboard(melos_manifest=path, lyrics=lyrics, profile="24gb-3090", seed=1000)
    validate_storyboard(board)
    assert board["schema"] == "opsis-storyboard/1"
    assert board["duration_s"] == 26.0
    assert board["fps"] == 24
    assert len(board["shots"]) >= 3
    assert any(shot["lip_sync"] for shot in board["shots"])
    assert all(shot["seed"] == 1000 + shot["index"] * 17 for shot in board["shots"])
    again = build_storyboard(melos_manifest=path, lyrics=lyrics, profile="24gb-3090", seed=1000)
    assert again["shots"] == board["shots"]
