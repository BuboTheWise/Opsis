#!/usr/bin/env python3
"""Run the prop pilot measurement. Does not invent scores.

The runner renders keyframes for a baseline arm and a new prop arm, then
measures each keyframe with prop QA. A missing render or unavailable prop QA
leaves the verdict incomplete. It never fills in a pass.
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any


def _run(cmd: list[str], cwd: Path) -> int:
    print("+", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, cwd=str(cwd), check=False)
    return int(proc.returncode)


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _shot_id(value: str) -> str:
    return value if value.startswith("shot-") else f"shot-{value}"


def _bible(board: dict[str, Any], story_dir: Path) -> tuple[dict[str, Any], Path | None]:
    from opsis.continuity import load_props_bible, props_bible_path
    from opsis.schema import load_props_bible_doc

    raw = load_props_bible(board, story_dir)
    path = props_bible_path(board, story_dir)
    if not raw:
        return {"props": {}}, path
    bible, _warnings = load_props_bible_doc(raw)
    return bible, path


def _ref_path(prop: dict[str, Any], bible_file: Path | None, state_name: str | None) -> Path | None:
    from opsis.continuity import _active_prop_state, _prop_reference_path

    if bible_file is None:
        return None
    _name, state = _active_prop_state(prop, state_name)
    rel = _prop_reference_path(prop, state)
    if not rel:
        return None
    path = Path(rel)
    resolved = path if path.is_absolute() else bible_file.parent / path
    return resolved if resolved.is_file() else None


def _baseline_board(board: dict[str, Any], bible: dict[str, Any], bible_file: Path | None, story_dir: Path) -> dict[str, Any]:
    copied = json.loads(json.dumps(board))
    props_map = bible.get("props") if isinstance(bible.get("props"), dict) else {}
    for shot in copied.get("shots") or []:
        if not isinstance(shot, dict):
            continue
        images: list[str] = []
        existing = shot.get("prop_images")
        if isinstance(existing, str):
            images.append(existing)
        elif isinstance(existing, list):
            images.extend(str(item) for item in existing)
        for item in shot.get("props") or []:
            if not isinstance(item, dict):
                continue
            prop = props_map.get(str(item.get("id") or ""))
            if not isinstance(prop, dict):
                continue
            ref = _ref_path(prop, bible_file, item.get("state") if isinstance(item.get("state"), str) else None)
            if ref is None:
                continue
            try:
                images.append(ref.resolve().relative_to(story_dir.resolve()).as_posix())
            except ValueError:
                images.append(str(ref))
        shot.pop("props", None)
        if images:
            shot["prop_images"] = images
    return copied


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def format_verdict_table(report: dict[str, Any]) -> str:
    lines = [
        f"Prop pilot verdict: {report.get('verdict')}",
        "shot  arm  seed  detected  similarity  scale",
    ]
    for row in report.get("rows") or []:
        lines.append(
            f"{row.get('shot')}  {row.get('arm')}  {row.get('seed')}  "
            f"{row.get('detected')}  {row.get('similarity')}  {row.get('scale_ratio')}"
        )
    report_path = report.get("report_path")
    if report_path:
        lines.append(f"report: {report_path}")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Measure baseline versus new prop keyframes")
    parser.add_argument("storyboard")
    parser.add_argument("--shots", required=True, help="Three shot ids, for example 001,002,003")
    parser.add_argument("--seeds", default="11,22,33")
    parser.add_argument("--out-dir", default="prop-pilot")
    parser.add_argument("--backend", default="wangp-cli")
    args = parser.parse_args()

    storyboard = Path(args.storyboard).expanduser().resolve()
    story_dir = storyboard.parent
    shots = [_shot_id(item.strip()) for item in args.shots.split(",") if item.strip()]
    seeds = [int(item.strip()) for item in args.seeds.split(",") if item.strip()]
    if len(shots) != 3 or len(seeds) != 3:
        print("pilot needs exactly three shot ids and three seeds", file=sys.stderr)
        return 2

    out_root = Path(args.out_dir)
    if not out_root.is_absolute():
        out_root = story_dir / out_root
    out_root.mkdir(parents=True, exist_ok=True)
    board = _load(storyboard)
    bible, bible_file = _bible(board, story_dir)
    rows: list[dict[str, Any]] = []
    incomplete: list[str] = []
    checkpoint_path = out_root / "checkpoint.json"
    checkpoint: dict[str, Any] = {"attempts": {}}
    if checkpoint_path.is_file():
        try:
            loaded = _load(checkpoint_path)
            if isinstance(loaded.get("attempts"), dict):
                checkpoint = loaded
        except (OSError, ValueError):
            checkpoint = {"attempts": {}}

    from opsis.prop_qa import check_prop

    for arm, extra in (("baseline", ["--no-prop-qa"]), ("new", ["--prop-qa"])):
        arm_board = _baseline_board(board, bible, bible_file, story_dir) if arm == "baseline" else json.loads(json.dumps(board))
        for seed in seeds:
            arm_dir = out_root / arm / f"seed-{seed}"
            arm_dir.mkdir(parents=True, exist_ok=True)
            missing_shots = [
                sid for sid in shots
                if not (arm_dir / "keyframes" / f"{sid}.png").is_file()
            ]
            if missing_shots:
                seeded = json.loads(json.dumps(arm_board))
                for shot in seeded.get("shots") or []:
                    if str(shot.get("id") or "") in shots:
                        shot["seed"] = seed
                seeded_path = story_dir / f".prop-pilot-{arm}-{seed}.json"
                seeded_path.write_text(json.dumps(seeded, indent=2) + "\n", encoding="utf-8")
                try:
                    code = _run(
                        [
                            sys.executable, "-m", "opsis.cli", "keyframes", str(seeded_path),
                            "--out-dir", str(arm_dir / "keyframes"),
                            "--backend", args.backend,
                            "--shots", ",".join(missing_shots),
                            "--overwrite",
                            *extra,
                        ],
                        story_dir,
                    )
                finally:
                    seeded_path.unlink(missing_ok=True)
                if code != 0:
                    incomplete.append(f"{arm} seed {seed} keyframes exited {code}")
            props_map = bible.get("props") if isinstance(bible.get("props"), dict) else {}
            source_shots = {str(shot.get("id")): shot for shot in board.get("shots") or [] if isinstance(shot, dict)}
            for sid in shots:
                image = arm_dir / "keyframes" / f"{sid}.png"
                shot = source_shots.get(sid) or {}
                declared = shot.get("props") if isinstance(shot.get("props"), list) else []
                if not image.is_file():
                    incomplete.append(f"{arm} {sid} seed {seed} keyframe missing")
                    rows.append({
                        "shot": sid, "arm": arm, "seed": seed,
                        "detected": None, "similarity": None, "scale_ratio": None,
                        "review_notes": "keyframe missing",
                    })
                    continue
                if not declared:
                    incomplete.append(f"{sid} declares no props to measure")
                    continue
                for item in declared:
                    if not isinstance(item, dict):
                        continue
                    prop_id = str(item.get("id") or "")
                    attempt_key = f"{arm}/{seed}/{sid}/{prop_id}"
                    saved = (checkpoint.get("attempts") or {}).get(attempt_key)
                    if isinstance(saved, dict):
                        rows.append(saved)
                        if saved.get("reason") == "PROP_QA_UNAVAILABLE" or saved.get("detected") is None:
                            incomplete.append(f"{arm} {sid} seed {seed} prop QA unavailable")
                        continue
                    prop = dict(props_map.get(prop_id) or {})
                    prop["id"] = prop_id
                    ref = _ref_path(prop, bible_file, item.get("state") if isinstance(item.get("state"), str) else None)
                    if ref is None:
                        incomplete.append(f"{sid} prop {prop_id} reference missing")
                        continue
                    result = check_prop(
                        image,
                        prop,
                        ref,
                        state=item.get("state") if isinstance(item.get("state"), str) else None,
                    )
                    scale = result.get("scale") if isinstance(result.get("scale"), dict) else {}
                    skipped = result.get("status") == "skipped" or result.get("reason") == "PROP_QA_UNAVAILABLE"
                    if skipped:
                        incomplete.append(f"{arm} {sid} seed {seed} prop QA unavailable")
                    row = {
                        "shot": sid,
                        "arm": arm,
                        "seed": seed,
                        "prop_id": prop_id,
                        "detected": None if skipped else result.get("reason") != "PROP_MISSING",
                        "similarity": result.get("similarity"),
                        "scale_ratio": scale.get("measured_ratio"),
                        "expected_ratio": scale.get("expected_ratio"),
                        "scale_status": scale.get("scale_status"),
                        "reason": result.get("reason"),
                        "review_notes": "",
                    }
                    rows.append(row)
                    checkpoint.setdefault("attempts", {})[attempt_key] = row
                    _atomic_json(checkpoint_path, checkpoint)

    new_sims = [float(row["similarity"]) for row in rows if row["arm"] == "new" and isinstance(row.get("similarity"), (int, float))]
    base_sims = [float(row["similarity"]) for row in rows if row["arm"] == "baseline" and isinstance(row.get("similarity"), (int, float))]
    verdict = "incomplete"
    criteria: dict[str, Any] = {
        "hero_detected_3_of_3": None,
        "median_similarity": None,
        "scale_within_35_percent": None,
        "human_review": "not scored; review prop-review.png by eye",
    }
    if new_sims and base_sims and not incomplete:
        new_median = statistics.median(new_sims)
        base_median = statistics.median(base_sims)
        criteria["median_similarity"] = {
            "new": new_median,
            "baseline": base_median,
            "pass": new_median >= 0.60 and (new_median - base_median) >= 0.10,
        }
        detected_ok = all(row.get("detected") is True for row in rows if row["arm"] == "new")
        criteria["hero_detected_3_of_3"] = detected_ok
        scale_rows = [
            row for row in rows
            if row["arm"] == "new"
            and isinstance(row.get("scale_ratio"), (int, float))
            and isinstance(row.get("expected_ratio"), (int, float))
            and float(row["expected_ratio"]) > 0
        ]
        if scale_rows:
            criteria["scale_within_35_percent"] = all(
                abs(float(row["scale_ratio"]) - float(row["expected_ratio"])) <= 0.35 * float(row["expected_ratio"])
                for row in scale_rows
            )
        scale_ok = criteria["scale_within_35_percent"] is not False
        verdict = "pass" if detected_ok and criteria["median_similarity"]["pass"] and scale_ok else "fail"

    report = {
        "storyboard": str(storyboard),
        "shots": shots,
        "seeds": seeds,
        "rows": rows,
        "criteria": criteria,
        "incomplete": incomplete,
        "verdict": verdict,
    }
    report_path = out_root / "prop-pilot-report.json"
    report["report_path"] = str(report_path)
    _atomic_json(report_path, report)
    table_path = out_root / "prop-pilot-report.txt"
    table_path.write_text(format_verdict_table(report) + "\n", encoding="utf-8")
    print(report_path)
    print(format_verdict_table(report))
    return 0 if verdict == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
