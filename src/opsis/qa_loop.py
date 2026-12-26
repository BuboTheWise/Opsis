"""Closed-loop per-shot render, QA, and retry."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

from opsis.assemble import assemble_video
from opsis.backends import VideoBackend, get_backend
from opsis.provenance import build_manifest, safe_relpath, sha256_file, write_manifest
from opsis.qa import evaluate_shot
from opsis.schema import load_json, validate_storyboard
from opsis.vram import vram_handoff

EXIT_QA_FAILED = 3


def _adjust_failed_shot(shot: dict[str, Any], attempt: int, codes: list[str]) -> dict[str, Any]:
    updated = copy.deepcopy(shot)
    updated["seed"] = int(shot.get("seed") or 0) + 9973 * attempt
    motion = str(updated.get("motion_prompt") or "")
    if "FROZEN_CLIP" in codes and "clear subject motion" not in motion:
        motion = (motion + " Clear subject motion and a slow camera move.").strip()
    if "BLACK_FRAMES" in codes and "visible lighting" not in motion:
        motion = (motion + " Visible lighting, readable subject.").strip()
    if "FLICKER_SPIKE" in codes:
        updated["guidance_scale"] = max(1.0, float(updated.get("guidance_scale") or 5.0) - 0.5)
        if "steady lighting" not in motion:
            motion = (motion + " Steady lighting.").strip()
    updated["motion_prompt"] = motion
    return updated


def produce(
    storyboard_path: str | Path,
    out_dir: str | Path,
    *,
    backend_name: str = "mock",
    backend: VideoBackend | None = None,
    max_attempts: int = 3,
    allow_best_effort: bool = False,
    audio: str | Path | None = None,
    unload_ollama: bool = True,
    ollama_url: str | None = None,
    restore_ollama: bool = True,
    assemble: bool = True,
) -> tuple[dict[str, Any], int]:
    board_path = Path(storyboard_path)
    board = validate_storyboard(load_json(board_path))
    out = Path(out_dir)
    shots_dir = out / "shots"
    shots_dir.mkdir(parents=True, exist_ok=True)
    engine = backend or get_backend(backend_name)

    attempts: list[dict[str, Any]] = []
    chosen: dict[str, Path] = {}
    failed_shots: list[str] = []
    next_actions: list[str] = []

    with vram_handoff(enabled=unload_ollama, base_url=ollama_url, restore=restore_ollama) as vram_report:
        for original in board["shots"]:
            shot = copy.deepcopy(original)
            passed_path: Path | None = None
            best_path: Path | None = None
            for attempt in range(1, max_attempts + 1):
                clip = shots_dir / f"{shot['id']}-a{attempt}.mp4"
                rendered = engine.render_shot(shot, clip, attempt, board)
                if not rendered.ok or not clip.exists():
                    qa = {
                        "ok": False,
                        "failure_codes": ["INVALID_VIDEO"],
                        "hints": ["The renderer did not write a clip. Render this shot again."],
                    }
                else:
                    qa = evaluate_shot(
                        clip,
                        expected_duration_s=float(shot["duration_s"]),
                        expected_width=int(board["width"]),
                        expected_height=int(board["height"]),
                        expected_fps=float(board["fps"]),
                    )
                record = {
                    "shot_id": shot["id"],
                    "attempt": attempt,
                    "seed": int(shot.get("seed") or 0),
                    "status": "passed" if qa.get("ok") else "failed",
                    "failure_codes": list(qa.get("failure_codes") or []),
                    "hints": list(qa.get("hints") or []),
                    "motion_prompt": shot.get("motion_prompt"),
                    "guidance_scale": shot.get("guidance_scale"),
                    "output": safe_relpath(clip, out) if clip.exists() else None,
                    "sha256": sha256_file(clip) if clip.exists() else None,
                    "backend_detail": rendered.detail,
                }
                attempts.append(record)
                if clip.exists():
                    best_path = clip
                if qa.get("ok"):
                    passed_path = clip
                    break
                shot = _adjust_failed_shot(shot, attempt, list(qa.get("failure_codes") or []))

            if passed_path is not None:
                chosen[original["id"]] = passed_path
            else:
                failed_shots.append(original["id"])
                if allow_best_effort and best_path is not None:
                    chosen[original["id"]] = best_path
                next_actions.append(
                    f"Shot {original['id']} failed QA after {max_attempts} attempts. "
                    "Revise its keyframe or motion prompt, then rerun opsis produce."
                )

    shipped = False
    status = "passed"
    exit_code = 0
    final_path = out / "final.mp4"
    outputs: dict[str, dict[str, Any]] = {}

    if failed_shots and not allow_best_effort:
        status = "failed"
        exit_code = EXIT_QA_FAILED
        next_actions.append("Do not assemble or ship. Fix the failed shots and rerun opsis produce.")
    elif failed_shots and allow_best_effort:
        status = "best_effort"
        next_actions.append("Best-effort assembly includes shots that never passed QA. Review before publishing.")
    if (not failed_shots or allow_best_effort) and assemble and len(chosen) == len(board["shots"]):
        assembled = assemble_video(
            board,
            chosen,
            final_path,
            audio=audio,
            work_dir=out / ".assemble",
            attempts=attempts,
            manifest_path=out / "manifest.json",
            backend=engine.name,
            status=status,
        )
        shipped = status == "passed" or (status == "best_effort")
        outputs = assembled.get("outputs") or {}
    elif not failed_shots:
        status = "passed"

    manifest = build_manifest(
        status=status,
        shipped=shipped and not (failed_shots and not allow_best_effort),
        attempts=attempts,
        outputs=outputs,
        next_actions=next_actions,
        backend=engine.name,
        profile=board.get("profile"),
        extra={
            "failed_shots": failed_shots,
            "max_attempts": max_attempts,
            "allow_best_effort": allow_best_effort,
            "vram": {
                "unloaded": list(vram_report.get("unloaded") or []),
                "reachable": vram_report.get("reachable"),
                "skipped": bool(vram_report.get("skipped")),
            },
        },
    )
    if failed_shots and not allow_best_effort:
        manifest["shipped"] = False
    write_manifest(manifest, out / "manifest.json")
    return manifest, exit_code
