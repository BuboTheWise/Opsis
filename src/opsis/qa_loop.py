"""Closed-loop per-shot render, QA, and retry."""

from __future__ import annotations

import copy
import os
import sys
import time
from pathlib import Path
from typing import Any

from opsis.assemble import assemble_video, slice_preview_audio
from opsis.backends import VideoBackend, WanGPCliBackend, get_backend, normalize_quality, unknown_wangp_model, wangp_qa_expectations
from opsis.hardware import HardwareError, apply_device_env, resolve_selection
from opsis.vram import unload_ollama_models
from opsis.provenance import build_manifest, safe_relpath, sha256_file, write_manifest
from opsis.qa import evaluate_shot
from opsis.provenance import utc_now
from opsis.schema import load_json, validate_storyboard
from opsis.vram import vram_handoff

EXIT_QA_FAILED = 3

class ShotSelectionError(ValueError):
    """Raised when --test or --shots cannot be applied."""


def _normalize_shot_token(token: str) -> str:
    return token.strip()


def resolve_shot_id(token: str, shots: list[dict[str, Any]]) -> str | None:
    wanted = _normalize_shot_token(token)
    if not wanted:
        return None
    ids = [str(shot["id"]) for shot in shots]
    if wanted in ids:
        return wanted
    prefixed = wanted if wanted.startswith("shot-") else f"shot-{wanted}"
    if prefixed in ids:
        return prefixed
    # Accept a bare numeric suffix such as 1 for shot-001.
    if wanted.isdigit():
        numeric = [sid for sid in ids if sid.rsplit("-", 1)[-1].isdigit() and int(sid.rsplit("-", 1)[-1]) == int(wanted)]
        if len(numeric) == 1:
            return numeric[0]
    suffix = [sid for sid in ids if sid.endswith(wanted) or sid.endswith("-" + wanted)]
    if len(suffix) == 1:
        return suffix[0]
    return None


def select_preview_shots(
    board: dict[str, Any],
    *,
    test_count: int | None = None,
    shot_ids: str | list[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    shots = list(board["shots"])
    if test_count is not None and shot_ids:
        raise ShotSelectionError("--test and --shots cannot be used together")
    if test_count is None and not shot_ids:
        return shots, None
    if test_count is not None:
        if int(test_count) <= 0:
            raise ShotSelectionError("--test must be a positive integer")
        chosen = shots[: int(test_count)]
        return chosen, {
            "mode": "test",
            "requested": int(test_count),
            "shot_ids": [shot["id"] for shot in chosen],
        }
    if isinstance(shot_ids, str):
        tokens = [part.strip() for part in shot_ids.split(",") if part.strip()]
    else:
        tokens = [str(part).strip() for part in (shot_ids or []) if str(part).strip()]
    if not tokens:
        raise ShotSelectionError("--shots needs at least one shot id")
    resolved: list[str] = []
    unknown: list[str] = []
    for token in tokens:
        match = resolve_shot_id(token, shots)
        if match is None:
            unknown.append(token)
        elif match not in resolved:
            resolved.append(match)
    if unknown:
        known = ", ".join(str(shot["id"]) for shot in shots)
        raise ShotSelectionError("unknown shot id: " + ", ".join(unknown) + ". Known shot ids: " + known)
    chosen = [shot for shot in shots if shot["id"] in set(resolved)]
    return chosen, {
        "mode": "shots",
        "requested": tokens,
        "shot_ids": [shot["id"] for shot in chosen],
    }




def _contains_phrase(text: str, phrase: str) -> bool:
    """Case-insensitive phrase check so a retry hint is never stacked twice."""
    return phrase.strip().lower() in (text or "").lower()


def _append_hint_once(text: str, phrase: str) -> str:
    if _contains_phrase(text, phrase):
        return text
    return (text.rstrip() + " " + phrase).strip()


def _adjust_failed_shot(shot: dict[str, Any], attempt: int, codes: list[str]) -> dict[str, Any]:
    updated = copy.deepcopy(shot)
    updated["seed"] = int(shot.get("seed") or 0) + 9973 * attempt
    motion = str(updated.get("motion_prompt") or "")
    before = motion
    added_phrases: list[str] = []
    if "FROZEN_CLIP" in codes:
        phrase = "Clear subject motion and a slow camera move."
        if not _contains_phrase(motion, "clear subject motion") and not _contains_phrase(motion, phrase):
            motion = _append_hint_once(motion, phrase)
            added_phrases.append(phrase)
    if "BLACK_FRAMES" in codes:
        phrase = "Visible lighting, readable subject."
        if not _contains_phrase(motion, "visible lighting") and not _contains_phrase(motion, phrase):
            motion = _append_hint_once(motion, phrase)
            added_phrases.append(phrase)
    if "FLICKER_SPIKE" in codes:
        updated["guidance_scale"] = max(1.0, float(updated.get("guidance_scale") or 5.0) - 0.5)
        phrase = "Steady lighting."
        if not _contains_phrase(motion, "steady lighting"):
            motion = _append_hint_once(motion, phrase)
            added_phrases.append(phrase)
    if "composed_prompt" in updated and motion != before:
        composed = str(updated["composed_prompt"])
        for phrase in added_phrases:
            composed = _append_hint_once(composed, phrase)
        updated["composed_prompt"] = composed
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
    profile: str | None = None,
    gpu: str | int | None = None,
    test_count: int | None = None,
    shot_ids: str | list[str] | None = None,
    persona: str | None = None,
    look: str | None = None,
    burn_lyrics: bool = False,
    quality: str | None = None,
) -> tuple[dict[str, Any], int]:
    from opsis.storyboard import prepare_board

    quality = normalize_quality(quality)
    board_path = Path(storyboard_path)
    board = validate_storyboard(load_json(board_path))
    board, persona_report = prepare_board(
        board,
        storyboard_dir=board_path.resolve().parent,
        persona=persona,
        look=look,
    )
    selected_shots, preview = select_preview_shots(board, test_count=test_count, shot_ids=shot_ids)
    render_board = copy.deepcopy(board)
    render_board["shots"] = selected_shots
    out = Path(out_dir)
    shots_dir = out / "shots"
    shots_dir.mkdir(parents=True, exist_ok=True)
    try:
        selection = resolve_selection(profile=profile, gpu=gpu, use_config=True)
    except HardwareError:
        raise
    engine = backend or get_backend(backend_name, env=apply_device_env(selection))
    if isinstance(engine, WanGPCliBackend):
        engine.work_dir = out
        if engine.audio_fallback is None:
            engine.audio_fallback = audio
    attachment_log: dict[str, dict[str, Any]] = {}
    if isinstance(engine, WanGPCliBackend) and engine.env is None:
        engine.env = apply_device_env(selection)
    if isinstance(engine, WanGPCliBackend):
        engine.quality = quality
    strict_handoff = bool(selection.get("strict_ollama_handoff"))

    attempts: list[dict[str, Any]] = []
    shot_metrics: list[dict[str, Any]] = []
    metrics_snapshot: dict[str, Any] | None = None
    metrics_enabled = os.environ.get("OPSIS_METRICS", "").strip().lower() not in {"0", "off", "false"}
    if metrics_enabled:
        try:
            from opsis.metrics import hardware_snapshot

            metrics_snapshot = hardware_snapshot(selection)
        except Exception:  # noqa: BLE001 - metrics must never break a render
            metrics_snapshot = None
    chosen: dict[str, Path] = {}
    failed_shots: list[str] = []
    next_actions: list[str] = []

    with vram_handoff(enabled=unload_ollama, base_url=ollama_url, restore=restore_ollama) as vram_report:
        for original in render_board["shots"]:
            shot = copy.deepcopy(original)
            passed_path: Path | None = None
            best_path: Path | None = None
            unknown_model: str | None = None
            for attempt in range(1, max_attempts + 1):
                if strict_handoff and unload_ollama:
                    unload_ollama_models(base_url=ollama_url)
                clip = shots_dir / f"{shot['id']}-a{attempt}.mp4"
                attempt_started = time.time()
                sampler = None
                if metrics_enabled:
                    try:
                        from opsis.metrics import PeakMemorySampler

                        sampler = PeakMemorySampler()
                        sampler.__enter__()
                    except Exception:  # noqa: BLE001
                        sampler = None
                if not isinstance(engine, WanGPCliBackend):
                    from opsis.backends import attach_shot_media

                    attach_shot_media(shot, board, out, audio_fallback=audio)
                rendered = engine.render_shot(shot, clip, attempt, board)
                if shot.get("_attachment_notes"):
                    attachment_log[shot["id"]] = dict(shot["_attachment_notes"])
                if not rendered.ok:
                    unknown_model = unknown_wangp_model(rendered.detail)
                if unknown_model is not None:
                    qa = {
                        "ok": False,
                        "failure_codes": ["UNKNOWN_MODEL_TYPE"],
                        "hints": [
                            f"WanGP does not recognize model type {unknown_model}. "
                            "Fix the model mapping or install the WanGP version pinned by Opsis; retrying will not help."
                        ],
                    }
                elif not rendered.ok or not clip.exists():
                    qa = {
                        "ok": False,
                        "failure_codes": ["INVALID_VIDEO"],
                        "hints": ["The renderer did not write a clip. Render this shot again."],
                    }
                else:
                    expectations: dict[str, Any] = {
                        "expected_duration_s": float(shot["duration_s"]),
                        "expected_width": int(board["width"]),
                        "expected_height": int(board["height"]),
                        "expected_fps": float(board["fps"]),
                    }
                    if isinstance(engine, WanGPCliBackend):
                        # WanGP renders Wan 2.2 at 16 fps (and draft/fast at 832x480);
                        # assembly converts to the storyboard size and fps later.
                        expectations = wangp_qa_expectations(shot, board, quality)
                    qa = evaluate_shot(clip, shot=shot, **expectations)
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
                if metrics_enabled:
                    peak = None
                    if sampler is not None:
                        try:
                            sampler.__exit__(None, None, None)
                            peak = sampler.peak_mb
                        except Exception:  # noqa: BLE001
                            peak = None
                    entry = dict(getattr(rendered, "metrics", None) or {})
                    entry.setdefault("model", shot.get("model") or "wan2.2-i2v-a14b")
                    entry.setdefault("quality", quality if isinstance(engine, WanGPCliBackend) else None)
                    entry.setdefault("wall_s", round(time.time() - attempt_started, 1))
                    entry.update({
                        "shot_id": shot["id"],
                        "attempt": attempt,
                        "backend": engine.name,
                        "peak_vram_mb": round(peak, 1) if peak is not None else None,
                        "status": record["status"],
                        "finished_utc": utc_now(),
                    })
                    shot_metrics.append(entry)
                if clip.exists():
                    best_path = clip
                if qa.get("ok"):
                    passed_path = clip
                    break
                if unknown_model is not None:
                    print(
                        f"[opsis] {original['id']}: WanGP unknown model type {unknown_model}; not retrying",
                        file=sys.stderr,
                        flush=True,
                    )
                    break
                shot = _adjust_failed_shot(shot, attempt, list(qa.get("failure_codes") or []))

            if passed_path is not None:
                chosen[original["id"]] = passed_path
            else:
                failed_shots.append(original["id"])
                if allow_best_effort and best_path is not None:
                    chosen[original["id"]] = best_path
                if unknown_model is not None:
                    next_actions.append(
                        f"Shot {original['id']} stopped after {attempt} attempt(s): WanGP unknown model type {unknown_model}. "
                        "Fix the WanGP model mapping or install the WanGP version pinned by Opsis, then rerun opsis produce."
                    )
                else:
                    next_actions.append(
                        f"Shot {original['id']} failed QA after {max_attempts} attempts. "
                        "Revise its keyframe or motion prompt, then rerun opsis produce."
                    )

    shipped = False
    status = "passed"
    exit_code = 0
    final_path = out / "final.mp4"
    outputs: dict[str, dict[str, Any]] = {}
    lyrics_report: dict[str, Any] | None = None

    if failed_shots and not allow_best_effort:
        status = "failed"
        exit_code = EXIT_QA_FAILED
        next_actions.append("Do not assemble or ship. Fix the failed shots and rerun opsis produce.")
    elif failed_shots and allow_best_effort:
        status = "best_effort"
        next_actions.append("Best-effort assembly includes shots that never passed QA. Review before publishing.")
    if (not failed_shots or allow_best_effort) and assemble and len(chosen) == len(render_board["shots"]):
        preview_audio = audio
        if preview is not None and audio is not None:
            preview_audio = slice_preview_audio(
                audio,
                render_board["shots"],
                out / ".assemble" / "preview-audio.wav",
                storyboard_ids=[shot["id"] for shot in board["shots"]],
            )
        assembled = assemble_video(
            render_board,
            chosen,
            final_path,
            audio=preview_audio,
            work_dir=out / ".assemble",
            attempts=attempts,
            manifest_path=out / "manifest.json",
            backend=engine.name,
            status=status,
            burn_lyrics=burn_lyrics,
        )
        shipped = status == "passed" or (status == "best_effort")
        outputs = assembled.get("outputs") or {}
        lyrics_report = assembled.get("lyrics")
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
                "strict_before_each_render": strict_handoff,
            },
            "preview": preview,
            "personas": persona_report,
            "attachments": attachment_log,
            "burn_lyrics": bool(burn_lyrics),
            "quality": quality,
            "lyrics": lyrics_report or {"requested": bool(burn_lyrics), "burned": False},
            "hardware_selection": {
                "profile": selection.get("profile"),
                "gpu_index": selection.get("gpu_index"),
                "backend": selection.get("backend"),
                "device_env": selection.get("device_env") or {},
            },
        },
    )
    if failed_shots and not allow_best_effort:
        manifest["shipped"] = False
    if metrics_enabled and metrics_snapshot is not None:
        try:
            from opsis.metrics import METRICS_SCHEMA, write_local_metrics

            local = {
                "schema": METRICS_SCHEMA,
                "created_utc": utc_now(),
                "backend": engine.name,
                "quality": quality,
                "hardware": metrics_snapshot["hardware"],
                "software": metrics_snapshot["software"],
                "shots": shot_metrics,
            }
            write_local_metrics(out, local)
            manifest["metrics"] = {
                "file": "metrics.json",
                "shots": [
                    {k: e.get(k) for k in ("shot_id", "attempt", "status", "sec_per_it", "wall_s", "peak_vram_mb")}
                    for e in shot_metrics
                ],
                "record_hint": "Record these numbers for the hardware scorecard: opsis score record <renders-dir>",
            }
        except Exception:  # noqa: BLE001
            pass
    write_manifest(manifest, out / "manifest.json")
    return manifest, exit_code
