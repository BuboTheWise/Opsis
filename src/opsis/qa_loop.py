"""Closed-loop per-shot render, QA, and retry."""

from __future__ import annotations

import copy
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

from opsis.assemble import assemble_video, slice_preview_audio
from opsis.backends import VideoBackend, WanGPCliBackend, get_backend, normalize_quality, unknown_wangp_model, wangp_qa_expectations
from opsis.hardware import HardwareError, apply_device_env, resolve_selection
from opsis.vram import unload_ollama_models
from opsis.provenance import build_manifest, redact_text, safe_relpath, sha256_file, write_manifest
from opsis.progress import batch_progress
from opsis.qa import collect_qa_stats, evaluate_shot, format_qa_failures
from opsis.provenance import utc_now
from opsis.schema import load_json, validate_storyboard
from opsis.vram import vram_handoff

EXIT_QA_FAILED = 3

class ShotSelectionError(ValueError):
    """Raised when --test or --shots cannot be applied."""


class MissingKeyframeError(ValueError):
    """Raised when i2v shots have no start keyframe and fallback is not allowed."""

    def __init__(self, payload: dict[str, Any]) -> None:
        self.payload = payload
        super().__init__(str(payload.get("error") or "missing keyframes"))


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
        from opsis.scenes import expand_shot_ids

        expanded = expand_shot_ids(board, [str(shot["id"]) for shot in chosen])
        chosen = [shot for shot in shots if str(shot["id"]) in set(expanded)]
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
    from opsis.scenes import expand_shot_ids

    resolved = expand_shot_ids(board, resolved)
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


def _pilot_report(
    scene_state: dict[str, Any],
    attempts: list[dict[str, Any]],
    board: dict[str, Any],
    quality: str,
    backend_name: str,
) -> dict[str, Any]:
    from opsis.scenes import group_scenes, plan_scene_segments

    walls = [
        float(a["wall_s"])
        for a in attempts
        if isinstance(a, dict) and isinstance(a.get("wall_s"), (int, float)) and a.get("segment") != "joined"
    ]
    scene_id = next(iter(scene_state), None)
    rec = scene_state.get(scene_id) if scene_id else None
    units = 0
    for scene in group_scenes(board):
        units += max(1, len(plan_scene_segments(scene, quality=quality, backend=backend_name, board=board)))
    done = 0
    if isinstance(rec, dict):
        done = sum(1 for seg in (rec.get("segments") or []) if isinstance(seg, dict) and seg.get("status") == "passed")
    mean = (sum(walls) / len(walls)) if walls else None
    projected = round(mean * units, 1) if mean is not None else None
    qa_rows = []
    for a in attempts:
        if not isinstance(a, dict) or a.get("segment") == "joined":
            continue
        qa_rows.append({
            "segment": a.get("segment"),
            "attempt": a.get("attempt"),
            "status": a.get("status"),
            "failure_codes": a.get("failure_codes") or [],
            "qa_stats": a.get("qa_stats") or {},
            "wall_s": a.get("wall_s"),
            "model": a.get("model"),
        })
    return {
        "scene_id": scene_id,
        "status": (rec or {}).get("status") if isinstance(rec, dict) else None,
        "segments": qa_rows,
        "wall_s": round(sum(walls), 1) if walls else None,
        "mean_segment_wall_s": None if mean is None else round(mean, 1),
        "planned_units": units,
        "projected_full_run_s": projected,
    }


def format_pilot_report(report: dict[str, Any]) -> str:
    lines = [
        f"[opsis] pilot scene {report.get('scene_id')}: {report.get('status')}",
        f"[opsis] pilot wall {report.get('wall_s')} s; projected full run {report.get('projected_full_run_s')} s",
    ]
    for row in report.get("segments") or []:
        stats = row.get("qa_stats") or {}
        lines.append(
            f"[opsis]   seg {row.get('segment')} attempt {row.get('attempt')} "
            f"{row.get('status')} model {row.get('model')} wall {row.get('wall_s')} s "
            f"black {stats.get('black_ratio')} luma {stats.get('mean_luma')}"
        )
    lines.append("[opsis] confirm to continue the rest of the storyboard, or stop here")
    return "\n".join(lines)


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
    no_audio: bool = False,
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
    rerender: str | list[str] | None = None,
    resume: bool = False,
    shard: str | None = None,
    capable_only: bool = False,
    allow_5b_fallback: bool = False,
    worker_render: bool = False,
    pilot: bool = False,
    allow_t2v_fallback: bool = False,
) -> tuple[dict[str, Any], int]:
    out = Path(out_dir)
    from opsis.run_guard import clear_produce_lock, write_produce_lock

    out.mkdir(parents=True, exist_ok=True)
    write_produce_lock(out)
    try:
        return _produce_locked(
            storyboard_path,
            out_dir,
            backend_name=backend_name,
            backend=backend,
            max_attempts=max_attempts,
            allow_best_effort=allow_best_effort,
            audio=audio,
            no_audio=no_audio,
            unload_ollama=unload_ollama,
            ollama_url=ollama_url,
            restore_ollama=restore_ollama,
            assemble=assemble,
            profile=profile,
            gpu=gpu,
            test_count=test_count,
            shot_ids=shot_ids,
            persona=persona,
            look=look,
            burn_lyrics=burn_lyrics,
            quality=quality,
            rerender=rerender,
            resume=resume,
            shard=shard,
            capable_only=capable_only,
            allow_5b_fallback=allow_5b_fallback,
            worker_render=worker_render,
            pilot=pilot,
            allow_t2v_fallback=allow_t2v_fallback,
        )
    finally:
        clear_produce_lock(out)


def _produce_locked(
    storyboard_path: str | Path,
    out_dir: str | Path,
    *,
    backend_name: str = "mock",
    backend: VideoBackend | None = None,
    max_attempts: int = 3,
    allow_best_effort: bool = False,
    audio: str | Path | None = None,
    no_audio: bool = False,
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
    rerender: str | list[str] | None = None,
    resume: bool = False,
    shard: str | None = None,
    capable_only: bool = False,
    allow_5b_fallback: bool = False,
    worker_render: bool = False,
    pilot: bool = False,
    allow_t2v_fallback: bool = False,
) -> tuple[dict[str, Any], int]:
    from opsis.storyboard import prepare_board
    from opsis.contact_sheet import auto_contact_sheet, read_manifest, relative_location
    from opsis.reuse import cache_audio, existing_clip, last_attempt_number, restore_audio

    out = Path(out_dir)
    board_path = Path(storyboard_path)
    incremental = bool(resume or rerender is not None)
    from opsis.distributed import (
        apply_capability_filter, node_capabilities, parse_shard, required_model, scrub_data, shard_shots, write_json,
    )

    shard_pair = parse_shard(shard) if shard is not None else None
    shard_label = f"shard-{shard_pair[0]}-of-{shard_pair[1]}" if shard_pair else None
    previous = read_manifest(out / "manifest.json") if incremental else {}
    if incremental and shard_label and (out / f"{shard_label}.json").is_file():
        previous = read_manifest(out / f"{shard_label}.json")
    prev_settings = previous.get("run_settings") if isinstance(previous.get("run_settings"), dict) else {}
    if incremental:
        if quality is None and previous.get("quality"):
            quality = str(previous["quality"])
        if persona is None and prev_settings.get("persona"):
            persona = prev_settings["persona"]
        if look is None and prev_settings.get("look"):
            look = prev_settings["look"]
        burn_lyrics = burn_lyrics or bool(previous.get("burn_lyrics"))
        if rerender is not None and previous.get("allow_best_effort"):
            # Keep untouched best-effort shots from the previous cut.
            allow_best_effort = True
    quality = normalize_quality(quality)
    board = validate_storyboard(load_json(board_path))
    board, persona_report = prepare_board(
        board,
        storyboard_dir=board_path.resolve().parent,
        persona=persona,
        look=look,
    )
    forced: set[str] = set()
    if rerender is not None:
        if test_count is not None or shot_ids:
            raise ShotSelectionError("--rerender cannot be used together with --test or --shots")
        try:
            chosen_rerender, _ = select_preview_shots(board, shot_ids=rerender if rerender else ",")
        except ShotSelectionError as exc:
            raise ShotSelectionError(str(exc).replace("--shots", "--rerender")) from exc
        forced = {str(shot["id"]) for shot in chosen_rerender}

    selected_shots, preview = select_preview_shots(board, test_count=test_count, shot_ids=shot_ids)
    if pilot:
        from opsis.scenes import group_scenes

        chained = [scene for scene in group_scenes(board) if scene.get("chained")]
        if not chained:
            raise ShotSelectionError("--pilot needs a storyboard with at least one chained scene")
        first = chained[0]
        selected_shots = [shot for shot in board["shots"] if str(shot["id"]) in set(first["shot_ids"])]
        preview = {
            "mode": "pilot",
            "requested": first["id"],
            "shot_ids": [str(shot["id"]) for shot in selected_shots],
        }
        assemble = False
    prev_preview = previous.get("preview") if incremental else None
    if incremental and test_count is None and not shot_ids and isinstance(prev_preview, dict):
        prev_ids = [str(x) for x in prev_preview.get("shot_ids") or []]
        available = {str(shot["id"]) for shot in board["shots"]}
        if prev_ids and set(prev_ids) <= available and forced <= set(prev_ids):
            selected_shots = [shot for shot in board["shots"] if str(shot["id"]) in set(prev_ids)]
            preview = copy.deepcopy(prev_preview)

    if shard_pair:
        shard_ids = {str(shot["id"]) for shot in shard_shots(board["shots"], shard_pair)}
        selected_shots = [shot for shot in selected_shots if str(shot["id"]) in shard_ids]

    if not allow_t2v_fallback:
        from opsis.keyframes import missing_keyframe_error, missing_keyframe_ids

        missing = missing_keyframe_ids(
            board,
            board_path.resolve().parent,
            [str(shot["id"]) for shot in selected_shots],
        )
        if missing:
            raise MissingKeyframeError(missing_keyframe_error(board_path, missing))

    capability_skipped: list[str] = []
    capability_downgraded: list[str] = []
    capability_profile = None
    if capable_only or allow_5b_fallback:
        caps = node_capabilities(profile, gpu, backend=backend_name if backend is None else getattr(backend, "name", backend_name))
        capability_profile = caps["profile"]
        selected_shots, capability_skipped, capability_downgraded = apply_capability_filter(
            selected_shots, caps, capable_only=capable_only, allow_5b_fallback=allow_5b_fallback,
        )
        if capability_skipped:
            print(
                f"[opsis] skipping {len(capability_skipped)} shot(s) beyond {capability_profile} capabilities: "
                + ", ".join(capability_skipped)
                + ". Render them on a larger GPU or pass --allow-5b-fallback.",
                file=sys.stderr, flush=True,
            )
        if capability_downgraded:
            print(
                f"[opsis] using wan2.2-ti2v-5b fallback for {len(capability_downgraded)} shot(s): "
                + ", ".join(capability_downgraded),
                file=sys.stderr, flush=True,
            )

    partial = bool(shard_pair or capability_skipped)
    if partial:
        assemble = False

    from opsis.scenes import expand_shot_ids, group_scenes, is_continuation_shot, scene_for_shot

    selected_ids = expand_shot_ids(board, [str(shot["id"]) for shot in selected_shots])
    selected_by_id = {str(shot["id"]): shot for shot in selected_shots}
    # Keep capability-filter mutations (for example 5B fallback) on shots already selected.
    selected_shots = [
        selected_by_id.get(str(shot["id"]), shot)
        for shot in board["shots"]
        if str(shot["id"]) in set(selected_ids)
    ]
    if preview is not None:
        preview = dict(preview)
        preview["shot_ids"] = [str(shot["id"]) for shot in selected_shots]

    render_board = copy.deepcopy(board)
    render_board["shots"] = selected_shots
    shots_dir = out / "shots"
    shots_dir.mkdir(parents=True, exist_ok=True)
    scene_state: dict[str, Any] = {}
    if incremental and isinstance(previous.get("scenes"), dict):
        scene_state = copy.deepcopy(previous["scenes"])

    audio_already_sliced = False
    from opsis.reuse import require_assembly_audio, storyboard_declares_audio

    if no_audio:
        audio = None
    elif audio is None and incremental and not storyboard_declares_audio(board):
        audio, audio_already_sliced = restore_audio(previous, board, board_path, out)
    elif audio is None:
        audio = require_assembly_audio(board, board_path)
    else:
        audio = require_assembly_audio(board, board_path, explicit=audio)

    reused: dict[str, tuple[Path, str]] = {}
    render_ids: list[str] = []
    missing_other: list[str] = []
    if incremental:
        forced_heads = set()
        for sid in forced:
            scene = scene_for_shot(board, sid)
            forced_heads.add(scene["id"] if scene and scene["chained"] else sid)
        for shot in selected_shots:
            sid = str(shot["id"])
            scene = scene_for_shot(board, sid)
            if scene and scene["chained"] and sid != scene["id"]:
                continue
            lookup = shot
            if sid in forced or sid in forced_heads:
                render_ids.append(sid)
                continue
            clip, clip_status = existing_clip(
                previous, out, lookup, board, quality=quality, backend=backend_name,
            )
            if resume:
                if clip is not None and clip_status == "passed":
                    from opsis.staleness import clip_is_stale

                    selected = (previous.get("selected_clips") or {}).get(sid)
                    record = selected if isinstance(selected, dict) else None
                    if record is not None and clip_is_stale(
                        lookup,
                        board,
                        record,
                        storyboard_dir=board_path.resolve().parent,
                        quality=quality,
                    ):
                        render_ids.append(sid)
                        continue
                    reused[sid] = (clip, clip_status)
                    if scene and scene["chained"]:
                        for member in scene["shot_ids"]:
                            reused[member] = (clip, clip_status)
                else:
                    render_ids.append(sid)
            else:
                # Surgical rerender: keep every other existing clip, including best-effort takes.
                if clip is not None:
                    reused[sid] = (clip, clip_status)
                    if scene and scene["chained"]:
                        for member in scene["shot_ids"]:
                            reused[member] = (clip, clip_status)
                else:
                    missing_other.append(sid)
        listing = ", ".join(render_ids) if render_ids else "none"
        print(
            f"[opsis] reusing {len(reused)} existing shot(s); rendering {len(render_ids)} shot(s): {listing}",
            file=sys.stderr,
            flush=True,
        )
    else:
        render_ids = [str(shot["id"]) for shot in selected_shots]
    # Chained scenes render as one unit keyed by the first shot id.
    collapsed: list[str] = []
    for sid in render_ids:
        scene = scene_for_shot(board, sid)
        head = scene["id"] if scene and scene["chained"] else sid
        if head not in collapsed:
            collapsed.append(head)
    render_ids = collapsed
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

    previous_attempts: list[dict[str, Any]] = []
    offsets: dict[str, int] = {}
    if incremental:
        render_set = set(render_ids)
        for a in previous.get("attempts") or []:
            if not isinstance(a, dict):
                continue
            sid = str(a.get("shot_id"))
            if sid in reused:
                attempts.append(copy.deepcopy(a))
        for sid in render_ids:
            offsets[sid] = last_attempt_number(previous, shots_dir, sid)
        previous_attempts = [
            copy.deepcopy(a) for a in (previous.get("previous_attempts") or [])
            if isinstance(a, dict)
        ] + [
            copy.deepcopy(a) for a in (previous.get("attempts") or [])
            if isinstance(a, dict) and str(a.get("shot_id")) in render_set
        ]
        for sid, (clip, clip_status) in reused.items():
            old_notes = (previous.get("attachments") or {}).get(sid)
            if isinstance(old_notes, dict):
                attachment_log[sid] = copy.deepcopy(old_notes)
            chosen[sid] = clip
            scene = scene_for_shot(board, sid)
            if scene and scene["chained"]:
                for member in scene["shot_ids"]:
                    chosen[member] = clip
            if clip_status != "passed":
                failed_shots.append(sid)
                if not allow_best_effort:
                    chosen.pop(sid, None)
        for sid in missing_other:
            failed_shots.append(sid)
            next_actions.append(f"Shot {sid} has no clip. Run opsis produce with --resume to render missing shots.")
        for sid in reused:
            if not any(a.get("shot_id") == sid for a in attempts):
                clip, clip_status = reused[sid]
                m = re.search(r"-a(\d+)\.mp4$", clip.name)
                attempts.append({
                    "shot_id": sid,
                    "attempt": int(m.group(1)) if m else 1,
                    "seed": 0,
                    "status": "passed" if clip_status == "passed" else "failed",
                    "failure_codes": [],
                    "hints": [],
                    "output": safe_relpath(clip, out),
                    "sha256": sha256_file(clip),
                    "backend_detail": "reused existing clip",
                })
    else:
        # A fresh produce into a used directory must not overwrite leftover
        # attempt files from an earlier run or a different quality preset.
        for shot in selected_shots:
            sid = str(shot["id"])
            offsets[sid] = last_attempt_number({}, shots_dir, sid)

    audio_settings = cache_audio(audio, out)
    run_settings = {
        **audio_settings,
        "persona": redact_text(persona) if persona else None,
        "look": look,
    }

    hash_cache: dict[tuple[str, int, int], str] = {}

    def cached_hash(clip: Path) -> str:
        st = Path(clip).stat()
        key = (str(Path(clip).resolve()), st.st_mtime_ns, st.st_size)
        if key not in hash_cache:
            hash_cache[key] = sha256_file(clip)
        return hash_cache[key]

    def selected_records() -> dict[str, Any]:
        records: dict[str, Any] = {}
        for shot in render_board["shots"]:
            sid = str(shot["id"])
            clip = chosen.get(sid)
            if clip is None:
                # Keep the last failed take visible for review, without shipping it.
                for a in reversed(attempts):
                    if a.get("shot_id") == sid and a.get("output") and (out / str(a["output"])).is_file():
                        clip = out / str(a["output"])
                        break
            from opsis.provenance import sha256_file
            from opsis.staleness import keyframe_path, motion_input_hash

            image = keyframe_path(board_path.resolve().parent, sid)
            shot = next(item for item in render_board["shots"] if str(item["id"]) == sid)
            records[sid] = {
                "output": safe_relpath(clip, out) if clip is not None else None,
                "status": "passed" if clip is not None and sid not in failed_shots else ("failed" if clip is not None else "missing"),
                "sha256": cached_hash(clip) if clip is not None and Path(clip).is_file() else None,
                "keyframe_sha256": sha256_file(image) if image.is_file() else None,
                "motion_hash": motion_input_hash(shot, quality=quality),
            }
        return records

    def checkpoint() -> None:
        # Persist completed shots so --resume can continue after an interruption.
        try:
            completed = set(checkpoint_done)
            data = {
                "schema": "opsis-manifest/1",
                "status": "running",
                "shipped": False,
                "backend": engine.name,
                "attempts": [a for a in attempts if str(a.get("shot_id")) in completed],
                "previous_attempts": previous_attempts,
                "outputs": {},
                "preview": preview,
                "quality": quality,
                "burn_lyrics": bool(burn_lyrics),
                "allow_best_effort": allow_best_effort,
                "run_settings": run_settings,
                "storyboard": relative_location(board_path, out),
                "shot_order": [str(shot["id"]) for shot in board["shots"]],
                "attachments": attachment_log,
                "selected_clips": {
                    sid: rec for sid, rec in selected_records().items() if sid in completed
                },
                "failed_shots": list(failed_shots),
                "scenes": scene_state,
            }
            # Preserve not-yet-processed shots from the previous run.
            if incremental:
                for a in previous.get("attempts") or []:
                    if isinstance(a, dict) and str(a.get("shot_id")) not in completed:
                        sid = str(a.get("shot_id"))
                        if sid in forced and any(
                            x.get("shot_id") == sid for x in attempts if str(x.get("shot_id")) in completed
                        ):
                            continue
                        data["attempts"].append(copy.deepcopy(a))
                for sid, rec in (previous.get("selected_clips") or {}).items():
                    if sid not in completed:
                        data["selected_clips"][sid] = rec
            if shard_label:
                write_json(out / f"{shard_label}.json", data)
            elif worker_render:
                pass
            else:
                write_manifest(json.loads(redact_text(json.dumps(data))), out / "manifest.json")
        except Exception:  # noqa: BLE001 - checkpointing must not break rendering
            pass

    checkpoint_done: set[str] = set(reused)
    if incremental:
        checkpoint()

    progress = batch_progress(
        "render", [str(s["id"]) for s in render_board["shots"]], render_ids
    )
    try:
        from opsis.ui_state import emit_item, emit_targets

        emit_targets(list(render_ids))
        for sid, (clip, clip_status) in reused.items():
            emit_item(
                sid,
                "reused" if clip_status == "passed" else "failed",
                stage="produce",
                artifact=str(clip),
                error=None if clip_status == "passed" else "render failed",
            )
    except Exception:  # noqa: BLE001
        pass
    handoff_enabled = unload_ollama and (bool(render_ids) or not incremental)
    with vram_handoff(enabled=handoff_enabled, base_url=ollama_url, restore=restore_ollama) as vram_report:
        for original in render_board["shots"]:
            if str(original["id"]) not in set(render_ids):
                continue
            if is_continuation_shot(original):
                continue
            scene = scene_for_shot(board, str(original["id"]))
            if scene and scene["chained"]:
                from opsis.scene_produce import render_chained_scene

                progress_id = str(original["id"])
                progress.begin(progress_id)
                progress.start(
                    progress_id, 1,
                    str(getattr(engine, "name", None) or backend_name),
                    required_model(original),
                    seed=int(original.get("seed") or 0),
                )
                def _segment_checkpoint(scene_id: str, segments: list, total: int) -> None:
                    scene_state[scene_id] = {
                        "shot_ids": list(scene["shot_ids"]),
                        "segments": copy.deepcopy(segments),
                        "segment_count": total,
                        "status": "running",
                    }
                    checkpoint_done.add(scene_id)
                    checkpoint()

                result = render_chained_scene(
                    scene=scene,
                    board=board,
                    engine=engine,
                    shots_dir=shots_dir,
                    out=out,
                    quality=quality,
                    max_attempts=max_attempts,
                    previous=previous,
                    resume=resume,
                    audio=audio,
                    adjust_failed=_adjust_failed_shot,
                    attachment_log=attachment_log,
                    on_segment=_segment_checkpoint,
                )
                attempts.extend(result.get("attempts") or [])
                scene_state[progress_id] = {
                    "shot_ids": list(scene["shot_ids"]),
                    "segments": result.get("segments") or [],
                    "segment_count": result.get("segment_count"),
                    "continuation": result.get("continuation"),
                    "warnings": result.get("warnings") or [],
                    "join_qa": (result.get("join_qa") or {}).get("details"),
                    "status": "passed" if result.get("ok") else "failed",
                    "output": safe_relpath(result["joined"], out) if result.get("joined") else None,
                }
                joined = result.get("joined")
                if result.get("ok") and joined is not None:
                    for member in scene["shot_ids"]:
                        chosen[member] = Path(joined)
                else:
                    failed_shots.append(progress_id)
                    if allow_best_effort and joined is not None:
                        for member in scene["shot_ids"]:
                            chosen[member] = Path(joined)
                    next_actions.append(
                        f"Scene {progress_id} failed QA. Revise its prompts, then rerun opsis produce --resume."
                    )
                checkpoint_done.add(progress_id)
                for member in scene["shot_ids"]:
                    checkpoint_done.add(member)
                checkpoint()
                measured_duration_s = None
                if joined is not None and Path(joined).is_file():
                    from opsis.qa import probe_video

                    probe = probe_video(joined)
                    if probe.get("duration_s") is not None:
                        try:
                            measured_duration_s = float(probe["duration_s"])
                        except (TypeError, ValueError):
                            measured_duration_s = None
                progress.finish(
                    progress_id,
                    "passed" if result.get("ok") else "failed",
                    None if result.get("ok") else result.get("error"),
                    rendered=True,
                    artifact=str(joined) if joined is not None else None,
                    measured_duration_s=measured_duration_s,
                )
                continue
            progress_id = str(original["id"])
            progress.begin(progress_id)
            progress_attempted = False
            last_error = "no render attempts were made"
            shot = copy.deepcopy(original)
            passed_path: Path | None = None
            best_path: Path | None = None
            unknown_model: str | None = None
            offset = offsets.get(str(original["id"]), 0)
            if offset:
                # A new take should differ from the take the user wants to replace.
                shot["seed"] = int(shot.get("seed") or 0) + 9973 * offset
            for local_attempt in range(1, max_attempts + 1):
                attempt = offset + local_attempt
                if strict_handoff and unload_ollama:
                    unload_ollama_models(base_url=ollama_url)
                clip = shots_dir / f"{shot['id']}-a{attempt}.mp4"
                while clip.exists():
                    attempt += 1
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
                    from opsis.keyframes import note_missing_keyframe_fallback

                    note_missing_keyframe_fallback(shot, quality)
                progress_attempted = True
                progress.start(
                    progress_id, attempt,
                    str(getattr(engine, "name", None) or backend_name),
                    required_model(shot),
                    seed=int(shot.get("seed") or 0),
                    error=last_error if local_attempt > 1 else None,
                )
                try:
                    rendered = engine.render_shot(shot, clip, attempt, board)
                except Exception as exc:
                    progress.finish(progress_id, "failed", redact_text(f"{exc.__class__.__name__}: {exc}"))
                    raise
                if isinstance(engine, WanGPCliBackend):
                    from opsis.keyframes import note_missing_keyframe_fallback

                    note_missing_keyframe_fallback(shot, quality)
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
                        from opsis.backends import shot_model_for_quality

                        shot["_render_model"] = shot_model_for_quality(shot, quality)
                        expectations = wangp_qa_expectations(shot, board, quality)
                    from opsis.qa import clip_matches_request

                    expected_frames = None
                    if expectations.get("expected_fps") and expectations.get("expected_duration_s"):
                        expected_frames = int(round(
                            float(expectations["expected_duration_s"]) * float(expectations["expected_fps"])
                        ))
                    if clip.exists() and not clip_matches_request(
                        clip,
                        expected_duration_s=expectations.get("expected_duration_s"),
                        expected_fps=expectations.get("expected_fps"),
                        expected_frames=expected_frames,
                    ):
                        qa = {
                            "ok": False,
                            "failure_codes": ["INVALID_VIDEO"],
                            "failure_details": ["INVALID_VIDEO"],
                            "warning_codes": [],
                            "hints": [
                                "The clip on disk does not match this run's duration, fps, or frame count. "
                                "Render this shot again; do not reuse a leftover attempt file."
                            ],
                            "probe": {},
                            "expected": {
                                "width": expectations.get("expected_width"),
                                "height": expectations.get("expected_height"),
                                "duration_s": expectations.get("expected_duration_s"),
                                "fps": expectations.get("expected_fps"),
                            },
                            "frames": {},
                        }
                    else:
                        qa = evaluate_shot(clip, shot=shot, **expectations)
                record = {
                    "shot_id": shot["id"],
                    "attempt": attempt,
                    "seed": int(shot.get("seed") or 0),
                    "status": "passed" if qa.get("ok") else "failed",
                    "failure_codes": list(qa.get("failure_codes") or []),
                    "failure_details": list(qa.get("failure_details") or qa.get("failure_codes") or []),
                    "warnings": list(qa.get("warning_codes") or []),
                    "qa_probe": dict(qa.get("probe") or {}),
                    "qa_expected": dict(qa.get("expected") or {}),
                    "qa_stats": collect_qa_stats(qa, shot),
                    "hints": list(qa.get("hints") or []),
                    "motion_prompt": shot.get("motion_prompt"),
                    "guidance_scale": shot.get("guidance_scale"),
                    "output": safe_relpath(clip, out) if clip.exists() else None,
                    "sha256": sha256_file(clip) if clip.exists() else None,
                    "backend_detail": rendered.detail,
                    "wall_s": round(time.time() - attempt_started, 1),
                }
                fallback = (shot.get("_attachment_notes") or {}).get("model_fallback")
                if fallback:
                    record["model_fallback"] = fallback
                attempts.append(record)
                if not qa.get("ok"):
                    details = list(qa.get("failure_details") or [])
                    if not details:
                        details = format_qa_failures(
                            [str(c) for c in qa.get("failure_codes") or []],
                            probe=qa.get("probe") if isinstance(qa.get("probe"), dict) else {},
                            expected_width=(qa.get("expected") or {}).get("width") if isinstance(qa.get("expected"), dict) else None,
                            expected_height=(qa.get("expected") or {}).get("height") if isinstance(qa.get("expected"), dict) else None,
                            expected_duration_s=(qa.get("expected") or {}).get("duration_s") if isinstance(qa.get("expected"), dict) else None,
                            expected_fps=(qa.get("expected") or {}).get("fps") if isinstance(qa.get("expected"), dict) else None,
                        )
                    codes = ", ".join(str(c) for c in details) or "render failed"
                    last_error = codes
                    if not rendered.ok and rendered.detail:
                        last_error += f" ({redact_text(str(rendered.detail)).strip()[-300:]})"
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
                if "RESOLUTION_MISMATCH" in (qa.get("failure_codes") or []):
                    print(
                        f"[opsis] {original['id']}: resolution mismatch is deterministic; not retrying",
                        file=sys.stderr,
                        flush=True,
                    )
                    break
                shot = _adjust_failed_shot(shot, local_attempt, list(qa.get("failure_codes") or []))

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
                elif "RESOLUTION_MISMATCH" in last_error:
                    next_actions.append(
                        f"Shot {original['id']} stopped after {attempt} attempt(s): {last_error}. "
                        "The same request snaps to the same size, so retrying will not help."
                    )
                else:
                    next_actions.append(
                        f"Shot {original['id']} failed QA after {max_attempts} attempts. "
                        "Revise its keyframe or motion prompt, then rerun opsis produce."
                    )
            checkpoint_done.add(str(original["id"]))
            checkpoint()
            measured_duration_s = None
            for rec in reversed(attempts):
                if str(rec.get("shot_id")) != progress_id:
                    continue
                probe = rec.get("qa_probe") if isinstance(rec.get("qa_probe"), dict) else {}
                if probe.get("duration_s") is not None:
                    try:
                        measured_duration_s = float(probe["duration_s"])
                    except (TypeError, ValueError):
                        measured_duration_s = None
                break
            progress.finish(
                progress_id,
                "passed" if passed_path is not None else "failed",
                None if passed_path is not None else last_error,
                rendered=progress_attempted,
                artifact=str(passed_path or best_path) if (passed_path or best_path) else None,
                measured_duration_s=measured_duration_s,
            )

    order = {str(shot["id"]): i for i, shot in enumerate(board["shots"])}
    attempts.sort(key=lambda a: order.get(str(a.get("shot_id")), len(order)))
    failed_shots.sort(key=lambda sid: order.get(str(sid), len(order)))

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
        if preview is not None and audio is not None and not audio_already_sliced:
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
            contact_sheet=False,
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
            "storyboard": relative_location(board_path, out),
            "shot_order": [str(shot["id"]) for shot in board["shots"]],
            "selected_clips": selected_records(),
            "scenes": scene_state,
            "run_settings": run_settings,
            "pilot": _pilot_report(scene_state, attempts, board, quality, engine.name) if pilot else None,
            "lyrics": lyrics_report or {"requested": bool(burn_lyrics), "burned": False},
            "hardware_selection": {
                "profile": selection.get("profile"),
                "gpu_index": selection.get("gpu_index"),
                "backend": selection.get("backend"),
                "device_env": selection.get("device_env") or {},
            },
        },
    )
    if incremental:
        manifest["incremental"] = {
            "mode": "resume+rerender" if resume and rerender is not None else ("rerender" if rerender is not None else "resume"),
            "reused": [str(s["id"]) for s in selected_shots if str(s["id"]) in reused],
            "rendered": list(render_ids),
        }
        if previous_attempts:
            manifest["previous_attempts"] = json.loads(redact_text(json.dumps(previous_attempts)))
    if failed_shots and not allow_best_effort:
        manifest["shipped"] = False
    if partial:
        manifest["partial"] = True
        manifest["capability_skipped"] = capability_skipped
        hint = (
            f"Combine shots/ folders and run: opsis assemble --storyboard {board_path.name} "
            "--clips-dir <combined-dir>/shots --out final.mp4"
        )
        manifest["next_actions"] = list(manifest.get("next_actions") or []) + [hint]
    if shard_pair:
        manifest["shard"] = {
            "index": shard_pair[0],
            "count": shard_pair[1],
            "shot_ids": [str(shot["id"]) for shot in render_board["shots"]],
        }
    if capability_downgraded:
        manifest["fallback_5b"] = capability_downgraded

    if worker_render:
        pass
    elif partial:
        sheet_name = f"contact-sheet-{shard_label}.jpg" if shard_label else "contact-sheet-partial.jpg"
        try:
            if render_board["shots"]:
                from opsis.contact_sheet import Tile, render_tiles

                tiles = []
                for shot in render_board["shots"]:
                    sid = str(shot["id"])
                    rec = (manifest.get("selected_clips") or {}).get(sid) or {}
                    clip = out / str(rec["output"]) if rec.get("output") else None
                    tiles.append(Tile(sid, clip, "video", 0.0, failed=rec.get("status") != "passed"))
                aspect = float(board.get("width") or 16) / float(board.get("height") or 9)
                render_tiles(tiles, out / sheet_name, aspect=aspect)
                manifest.setdefault("outputs", {})["contact_sheet"] = sheet_name
        except Exception as exc:  # noqa: BLE001
            manifest["contact_sheet_warning"] = redact_text(str(exc))[:300]
    else:
        auto_contact_sheet(manifest, out, out, board=board)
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
            metrics_name = "metrics.json"
            if shard_label:
                metrics_name = f"{shard_label}.metrics.json"
                write_json(out / metrics_name, local)
            else:
                write_local_metrics(out, local)
            manifest["metrics"] = {
                "file": metrics_name,
                "shots": [
                    {k: e.get(k) for k in ("shot_id", "attempt", "status", "sec_per_it", "wall_s", "peak_vram_mb")}
                    for e in shot_metrics
                ],
                "record_hint": "Record these numbers for the hardware scorecard: opsis score record <renders-dir>",
            }
        except Exception:  # noqa: BLE001
            pass
    if shard_label:
        manifest = scrub_data(manifest)
        write_json(out / f"{shard_label}.json", manifest, scrub=False)
    else:
        write_manifest(manifest, out / "manifest.json")
    return manifest, exit_code
