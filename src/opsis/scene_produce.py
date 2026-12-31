"""Render one chained scene as sequential checkpointed segments."""

from __future__ import annotations

import copy
import sys
import time
from pathlib import Path
from typing import Any

from opsis.backends import (
    VideoBackend,
    WanGPCliBackend,
    shot_model_for_quality,
    unknown_wangp_model,
    wangp_qa_expectations,
)
from opsis.provenance import redact_text, safe_relpath, sha256_file
from opsis.qa import collect_qa_stats, evaluate_scene_joins, evaluate_shot, format_qa_failures
from opsis.scenes import (
    I2V_OVERLAP_FRAMES,
    atomic_replace,
    extract_last_frame,
    join_segments,
    plan_scene_segments,
    planned_scene_frames,
    trim_continuation_prefix,
)


def _segment_clip(shots_dir: Path, scene_id: str, index: int, attempt: int) -> Path:
    return shots_dir / f"{scene_id}-seg{index:02d}-a{attempt}.mp4"


def _joined_clip(shots_dir: Path, scene_id: str, attempt: int) -> Path:
    return shots_dir / f"{scene_id}-a{attempt}.mp4"


def _engine_uses_video_continuation(engine: VideoBackend) -> bool:
    if isinstance(engine, WanGPCliBackend):
        return True
    return bool(getattr(engine, "supports_video_continuation", False))


def _segment_model(shot: dict[str, Any], quality: str) -> str:
    return shot_model_for_quality(shot, quality)


def _existing_passed_segment(
    previous: dict[str, Any],
    out: Path,
    scene_id: str,
    index: int,
    *,
    board: dict[str, Any] | None = None,
    quality: str | None = None,
    engine: VideoBackend | None = None,
) -> Path | None:
    scenes = previous.get("scenes") if isinstance(previous.get("scenes"), dict) else {}
    rec = scenes.get(scene_id) if isinstance(scenes, dict) else None
    if not isinstance(rec, dict):
        return None
    for seg in rec.get("segments") or []:
        if not isinstance(seg, dict):
            continue
        if int(seg.get("index") or 0) != index:
            continue
        if seg.get("status") != "passed" or not seg.get("output"):
            return None
        path = out / str(seg["output"])
        if path.is_file() and path.stat().st_size > 0:
            expected = seg.get("sha256")
            if expected and sha256_file(path) != expected:
                return None
            # Continuation clips from the failed draft run were marked passed
            # while already near-black. Re-check before reuse.
            if index > 1 and board is not None:
                qa = evaluate_shot(path, shot={"id": scene_id})
                codes = set(qa.get("failure_codes") or [])
                stats = qa.get("frames") or {}
                mean_luma = stats.get("mean_luma")
                if codes.intersection({"BLACK_FRAMES", "INVALID_VIDEO"}):
                    return None
                if isinstance(mean_luma, (int, float)) and float(mean_luma) < 8.0:
                    return None
            return path
        return None
    return None


def render_chained_scene(
    *,
    scene: dict[str, Any],
    board: dict[str, Any],
    engine: VideoBackend,
    shots_dir: Path,
    out: Path,
    quality: str,
    max_attempts: int,
    previous: dict[str, Any],
    resume: bool,
    audio: str | Path | None,
    adjust_failed,
    attachment_log: dict[str, dict[str, Any]],
    on_segment=None,
) -> dict[str, Any]:
    """Render, QA, and join one chained scene. Checkpoints are the caller's job."""
    scene_id = str(scene["id"])
    backend_name = str(getattr(engine, "name", "mock"))
    plan_backend = "wangp-cli" if _engine_uses_video_continuation(engine) else backend_name
    segments_plan = plan_scene_segments(scene, quality=quality, backend=plan_backend, board=board)
    head = copy.deepcopy(scene["shots"][0])
    completed: list[dict[str, Any]] = []
    attempts: list[dict[str, Any]] = []
    passed_paths: list[Path] = []
    last_error = "no render attempts were made"
    unknown_model = None
    continuation_mode = "i2v"

    print(
        f"[opsis] chained scene {scene_id}: {len(segments_plan)} segment(s), "
        f"{scene['duration_s']:.2f}s",
        file=sys.stderr,
        flush=True,
    )

    for plan in segments_plan:
        index = int(plan["index"])
        reused_path = (
            _existing_passed_segment(
                previous, out, scene_id, index, board=board, quality=quality, engine=engine,
            )
            if resume else None
        )
        if reused_path is not None:
            passed_paths.append(reused_path)
            completed.append({
                "index": index,
                "status": "passed",
                "output": safe_relpath(reused_path, out),
                "sha256": sha256_file(reused_path),
                "reused": True,
            })
            print(
                f"[opsis] {scene_id} seg {index}/{len(segments_plan)} reused",
                file=sys.stderr, flush=True,
            )
            if on_segment is not None:
                on_segment(scene_id, completed, len(segments_plan))
            continue

        owner = next((s for s in scene["shots"] if str(s["id"]) == plan["shot_id"]), scene["shots"][0])
        shot = copy.deepcopy(owner)
        shot["id"] = scene_id
        shot["duration_s"] = float(plan["duration_s"])
        shot["motion_prompt"] = plan.get("motion_prompt") or shot.get("motion_prompt")
        shot["seed"] = int(plan.get("seed") or shot.get("seed") or 0)
        shot["_chained_scene"] = True
        shot["_segment_index"] = index
        shot["_segment_count"] = len(segments_plan)
        shot["model"] = _segment_model(owner, quality)
        if owner.get("draft_model"):
            shot["draft_model"] = owner.get("draft_model")
        segment_model = shot["model"]
        if plan.get("frames"):
            shot["_window_frames"] = int(plan["frames"])
        if owner.get("mock_fail_segment") is not None:
            shot["mock_fail_segment"] = owner.get("mock_fail_segment")
            shot["mock_fail_segment_until_attempt"] = owner.get("mock_fail_segment_until_attempt")
            shot["mock_fail_mode"] = owner.get("mock_fail_mode") or "black"
        # Head-level mock flags apply to every segment unless a segment index is named.
        if scene["shots"][0].get("mock_fail_video_continuation"):
            shot["mock_fail_video_continuation"] = True
            shot["mock_fail_mode"] = scene["shots"][0].get("mock_fail_mode") or shot.get("mock_fail_mode") or "black"
        if scene["shots"][0].get("mock_fail_segment") is not None:
            shot["mock_fail_segment"] = scene["shots"][0].get("mock_fail_segment")
            shot["mock_fail_segment_until_attempt"] = scene["shots"][0].get("mock_fail_segment_until_attempt")
            shot["mock_fail_mode"] = scene["shots"][0].get("mock_fail_mode") or shot.get("mock_fail_mode") or "black"

        passed_path: Path | None = None
        best_path: Path | None = None
        force_last_frame = False
        for local_attempt in range(1, max_attempts + 1):
            attempt = local_attempt
            dest = _segment_clip(shots_dir, scene_id, index, attempt)
            while dest.exists():
                attempt += 1
                dest = _segment_clip(shots_dir, scene_id, index, attempt)
            tmp = dest.with_name(dest.stem + ".tmp.mp4")
            if tmp.exists():
                tmp.unlink()

            if index > 1:
                prev = passed_paths[-1]
                use_video = _engine_uses_video_continuation(engine) and not force_last_frame
                if use_video:
                    shot["_continuation"] = {
                        "mode": "video",
                        "video_source": str(prev.resolve()),
                    }
                    continuation_mode = "video_source"
                else:
                    last_png = shots_dir / f"{scene_id}-seg{index:02d}-start.png"
                    extract_last_frame(prev, last_png)
                    shot["_continuation"] = {"mode": "last_frame", "image_start": str(last_png)}
                    shot.setdefault("_attachments", {})["image_start"] = str(last_png)
                    continuation_mode = "last_frame"
            else:
                shot.pop("_continuation", None)

            started = time.time()
            try:
                rendered = engine.render_shot(shot, tmp, attempt, board)
            except Exception:
                raise
            from opsis.keyframes import note_missing_keyframe_fallback

            note_missing_keyframe_fallback(shot, quality)
            if shot.get("_attachment_notes"):
                attachment_log[scene_id] = dict(shot["_attachment_notes"])

            if (
                index > 1
                and _engine_uses_video_continuation(engine)
                and continuation_mode == "video_source"
                and (not rendered.ok or not tmp.exists())
            ):
                last_png = shots_dir / f"{scene_id}-seg{index:02d}-start.png"
                extract_last_frame(passed_paths[-1], last_png)
                shot["_continuation"] = {"mode": "last_frame", "image_start": str(last_png)}
                shot.setdefault("_attachments", {})["image_start"] = str(last_png)
                continuation_mode = "last_frame"
                force_last_frame = True
                rendered = engine.render_shot(shot, tmp, attempt, board)

            if tmp.exists() and index > 1 and _engine_uses_video_continuation(engine) and continuation_mode == "video_source":
                trimmed = dest.with_name(dest.stem + ".cont.tmp.mp4")
                try:
                    trim_continuation_prefix(tmp, passed_paths[-1], trimmed)
                    if tmp.exists() and tmp.resolve() != trimmed.resolve():
                        tmp.unlink()
                    tmp = trimmed
                except RuntimeError:
                    pass

            if tmp.exists():
                atomic_replace(tmp, dest)

            if not rendered.ok:
                unknown_model = unknown_wangp_model(rendered.detail)
            if unknown_model is not None:
                qa = {
                    "ok": False,
                    "failure_codes": ["UNKNOWN_MODEL_TYPE"],
                    "hints": [f"WanGP does not recognize model type {unknown_model}."],
                }
            elif not rendered.ok or not dest.exists():
                qa = {
                    "ok": False,
                    "failure_codes": ["INVALID_VIDEO"],
                    "hints": ["The renderer did not write a clip. Render this segment again."],
                }
            else:
                expectations: dict[str, Any] = {
                    "expected_duration_s": float(shot["duration_s"]),
                    "expected_width": int(board["width"]),
                    "expected_height": int(board["height"]),
                    "expected_fps": float(board["fps"]),
                }
                if isinstance(engine, WanGPCliBackend):
                    expectations = wangp_qa_expectations(shot, board, quality)
                qa = evaluate_shot(dest, shot=shot, **expectations)

            record = {
                "shot_id": scene_id,
                "segment": index,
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
                "output": safe_relpath(dest, out) if dest.exists() else None,
                "sha256": sha256_file(dest) if dest.exists() else None,
                "backend_detail": rendered.detail,
                "wall_s": round(time.time() - started, 1),
                "continuation": continuation_mode if index > 1 else "i2v",
                "model": segment_model,
                "model_type": None,
            }
            fallback = (shot.get("_attachment_notes") or {}).get("model_fallback")
            if fallback:
                record["model_fallback"] = fallback
            try:
                from opsis.backends import wangp_model_type_for

                record["model_type"] = wangp_model_type_for(shot, quality)
            except Exception:  # noqa: BLE001
                record["model_type"] = None
            attempts.append(record)
            if dest.exists():
                best_path = dest
            if qa.get("ok"):
                passed_path = dest
                break
            if unknown_model is not None:
                break
            codes = [str(c) for c in (qa.get("failure_codes") or [])]
            if (
                index > 1
                and continuation_mode == "video_source"
                and any(code in {"BLACK_FRAMES", "INVALID_VIDEO"} for code in codes)
            ):
                force_last_frame = True
                print(
                    f"[opsis] {scene_id} seg {index}: {', '.join(codes)}; "
                    f"next attempt uses last-frame i2v on {segment_model}",
                    file=sys.stderr, flush=True,
                )
            shot = adjust_failed(shot, local_attempt, codes)
            last_error = ", ".join(str(c) for c in (qa.get("failure_details") or qa.get("failure_codes") or [])) or "render failed"

        if passed_path is None:
            completed.append({
                "index": index,
                "status": "failed",
                "output": safe_relpath(best_path, out) if best_path is not None else None,
                "sha256": sha256_file(best_path) if best_path is not None else None,
            })
            return {
                "ok": False,
                "scene_id": scene_id,
                "joined": best_path,
                "segments": completed,
                "attempts": attempts,
                "error": last_error,
                "unknown_model": unknown_model,
                "continuation": continuation_mode,
                "segment_count": len(segments_plan),
                "warnings": [],
                "join_qa": None,
            }

        passed_paths.append(passed_path)
        completed.append({
            "index": index,
            "status": "passed",
            "output": safe_relpath(passed_path, out),
            "sha256": sha256_file(passed_path),
        })
        print(
            f"[opsis] {scene_id} seg {index}/{len(segments_plan)} passed",
            file=sys.stderr, flush=True,
        )
        if on_segment is not None:
            on_segment(scene_id, completed, len(segments_plan))

    overlap = I2V_OVERLAP_FRAMES if is_real_backend(backend_name) else 0
    join_attempt = 1
    joined = _joined_clip(shots_dir, scene_id, join_attempt)
    while joined.exists():
        join_attempt += 1
        joined = _joined_clip(shots_dir, scene_id, join_attempt)
    part_new_frames = []
    for plan in segments_plan:
        value = plan.get("new_frames")
        if value is None:
            value = plan.get("frames")
        part_new_frames.append(int(value) if value else 0)
    join_segments(
        passed_paths,
        joined,
        overlap_frames=overlap,
        fps=16.0,
        part_new_frames=part_new_frames if any(part_new_frames) else None,
    )
    join_qa = evaluate_scene_joins(passed_paths, joined)
    planned_frames, planned_fps = planned_scene_frames(
        scene, quality=quality, backend=plan_backend, board=board
    )
    expected_duration_s = planned_frames / float(planned_fps)
    frame_tolerance_s = 1.0 / float(planned_fps)
    board_fps = float(board.get("fps") or 24)
    story_frame_s = 1.0 / board_fps
    if isinstance(engine, WanGPCliBackend):
        joined_eval = evaluate_shot(
            joined,
            expected_duration_s=expected_duration_s,
            expected_fps=float(planned_fps),
            duration_tolerance_s=frame_tolerance_s,
            shot=head,
        )
    else:
        joined_eval = evaluate_shot(
            joined,
            expected_width=int(board["width"]),
            expected_height=int(board["height"]),
            shot=head,
        )
    probe = joined_eval.get("probe") or {}
    probed = probe.get("duration_s")
    clip_fps = float(probe.get("fps") or board_fps)
    clip_frame_s = 1.0 / max(clip_fps, 1.0)
    # A joined scene must cover the storyboard slot. Being a frame long is
    # acceptable for mock rounding; a missing window is not.
    too_short = probed is None or float(scene["duration_s"]) - float(probed) > max(story_frame_s, clip_frame_s)
    plan_mismatch = False
    if isinstance(engine, WanGPCliBackend) and probed is not None:
        plan_mismatch = abs(float(probed) - float(expected_duration_s)) > frame_tolerance_s
        frame_count = probe.get("frame_count")
        if frame_count is not None and abs(int(frame_count) - int(planned_frames)) > 1:
            plan_mismatch = True
    if too_short or plan_mismatch:
        codes = list(joined_eval.get("failure_codes") or [])
        if "DURATION_MISMATCH" not in codes:
            codes.append("DURATION_MISMATCH")
        joined_eval["ok"] = False
        joined_eval["failure_codes"] = codes
        details = list(joined_eval.get("failure_details") or [])
        details.append(
            f"DURATION_MISMATCH (got {float(probed):.2f}s, planned {float(scene['duration_s']):.2f}s)"
            if probed is not None
            else f"DURATION_MISMATCH (joined clip duration missing, planned {float(scene['duration_s']):.2f}s)"
        )
        joined_eval["failure_details"] = details
    warnings = list(join_qa.get("warning_codes") or []) + list(joined_eval.get("warning_codes") or [])
    ok = bool(joined_eval.get("ok"))
    attempts.append({
        "shot_id": scene_id,
        "segment": "joined",
        "attempt": join_attempt,
        "seed": int(head.get("seed") or 0),
        "status": "passed" if ok else "failed",
        "failure_codes": list(joined_eval.get("failure_codes") or []),
        "failure_details": list(joined_eval.get("failure_details") or []),
        "warnings": warnings,
        "qa_probe": dict(joined_eval.get("probe") or {}),
        "qa_stats": collect_qa_stats(joined_eval, head),
        "join_qa": {
            "seams": join_qa.get("seams"),
            "drift": join_qa.get("drift"),
            "details": join_qa.get("details"),
        },
        "output": safe_relpath(joined, out),
        "sha256": sha256_file(joined),
        "backend_detail": "joined chained scene",
    })
    if warnings:
        for line in join_qa.get("details") or []:
            print(f"[opsis] {scene_id} {line}", file=sys.stderr, flush=True)
    return {
        "ok": ok,
        "scene_id": scene_id,
        "joined": joined,
        "segments": completed,
        "attempts": attempts,
        "error": None if ok else ",".join(joined_eval.get("failure_codes") or ["joined scene failed QA"]),
        "unknown_model": None,
        "continuation": continuation_mode,
        "segment_count": len(segments_plan),
        "warnings": warnings,
        "join_qa": join_qa,
        "attempt": join_attempt,
    }
