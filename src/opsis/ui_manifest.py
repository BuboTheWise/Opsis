"""Read-only adapter from Opsis storyboards and manifests to ui-state/1."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from opsis.schema import JOB_SCHEMA, STORYBOARD_SCHEMA, validate_job, validate_storyboard
from opsis.ui_state import make_item, make_state, validate_state

VALID_BACKENDS = {"mock", "wangp-cli", "wangp-mcp", "comfyui"}
VALID_QUALITY = {"draft", "fast", "final"}
STEP_DEFS = (
    (1, "storyboard", "Plan"),
    (2, "keyframes", "Keyframes + contact sheet"),
    (3, "produce", "Video production + contact sheet"),
    (4, "assemble", "Assemble"),
)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _optional_manifest(path: Path, warnings: list[str]) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        doc = _read_json(path)
    except (OSError, ValueError):
        warnings.append(f"could not parse {path.name}")
        return None
    if not isinstance(doc, dict):
        warnings.append(f"{path.name} is not an object")
        return None
    return doc


def _abs(path: Path | None) -> str | None:
    if path is None:
        return None
    return str(path.resolve())


def _resolve_against(value: Any, base: Path) -> Path | None:
    if not isinstance(value, str) or not value.strip():
        return None
    path = Path(value)
    if not path.is_absolute():
        path = base / path
    return path


def _load_input(input_path: Path) -> tuple[dict[str, Any], Path, dict[str, Any] | None]:
    if not input_path.is_file():
        raise ValueError(f"{input_path.name}: file not found")
    try:
        doc = _read_json(input_path)
    except (OSError, ValueError) as exc:
        raise ValueError(f"{input_path.name}: invalid JSON ({exc})") from exc
    if not isinstance(doc, dict):
        raise ValueError(f"{input_path.name}: expected a JSON object")
    job = None
    if doc.get("schema") == JOB_SCHEMA:
        try:
            job = validate_job(doc)
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"{input_path.name}: {exc}") from exc
        storyboard = Path(str(job["storyboard"]))
        if not storyboard.is_absolute():
            storyboard = input_path.parent / storyboard
        if not storyboard.is_file():
            raise ValueError(f"{input_path.name}: storyboard not found")
        try:
            board = validate_storyboard(_read_json(storyboard))
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"{storyboard.name}: {exc}") from exc
        return board, storyboard.resolve(), job
    if doc.get("schema") != STORYBOARD_SCHEMA:
        raise ValueError(f"{input_path.name}: expected {STORYBOARD_SCHEMA} or {JOB_SCHEMA}")
    try:
        board = validate_storyboard(doc)
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"{input_path.name}: {exc}") from exc
    return board, input_path.resolve(), None


def _hardware_profile(
    profile: str | None,
    render_manifest: dict[str, Any] | None,
    board: dict[str, Any],
) -> str:
    if profile:
        return str(profile)
    env = os.environ.get("OPSIS_PROFILE", "").strip()
    if env:
        return env
    try:
        from opsis.hardware import load_config

        cfg = load_config() or {}
        if cfg.get("profile"):
            return str(cfg["profile"])
    except Exception:  # noqa: BLE001
        pass
    selection = (render_manifest or {}).get("hardware_selection")
    if isinstance(selection, dict) and selection.get("profile"):
        return str(selection["profile"])
    if board.get("profile"):
        return str(board["profile"])
    return "auto"


def _backend(
    backend: str | None,
    render_manifest: dict[str, Any] | None,
    job: dict[str, Any] | None,
) -> str:
    from opsis.hardware import KNOWN_RENDER_BACKENDS, default_backend, resolve_render_backend

    recorded = (render_manifest or {}).get("backend")
    recorded_name = str(recorded) if recorded in KNOWN_RENDER_BACKENDS or recorded in VALID_BACKENDS else None
    if backend == "auto":
        return resolve_render_backend("auto", omitted_default="wangp-cli")
    if backend:
        return str(backend)
    configured = default_backend("")
    if configured:
        if recorded_name:
            return recorded_name
        if job is not None and job.get("backend"):
            return str(job.get("backend"))
        return configured
    if recorded in VALID_BACKENDS:
        return str(recorded)
    if job is not None:
        return str(job.get("backend") or "mock")
    try:
        from opsis.hardware import load_config

        cfg = load_config() or {}
        if cfg.get("backend") in VALID_BACKENDS:
            return str(cfg["backend"])
    except Exception:  # noqa: BLE001
        pass
    return "wangp-cli"


def _aggregate(manifest: dict[str, Any] | None, items: list[dict[str, Any]]) -> str:
    if manifest is None:
        return "queued"
    if manifest.get("status") == "running":
        return "running"
    if any(item.get("status") == "failed" for item in items):
        return "failed"
    if items and all(item.get("status") in {"passed", "reused"} for item in items):
        return "reused" if all(item.get("status") == "reused" for item in items) else "passed"
    return "queued"


def _latest_attempt(attempts: list[Any], shot_id: str) -> dict[str, Any] | None:
    matched = [
        a for a in attempts
        if isinstance(a, dict) and str(a.get("shot_id")) == shot_id
    ]
    if not matched:
        return None
    joined = [a for a in matched if a.get("segment") == "joined"]
    pool = joined or matched
    return max(pool, key=lambda a: int(a.get("attempt") or 0))


def _shot_attempts(attempts: list[Any], shot_id: str) -> list[dict[str, Any]]:
    return [
        a for a in attempts
        if isinstance(a, dict) and str(a.get("shot_id")) == shot_id
    ]


def _qa_stats(attempt: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(attempt, dict):
        return None
    stats = attempt.get("qa_stats")
    if isinstance(stats, dict) and stats:
        return dict(stats)
    probe = attempt.get("qa_probe") if isinstance(attempt.get("qa_probe"), dict) else {}
    if not probe:
        return None
    merged = {
        "duration_s": probe.get("duration_s"),
        "fps": probe.get("fps"),
        "width": probe.get("width"),
        "height": probe.get("height"),
    }
    if all(value is None for value in merged.values()):
        return None
    return merged


def merge_checkpoint_qa(state: dict[str, Any], out_dir: str | Path) -> dict[str, Any]:
    """Copy checkpointed QA stats onto live items without changing run status."""
    warnings: list[str] = []
    manifest = _optional_manifest(Path(out_dir) / "manifest.json", warnings)
    if manifest is None:
        return state
    attempts = list(manifest.get("attempts") or [])
    for item in state.get("items") or []:
        if not isinstance(item, dict):
            continue
        latest = _latest_attempt(attempts, str(item.get("id")))
        stats = _qa_stats(latest)
        if stats:
            item["qa_stats"] = stats
        warnings = []
        if latest:
            warnings = list(latest.get("warnings") or (stats or {}).get("warnings") or [])
        if warnings:
            item["qa_warnings"] = warnings
        if item.get("status") == "failed" and latest:
            details = latest.get("failure_details") or latest.get("failure_codes") or []
            if details and (not item.get("error") or item.get("error") in {"render failed", "failed"}):
                item["error"] = ", ".join(str(c) for c in details)
        if latest:
            measured = _measured_duration_s(latest)
            if measured is not None and item.get("measured_duration_s") is None:
                item["measured_duration_s"] = measured
    return state


def _probe_clip_duration_s(path: Path) -> float | None:
    try:
        from opsis.qa import probe_video

        probe = probe_video(path)
    except Exception:  # noqa: BLE001
        return None
    if probe.get("duration_s") is None:
        return None
    try:
        return float(probe["duration_s"])
    except (TypeError, ValueError):
        return None


def _measured_duration_s(attempt: dict[str, Any] | None) -> float | None:
    if not isinstance(attempt, dict):
        return None
    probe = attempt.get("qa_probe")
    if isinstance(probe, dict) and probe.get("duration_s") is not None:
        try:
            return float(probe["duration_s"])
        except (TypeError, ValueError):
            return None
    return None


def _render_seconds(
    shot_attempts: list[dict[str, Any]],
    metrics_shots: list[Any] | None = None,
    shot_id: str | None = None,
) -> float | None:
    walls: list[float] = []
    for attempt in shot_attempts:
        if attempt.get("wall_s") is None:
            continue
        try:
            walls.append(float(attempt["wall_s"]))
        except (TypeError, ValueError):
            continue
    if walls:
        return round(sum(walls), 3)
    if not metrics_shots or not shot_id:
        return None
    metric_walls: list[float] = []
    for entry in metrics_shots:
        if not isinstance(entry, dict) or str(entry.get("shot_id")) != shot_id:
            continue
        if entry.get("wall_s") is None:
            continue
        try:
            metric_walls.append(float(entry["wall_s"]))
        except (TypeError, ValueError):
            continue
    if not metric_walls:
        return None
    return round(sum(metric_walls), 3)


def load_state(
    input_path: str | Path,
    out_dir: str | Path | None = None,
    *,
    step: str = "produce",
    profile: str | None = None,
    backend: str | None = None,
) -> dict[str, Any]:
    source = Path(input_path)
    board, storyboard_path, job = _load_input(source)
    from opsis.storyboard import prepare_board

    board, _persona_report = prepare_board(board, storyboard_dir=storyboard_path.parent)
    shots_by_id = {str(shot["id"]): shot for shot in board["shots"]}
    project_dir = storyboard_path.parent
    renders = Path(out_dir).resolve() if out_dir is not None else (project_dir / "renders")
    warnings: list[str] = []
    key_manifest_path = project_dir / "keyframes" / "manifest.json"
    render_manifest_path = renders / "manifest.json"
    key_manifest = _optional_manifest(key_manifest_path, warnings)
    render_manifest = _optional_manifest(render_manifest_path, warnings)

    items: list[dict[str, Any]] = []
    view_keyframes = step == "keyframes"
    from opsis.scenes import group_scenes, is_continuation_shot, scene_for_shot

    scene_records = (render_manifest or {}).get("scenes") if isinstance((render_manifest or {}).get("scenes"), dict) else {}
    for shot in board["shots"]:
        sid = str(shot["id"])
        if not view_keyframes and is_continuation_shot(shot):
            continue
        scene = scene_for_shot(board, sid)
        item = make_item(
            sid,
            label=sid,
            section=str(shot.get("mode") or "i2v"),
            stage="keyframes" if view_keyframes else "produce",
            duration_s=(scene["duration_s"] if scene and scene.get("chained") and not view_keyframes else shot.get("duration_s")),
            seed=shot.get("seed"),
        )
        if scene and scene.get("chained") and not view_keyframes:
            rec = scene_records.get(sid) if isinstance(scene_records, dict) else None
            segs = (rec or {}).get("segments") if isinstance(rec, dict) else None
            planned = 0
            try:
                from opsis.scenes import plan_scene_segments

                planned_backend = _backend(backend, render_manifest, job)
                planned_quality = (render_manifest or {}).get("quality") or "draft"
                planned = len(plan_scene_segments(
                    scene, quality=str(planned_quality), backend=planned_backend, board=board,
                ))
            except Exception:  # noqa: BLE001
                planned = 0
            total = int((rec or {}).get("segment_count") or planned or len(scene["shot_ids"]))
            done = 0
            if isinstance(segs, list):
                done = sum(1 for s in segs if isinstance(s, dict) and s.get("status") == "passed")
            current = min(total, done + (0 if done >= total else 1))
            item["segment_count"] = total
            item["segment_index"] = current if done < total else total
            item["segment_progress"] = f"seg {item['segment_index']}/{total}"
            item["scene_shot_ids"] = list(scene["shot_ids"])
        key_records = (key_manifest or {}).get("keyframes") if key_manifest else None
        key_rec = key_records.get(sid) if isinstance(key_records, dict) else None
        if isinstance(key_rec, dict) and isinstance(key_rec.get("prop_qa"), dict):
            item["prop_qa"] = key_rec["prop_qa"]
        if view_keyframes:
            records = key_records
            rec = key_rec
            skipped = set(str(x) for x in ((key_manifest or {}).get("skipped") or []))
            if isinstance(rec, dict):
                status = rec.get("status")
                if status == "passed":
                    item["status"] = "reused" if sid in skipped else "passed"
                elif status == "failed":
                    item["status"] = "failed"
                    item["error"] = rec.get("error")
                if rec.get("generation") is not None:
                    item["attempt"] = rec.get("generation")
                if rec.get("seed") is not None:
                    item["seed"] = rec.get("seed")
                artifact = _resolve_against(rec.get("output"), key_manifest_path.parent)
                item["artifact"] = _abs(artifact) if artifact is not None else None
        else:
            attempts = list((render_manifest or {}).get("attempts") or [])
            latest = _latest_attempt(attempts, sid)
            shot_attempts = _shot_attempts(attempts, sid)
            metrics_shots = ((render_manifest or {}).get("metrics") or {}).get("shots")
            if latest:
                if latest.get("attempt") is not None:
                    item["attempt"] = latest.get("attempt")
                if latest.get("seed") is not None:
                    item["seed"] = latest.get("seed")
            selected = ((render_manifest or {}).get("selected_clips") or {}).get(sid)
            status = None
            output = None
            if isinstance(selected, dict):
                status = selected.get("status")
                output = selected.get("output")
                if status == "passed":
                    item["status"] = "passed"
                elif status == "failed":
                    item["status"] = "failed"
                elif status == "missing":
                    item["status"] = "queued"
            elif latest:
                if latest.get("status") in {"passed", "failed"}:
                    item["status"] = latest.get("status")
                output = latest.get("output")
            if (
                item["status"] == "passed"
                and latest
                and latest.get("backend_detail") == "reused existing clip"
            ):
                item["status"] = "reused"
            failed_shots = {str(x) for x in ((render_manifest or {}).get("failed_shots") or [])}
            if sid in failed_shots:
                item["status"] = "failed"
            if item["status"] == "failed":
                details = (latest or {}).get("failure_details") or (latest or {}).get("failure_codes") or []
                item["error"] = ", ".join(str(c) for c in details) if details else "render failed"
            artifact = _resolve_against(output, render_manifest_path.parent) if output else None
            item["artifact"] = _abs(artifact) if artifact is not None else None
            measured = _measured_duration_s(latest)
            if measured is None:
                for prior in reversed(shot_attempts):
                    measured = _measured_duration_s(prior)
                    if measured is not None:
                        break
            if artifact is not None and Path(artifact).is_file():
                probed = _probe_clip_duration_s(Path(artifact))
                if probed is not None:
                    measured = probed
            item["measured_duration_s"] = measured
            stats = _qa_stats(latest)
            if stats is None:
                for prior in reversed(shot_attempts):
                    stats = _qa_stats(prior)
                    if stats is not None:
                        break
            if stats:
                item["qa_stats"] = stats
            qa_warnings = list((latest or {}).get("warnings") or (stats or {}).get("warnings") or [])
            if qa_warnings:
                item["qa_warnings"] = qa_warnings
            fallback = (latest or {}).get("model_fallback")
            if isinstance(fallback, dict) and fallback:
                item["model_fallback"] = fallback
            if item["status"] != "reused":
                item["render_s"] = _render_seconds(
                    shot_attempts,
                    metrics_shots if isinstance(metrics_shots, list) else None,
                    sid,
                )
        if item["status"] in {"passed", "reused"}:
            artifact_path = Path(item["artifact"]) if item.get("artifact") else None
            if artifact_path is None or not artifact_path.is_file():
                item["status"] = "queued"
                item["artifact"] = None
                warnings.append(f"{sid} artifact is missing on disk")
        shot = shots_by_id.get(sid) or {}
        if view_keyframes and item["status"] in {"passed", "reused"}:
            from opsis.staleness import keyframe_is_stale

            image = project_dir / "keyframes" / f"{sid}.png"
            if keyframe_is_stale(shot, board, key_rec if isinstance(key_rec, dict) else None, image):
                item["status"] = "stale"
        elif not view_keyframes and item["status"] in {"passed", "reused"}:
            from opsis.staleness import clip_is_stale

            selected = ((render_manifest or {}).get("selected_clips") or {}).get(sid)
            record = selected if isinstance(selected, dict) else None
            quality = (render_manifest or {}).get("quality")
            if clip_is_stale(shot, board, record, storyboard_dir=project_dir, quality=quality if isinstance(quality, str) else None):
                item["status"] = "stale"
        items.append(item)

    key_items = items if view_keyframes else [
        make_item(str(shot["id"]), stage="keyframes") for shot in board["shots"]
    ]
    if not view_keyframes:
        # Recompute keyframe step from the keyframe manifest independently.
        key_items = []
        for shot in board["shots"]:
            sid = str(shot["id"])
            item = make_item(sid, stage="keyframes")
            records = (key_manifest or {}).get("keyframes") if key_manifest else None
            rec = records.get(sid) if isinstance(records, dict) else None
            skipped = set(str(x) for x in ((key_manifest or {}).get("skipped") or []))
            if isinstance(rec, dict):
                if rec.get("status") == "passed":
                    item["status"] = "reused" if sid in skipped else "passed"
                elif rec.get("status") == "failed":
                    item["status"] = "failed"
            if item["status"] in {"passed", "reused"}:
                from opsis.staleness import keyframe_is_stale

                image = project_dir / "keyframes" / f"{sid}.png"
                shot = shots_by_id.get(sid) or {}
                if keyframe_is_stale(shot, board, rec if isinstance(rec, dict) else None, image):
                    item["status"] = "stale"
            key_items.append(item)

    produce_items = items if not view_keyframes else []
    if view_keyframes:
        produce_items = []
        for shot in board["shots"]:
            sid = str(shot["id"])
            item = make_item(sid, stage="produce")
            selected = ((render_manifest or {}).get("selected_clips") or {}).get(sid)
            if isinstance(selected, dict):
                if selected.get("status") == "passed":
                    item["status"] = "passed"
                elif selected.get("status") == "failed":
                    item["status"] = "failed"
            if item["status"] == "passed":
                from opsis.staleness import clip_is_stale

                shot = shots_by_id.get(sid) or {}
                quality = (render_manifest or {}).get("quality")
                if clip_is_stale(
                    shot,
                    board,
                    selected if isinstance(selected, dict) else None,
                    storyboard_dir=project_dir,
                    quality=quality if isinstance(quality, str) else None,
                ):
                    item["status"] = "stale"
            produce_items.append(item)

    active_manifest = key_manifest if view_keyframes else render_manifest
    active_manifest_path = key_manifest_path if view_keyframes else render_manifest_path
    contact = None
    if isinstance((active_manifest or {}).get("outputs"), dict):
        raw = active_manifest["outputs"].get("contact_sheet")
        resolved = _resolve_against(raw, active_manifest_path.parent) if isinstance(raw, str) else None
        if resolved is not None:
            contact = _abs(resolved)
    if contact is None:
        beside = active_manifest_path.parent / "contact-sheet.jpg"
        if beside.is_file():
            contact = _abs(beside)
    final = renders / "final.mp4"
    assemble_status = "queued"
    if final.is_file() and (render_manifest or {}).get("status") in {"passed", "best_effort"}:
        assemble_status = "passed"

    steps = []
    statuses = {
        "storyboard": "passed",
        "keyframes": _aggregate(key_manifest, key_items if view_keyframes else key_items),
        "produce": _aggregate(render_manifest, produce_items if not view_keyframes else produce_items),
        "assemble": assemble_status,
    }
    # When viewing produce, keyframe aggregation should still use keyframe items.
    if not view_keyframes:
        statuses["keyframes"] = _aggregate(key_manifest, key_items)
        statuses["produce"] = _aggregate(render_manifest, items)
    else:
        statuses["keyframes"] = _aggregate(key_manifest, items)
        statuses["produce"] = _aggregate(render_manifest, produce_items)

    for number, sid, label in STEP_DEFS:
        steps.append({"number": number, "id": sid, "label": label, "status": statuses[sid]})

    quality = (render_manifest or {}).get("quality")
    if quality not in VALID_QUALITY:
        quality = "draft"
    artifacts = {
        "manifest": _abs(active_manifest_path) if active_manifest_path.is_file() else None,
        "contact_sheet": contact,
        "prop_review": _abs(project_dir / "keyframes" / "prop-review.png") if (project_dir / "keyframes" / "prop-review.png").is_file() else None,
        "final": _abs(final) if final.is_file() else None,
        "review": contact,
        "history": [],
    }
    state = make_state(
        {
            "name": project_dir.name,
            "input": _abs(source if job is None else source),
            "out_dir": _abs(renders),
            "hardware_profile": _hardware_profile(profile, render_manifest, board),
        },
        steps,
        items,
        step if step in {s[1] for s in STEP_DEFS} else "produce",
        artifacts=artifacts,
        options={
            "backend": _backend(backend, render_manifest, job),
            "quality": quality,
            "allow_best_effort": bool((render_manifest or {}).get("allow_best_effort")),
        },
        warnings=warnings,
    )
    # project.input should be the path the user opened.
    state["project"]["input"] = _abs(source)
    return validate_state(state)
