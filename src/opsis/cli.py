"""Opsis command line."""

from __future__ import annotations

from opsis.backends import is_real_backend

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

from opsis.assemble import assemble_video
from opsis.provenance import safe_relpath
from opsis.doctor import format_doctor, run_doctor
from opsis.hardware import HardwareError, format_profiles, profiles_report
from opsis.qa import collect_qa_stats, evaluate_shot, format_qa_stats, set_qa_cli_overrides
from opsis.qa_loop import MissingKeyframeError, ShotSelectionError, produce, resolve_shot_id
from opsis.schema import SchemaError, load_json, validate_job, validate_storyboard
from opsis.personas import PersonaError, import_persona, list_personas, public_persona, pull_persona, resolve_persona
from opsis.storyboard import build_storyboard


def _positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("--test must be a positive integer") from exc
    if number <= 0:
        raise argparse.ArgumentTypeError("--test must be a positive integer")
    return number


def _qa_bar_overrides(args: argparse.Namespace) -> dict[str, float]:
    mapping = {
        "frozen_motion": getattr(args, "frozen_motion", None),
        "frozen_motion_lipsync": getattr(args, "frozen_motion_lipsync", None),
        "frozen_motion_slow": getattr(args, "frozen_motion_slow", None),
        "low_motion": getattr(args, "low_motion", None),
        "low_motion_lipsync": getattr(args, "low_motion_lipsync", None),
        "low_motion_slow": getattr(args, "low_motion_slow", None),
    }
    return {key: float(value) for key, value in mapping.items() if value is not None}


def _apply_qa_bars(args: argparse.Namespace) -> None:
    set_qa_cli_overrides(_qa_bar_overrides(args))


def _add_qa_bar_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--frozen-motion", type=float, default=None, help="Hard-fail motion bar for normal shots (default 0.30)")
    parser.add_argument("--frozen-motion-lipsync", type=float, default=None, help="Hard-fail motion bar for lip-sync shots (default 0.15)")
    parser.add_argument("--frozen-motion-slow", type=float, default=None, help="Hard-fail motion bar for slow/still shots (default 0.20)")
    parser.add_argument("--low-motion", type=float, default=None, help="LOW_MOTION warning bar for normal shots (default 0.80)")
    parser.add_argument("--low-motion-lipsync", type=float, default=None, help="LOW_MOTION warning bar for lip-sync shots (default 0.80)")
    parser.add_argument("--low-motion-slow", type=float, default=None, help="LOW_MOTION warning bar for slow/still shots (default 0.80)")


_CURRENT_ARGV: list[str] = []


def _print(payload: Any, as_json: bool) -> None:
    if as_json:
        from opsis.paths import attach_human_fields

        print(json.dumps(attach_human_fields(payload, _CURRENT_ARGV), indent=2))
    elif isinstance(payload, dict) and "text" in payload:
        print(payload["text"])
    else:
        print(json.dumps(payload, indent=2))


def _repo_root() -> Path:
    here = Path(__file__).resolve()
    for parent in [Path.cwd(), *here.parents]:
        if (parent / "bootstrap.sh").exists():
            return parent
    return Path.cwd()


def cmd_doctor(args: argparse.Namespace) -> int:
    try:
        report = run_doctor(
            install_dir=args.install_dir,
            ollama_url=args.ollama_url,
            profile=args.profile,
            gpu=args.gpu,
            storyboard=getattr(args, "storyboard", None),
        )
    except HardwareError as exc:
        payload = {"ok": False, "error": str(exc), "next_actions": ["Run opsis profiles to list profiles and detected GPUs."]}
        _print(payload, args.json)
        return 2
    if args.json:
        _print(report, True)
    else:
        print(format_doctor(report))
    return 0 if report.get("ok") else 1


def cmd_bootstrap(args: argparse.Namespace) -> int:
    script = _repo_root() / "bootstrap.sh"
    if not script.exists():
        payload = {"ok": False, "error": "bootstrap.sh not found", "next_actions": ["Run ./bootstrap.sh from the Opsis checkout."]}
        _print(payload, True if args.json else False)
        return 2
    cmd = ["bash", str(script)]
    if args.profile:
        cmd.extend(["--profile", args.profile])
    if args.gpu is not None:
        cmd.extend(["--gpu", str(args.gpu)])
    if args.list_profiles:
        cmd.append("--list-profiles")
    if args.dry_run:
        cmd.append("--dry-run")
    if args.skip_models:
        cmd.append("--skip-models")
    if args.install_dir:
        cmd.extend(["--install-dir", args.install_dir])
    proc = subprocess.run(cmd, check=False)
    return proc.returncode


def cmd_profiles(args: argparse.Namespace) -> int:
    try:
        report = profiles_report(profile=args.profile, gpu=args.gpu, use_config=True)
    except HardwareError as exc:
        payload = {"ok": False, "error": str(exc), "next_actions": ["Pass a known --profile and a detected --gpu index."]}
        _print(payload, args.json)
        return 2
    if args.json:
        _print(report, True)
    else:
        print(format_profiles(report))
    return 0


def cmd_storyboard(args: argparse.Namespace) -> int:
    try:
        board = build_storyboard(
            melos_manifest=args.melos_manifest,
            audio=args.audio,
            lyrics=args.lyrics,
            beats_path=args.beats,
            profile=args.profile,
            fps=args.fps,
            seed=args.seed,
            style_prompt=args.style_prompt,
            lip_sync_vocals=args.lip_sync_vocals,
            base_dir=Path(args.out).parent if args.out else None,
        )
    except (ValueError, SchemaError, OSError) as exc:
        payload = {"ok": False, "error": str(exc), "next_actions": ["Pass --melos-manifest or --audio with a readable duration."]}
        _print(payload, args.json)
        return 2
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(board, indent=2) + "\n", encoding="utf-8")
    payload = {"ok": True, "out": out.name, "shot_count": len(board["shots"]), "duration_s": board["duration_s"], "storyboard": board}
    _print(payload, args.json)
    return 0


def cmd_qa(args: argparse.Namespace) -> int:
    _apply_qa_bars(args)
    expected_duration = args.duration
    width = args.width
    height = args.height
    fps = args.fps
    if args.storyboard:
        board = validate_storyboard(load_json(args.storyboard))
        width = width or board["width"]
        height = height or board["height"]
        fps = fps or board["fps"]
        if args.shot:
            match = next((s for s in board["shots"] if s["id"] == args.shot), None)
            if match and expected_duration is None:
                expected_duration = match["duration_s"]
    report = evaluate_shot(
        args.video,
        expected_duration_s=expected_duration,
        expected_width=width,
        expected_height=height,
        expected_fps=fps,
    )
    _print(report, args.json)
    return 0 if report.get("ok") else 1


def _qa_stats_expectations(
    shot: dict[str, Any],
    board: dict[str, Any],
    manifest: dict[str, Any] | None,
) -> dict[str, Any]:
    backend = str((manifest or {}).get("backend") or "")
    quality = (manifest or {}).get("quality")
    if is_real_backend(backend):
        from opsis.backends import wangp_qa_expectations

        return wangp_qa_expectations(shot, board, quality if isinstance(quality, str) else None)
    return {
        "expected_duration_s": float(shot["duration_s"]),
        "expected_width": int(board["width"]),
        "expected_height": int(board["height"]),
        "expected_fps": float(board["fps"]),
    }


def _qa_stats_clip(sid: str, out_dir: Path, manifest: dict[str, Any] | None) -> Path | None:
    selected = ((manifest or {}).get("selected_clips") or {}).get(sid)
    if isinstance(selected, dict) and selected.get("output"):
        found = _resolve_manifest_output(str(selected["output"]), out_dir, out_dir)
        if found is not None:
            return found
    if manifest:
        latest = None
        for attempt in manifest.get("attempts") or []:
            if isinstance(attempt, dict) and str(attempt.get("shot_id")) == sid:
                if latest is None or int(attempt.get("attempt") or 0) >= int(latest.get("attempt") or 0):
                    latest = attempt
        if latest and latest.get("output"):
            found = _resolve_manifest_output(str(latest["output"]), out_dir, out_dir)
            if found is not None:
                return found
    return _latest_attempt_clip(sid, out_dir)


def cmd_qa_stats(args: argparse.Namespace) -> int:
    _apply_qa_bars(args)
    try:
        board = validate_storyboard(load_json(args.storyboard))
    except (SchemaError, OSError, ValueError, json.JSONDecodeError) as exc:
        payload = {"ok": False, "error": str(exc), "next_actions": ["Pass a valid shots.json storyboard."]}
        _print(payload, True if args.json else False)
        return 2
    storyboard = Path(args.storyboard).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve() if args.out_dir else (storyboard.parent / "renders")
    from opsis.contact_sheet import read_manifest

    manifest = read_manifest(out_dir / "manifest.json") or None
    shots = list(board["shots"])
    if args.shot:
        resolved = resolve_shot_id(str(args.shot), shots)
        if resolved is None:
            payload = {
                "ok": False,
                "error": f"unknown shot id: {args.shot}",
                "next_actions": ["Pass --shot with a known shot id, for example shot-001 or 001."],
            }
            _print(payload, True if args.json else False)
            return 2
        shots = [shot for shot in shots if str(shot["id"]) == resolved]
    results: list[dict[str, Any]] = []
    failed = False
    lines: list[str] = []
    for shot in shots:
        sid = str(shot["id"])
        clip = _qa_stats_clip(sid, out_dir, manifest)
        if clip is None:
            failed = True
            entry = {
                "id": sid,
                "ok": False,
                "clip": None,
                "failure_codes": ["INVALID_VIDEO"],
                "qa_stats": {},
                "text": f"{sid}  missing clip",
            }
            results.append(entry)
            lines.append(entry["text"])
            continue
        report = evaluate_shot(clip, shot=shot, **_qa_stats_expectations(shot, board, manifest))
        stats = collect_qa_stats(report, shot)
        ok = bool(report.get("ok"))
        if not ok:
            failed = True
        codes = list(report.get("failure_details") or report.get("failure_codes") or [])
        warnings = list(report.get("warning_codes") or [])
        if ok and warnings:
            status = "passed, " + ", ".join(str(c) for c in warnings)
        elif ok:
            status = "passed"
        else:
            status = ", ".join(str(c) for c in codes) or "failed"
        stats_text = format_qa_stats(stats)
        text = f"{sid}  {status}"
        if stats_text:
            text += "\n" + stats_text
        entry = {
            "id": sid,
            "ok": ok,
            "clip": clip.name,
            "failure_codes": list(report.get("failure_codes") or []),
            "failure_details": codes,
            "warning_codes": warnings,
            "qa_stats": stats,
            "text": text,
        }
        results.append(entry)
        lines.append(text)
    payload = {
        "ok": not failed,
        "out_dir": out_dir.name,
        "shots": results,
        "text": "\n\n".join(lines) if lines else "no shots",
    }
    _print(payload, args.json)
    return 0 if not failed else 1


def _resolve_produce_inputs(args: argparse.Namespace) -> tuple[Path, str, int, Path | None]:
    target = Path(args.input)
    raw_backend = args.backend
    max_attempts = args.max_attempts
    audio = Path(args.audio) if args.audio else None
    
    # Handle --backend auto: resolves to config render_backend else wangp-cli (never mock)
    def _resolve_backend(raw: str | None) -> str:
        if raw == "auto":
            from opsis.hardware import load_config, config_path
            saved = load_config() or {}
            rendered = saved.get("render_backend")
            if not is_real_backend(rendered):
                return rendered  # allow mock or unknown backends
            # auto -> wangp-cli (default for GPU profiles)
            return "wangp-cli"
        # Explicit --backend <name> always wins
        if raw is not None:
            return raw
        # Omitted --backend: use mock as legacy default (until job or config specifies otherwise)
        return "mock"
    
    backend = _resolve_backend(raw_backend)
    
    if target.suffix == ".json":
        doc = load_json(target)
        if isinstance(doc, dict) and doc.get("schema") == "opsis-job/1":
            job = validate_job(doc)
            storyboard = Path(job["storyboard"])
            if not storyboard.is_absolute():
                storyboard = target.parent / storyboard
            # Job backend overrides auto resolution unless --backend explicit is set
            if raw_backend is None:
                backend = job.get("backend", backend)  # keep resolved or job default
            if args.max_attempts is None:
                max_attempts = int(job.get("max_attempts", 3))
            if audio is None and job.get("audio"):
                audio = Path(job["audio"])
                if not audio.is_absolute():
                    audio = target.parent / audio
            return storyboard, backend, int(max_attempts or 3), audio
    return target, backend, int(max_attempts or 3), audio


def cmd_prop_pilot(args: argparse.Namespace) -> int:
    from opsis.prop_pilot import main as prop_pilot_main

    argv = [
        args.storyboard,
        "--shots", args.shots,
        "--seeds", args.seeds,
        "--out-dir", args.out_dir,
        "--backend", args.backend,
    ]
    return prop_pilot_main_with(argv)


def prop_pilot_main_with(argv: list[str]) -> int:
    import sys
    from opsis.prop_pilot import main as prop_pilot_main

    old = sys.argv
    try:
        sys.argv = ["opsis-prop-pilot", *argv]
        return prop_pilot_main()
    finally:
        sys.argv = old


def cmd_craft_stats(args: argparse.Namespace) -> int:
    from opsis.craft_stats import craft_stats

    try:
        board = validate_storyboard(load_json(args.storyboard))
    except (SchemaError, OSError, ValueError, json.JSONDecodeError) as exc:
        payload = {"ok": False, "error": str(exc), "next_actions": ["Pass a valid shots.json storyboard."]}
        _print(payload, True if args.json else False)
        return 2
    payload = craft_stats(
        board,
        anchor_set=args.anchor_set,
        beat_tolerance_s=args.beat_tolerance,
    )
    _print(payload, args.json)
    return 0


def cmd_lint(args: argparse.Namespace) -> int:
    from opsis.continuity import lint_storyboard, lint_warnings

    try:
        board = validate_storyboard(load_json(args.storyboard))
    except (SchemaError, OSError, ValueError, json.JSONDecodeError) as exc:
        payload = {"ok": False, "error": str(exc), "errors": [str(exc)], "next_actions": ["Pass a valid shots.json storyboard."]}
        _print(payload, True if args.json else False)
        return 2
    storyboard_dir = Path(args.storyboard).expanduser().resolve().parent
    errors = lint_storyboard(board, storyboard_dir=storyboard_dir)
    from opsis.continuity import prop_limit_advisories

    warnings_found = lint_warnings(board, storyboard_dir=storyboard_dir)
    warnings_found.extend(prop_limit_advisories(board, storyboard_dir=storyboard_dir))
    lines = list(errors)
    lines.extend(f"warning: {item}" for item in warnings_found)
    if not lines:
        text = "lint passed"
    else:
        text = "\n".join(lines)
    payload = {
        "ok": not errors,
        "errors": errors,
        "warnings": warnings_found,
        "text": text,
    }
    _print(payload, args.json)
    return 0 if not errors else 1


def cmd_scene(args: argparse.Namespace) -> int:
    from opsis.scenes import SceneError, atomic_write_json, list_scenes, merge_shots

    try:
        board = validate_storyboard(load_json(args.storyboard))
    except (SchemaError, OSError, ValueError, json.JSONDecodeError) as exc:
        payload = {"ok": False, "error": str(exc), "next_actions": ["Pass a valid shots.json storyboard."]}
        _print(payload, True if args.json else False)
        return 2
    if args.scene_action == "list":
        rows = list_scenes(board)
        lines = []
        for row in rows:
            lines.append(
                f"{row['id']}  {','.join(row['shot_ids'])}  "
                f"{row['start_s']:.3f}-{row['end_s']:.3f}s  {row['duration_s']:.3f}s"
            )
        payload = {
            "ok": True,
            "scenes": rows,
            "text": "\n".join(lines) if lines else "no chained scenes",
        }
        _print(payload, args.json)
        return 0
    tokens = [part.strip() for part in str(args.shots or "").split(",") if part.strip()]
    try:
        merged, warnings = merge_shots(board, tokens)
    except (SceneError, SchemaError) as exc:
        payload = {"ok": False, "error": str(exc), "next_actions": ["Pass consecutive shot ids, for example --shots 012,013."]}
        _print(payload, True if args.json else False)
        return 2
    path = Path(args.storyboard)
    if not args.dry_run:
        atomic_write_json(path, merged)
    payload = {
        "ok": True,
        "dry_run": bool(args.dry_run),
        "out": path.name,
        "scenes": list_scenes(merged),
        "warnings": warnings,
        "text": (
            ("dry-run: " if args.dry_run else "")
            + f"merged {','.join(tokens)} into scene {list_scenes(merged)[-1]['id']}"
            + (("; " + "; ".join(warnings)) if warnings else "")
        ),
    }
    _print(payload, args.json)
    return 0


def cmd_requalify(args: argparse.Namespace) -> int:
    from opsis.requalify import RequalifyError, requalify_shots

    _apply_qa_bars(args)
    shot_ids = None
    if args.shot:
        shot_ids = list(args.shot)
    try:
        out_dir = Path(args.out_dir).expanduser().resolve() if args.out_dir else (Path(args.storyboard).expanduser().resolve().parent / "renders")
        payload = requalify_shots(
            args.storyboard,
            out_dir,
            shot_ids=shot_ids,
            dry_run=bool(args.dry_run),
        )
    except ShotSelectionError as exc:
        _print({"ok": False, "error": str(exc), "next_actions": ["Pass --shot with a known shot id."]}, True if args.json else False)
        return 2
    except RequalifyError as exc:
        _print({"ok": False, "error": str(exc), "next_actions": ["Wait until the render worker has stopped, then rerun opsis requalify."]}, True if args.json else False)
        return 2
    except (SchemaError, OSError, ValueError, json.JSONDecodeError) as exc:
        _print({"ok": False, "error": str(exc), "next_actions": ["Pass a valid shots.json and an --out-dir that already has manifest.json."]}, True if args.json else False)
        return 2
    _print(payload, args.json)
    if payload.get("failed_shots"):
        return 1
    return 0


def cmd_produce(args: argparse.Namespace) -> int:
    _apply_qa_bars(args)
    try:
        storyboard, backend, max_attempts, audio = _resolve_produce_inputs(args)
        if args.test is not None and args.shots:
            payload = {
                "ok": False,
                "error": "--test and --shots cannot be used together",
                "next_actions": ["Pass either --test or --shots, not both."],
            }
            _print(payload, args.json)
            return 2
        resolved_out_dir = Path(args.out_dir) if args.out_dir else (Path(storyboard).resolve().parent / "renders")
        if (args.resume or args.rerender is not None) and not args.backend:
            # Continue with the backend that made the existing clips.
            from opsis.contact_sheet import read_manifest

            doc = load_json(Path(args.input))
            is_job = isinstance(doc, dict) and doc.get("schema") == "opsis-job/1"
            previous = read_manifest(resolved_out_dir / "manifest.json")
            if not is_job and previous.get("backend") in {"mock", "wangp-cli", "wangp-mcp", "comfyui"}:
                backend = str(previous["backend"])
        from opsis.distributed_cli import validate_render_flags

        validate_render_flags(args)
        if args.gpus is not None:
            from opsis.distributed import run_multi_gpu

            if args.rerender is not None and (args.test is not None or args.shots):
                raise ShotSelectionError("--rerender cannot be used together with --test or --shots")
            if not getattr(args, "allow_t2v_fallback", False):
                from opsis.keyframes import missing_keyframe_error, missing_keyframe_ids
                from opsis.storyboard import prepare_board

                board_path = Path(storyboard)
                board = validate_storyboard(load_json(board_path))
                board, _ = prepare_board(board, storyboard_dir=board_path.resolve().parent)
                missing = missing_keyframe_ids(board, board_path.resolve().parent)
                if missing:
                    raise MissingKeyframeError(missing_keyframe_error(board_path, missing))
            manifest, code = run_multi_gpu(
                storyboard,
                resolved_out_dir,
                args.gpus,
                stage="video",
                backend_name=backend,
                profile=args.profile,
                audio=audio,
                quality=args.quality,
                shot_ids=args.shots,
                test_count=args.test,
                persona=args.persona,
                look=args.look,
                max_attempts=max_attempts,
                allow_best_effort=args.allow_best_effort,
                burn_lyrics=args.burn_lyrics,
                capable_only=args.capable_only,
                allow_5b_fallback=args.allow_5b_fallback,
                resume=args.resume,
                rerender=args.rerender,
                unload_ollama=not args.no_unload_ollama,
                ollama_url=args.ollama_url,
                restore_ollama=not args.no_restore_ollama,
            )
        else:
            manifest, code = produce(
                storyboard,
                resolved_out_dir,
                backend_name=backend,
                max_attempts=max_attempts,
                allow_best_effort=args.allow_best_effort,
                audio=audio,
                no_audio=bool(getattr(args, "no_audio", False)),
                unload_ollama=not args.no_unload_ollama,
                ollama_url=args.ollama_url,
                restore_ollama=not args.no_restore_ollama,
                profile=args.profile,
                gpu=args.gpu,
                test_count=args.test,
                shot_ids=args.shots,
                persona=args.persona,
                look=args.look,
                burn_lyrics=args.burn_lyrics,
                quality=args.quality,
                rerender=args.rerender,
                resume=args.resume,
                shard=args.shard,
                capable_only=args.capable_only,
                allow_5b_fallback=args.allow_5b_fallback,
                pilot=bool(getattr(args, "pilot", False)),
                allow_t2v_fallback=bool(getattr(args, "allow_t2v_fallback", False)),
            )
    except HardwareError as exc:
        payload = {"ok": False, "error": str(exc), "next_actions": ["Run opsis profiles and pass a detected --gpu index."]}
        _print(payload, args.json)
        return 2
    except PersonaError as exc:
        payload = {"ok": False, "error": str(exc), "next_actions": ["Run opsis persona list, or opsis persona pull <name>."]}
        _print(payload, args.json)
        return 2
    except ShotSelectionError as exc:
        payload = {"ok": False, "error": str(exc), "next_actions": ["Pass --test N or known shot ids with --shots."]}
        _print(payload, args.json)
        return 2
    except MissingKeyframeError as exc:
        _print(exc.payload, args.json)
        return 2
    except (SchemaError, ValueError, OSError, json.JSONDecodeError) as exc:
        payload = {"ok": False, "error": str(exc), "next_actions": ["Validate the storyboard or job JSON and rerun opsis produce."]}
        _print(payload, args.json)
        return 2
    if getattr(args, "pilot", False):
        from opsis.qa_loop import format_pilot_report

        report = manifest.get("pilot") if isinstance(manifest.get("pilot"), dict) else {}
        print(format_pilot_report(report), file=sys.stderr)
        if code == 0 and not args.yes:
            proceed = False
            if sys.stdin.isatty() and sys.stdout.isatty() and not args.json:
                answer = input("Continue the full storyboard now? [y/N] ").strip().lower()
                proceed = answer in {"y", "yes"}
            if not proceed:
                manifest = dict(manifest)
                manifest["pilot_confirmed"] = False
                manifest.setdefault("next_actions", [])
                if "Re-run with --resume after reviewing the pilot." not in manifest["next_actions"]:
                    manifest["next_actions"] = list(manifest.get("next_actions") or []) + [
                        "Re-run with --resume after reviewing the pilot."
                    ]
                _print(manifest, args.json)
                return code
            manifest, code = produce(
                storyboard,
                resolved_out_dir,
                backend_name=backend,
                max_attempts=max_attempts,
                allow_best_effort=args.allow_best_effort,
                audio=audio,
                no_audio=bool(getattr(args, "no_audio", False)),
                unload_ollama=not args.no_unload_ollama,
                ollama_url=args.ollama_url,
                restore_ollama=not args.no_restore_ollama,
                profile=args.profile,
                gpu=args.gpu,
                persona=args.persona,
                look=args.look,
                burn_lyrics=args.burn_lyrics,
                quality=args.quality,
                resume=True,
            )
        elif code == 0 and args.yes:
            manifest, code = produce(
                storyboard,
                resolved_out_dir,
                backend_name=backend,
                max_attempts=max_attempts,
                allow_best_effort=args.allow_best_effort,
                audio=audio,
                no_audio=bool(getattr(args, "no_audio", False)),
                unload_ollama=not args.no_unload_ollama,
                ollama_url=args.ollama_url,
                restore_ollama=not args.no_restore_ollama,
                profile=args.profile,
                gpu=args.gpu,
                persona=args.persona,
                look=args.look,
                burn_lyrics=args.burn_lyrics,
                quality=args.quality,
                resume=True,
            )
    _print(manifest, args.json)
    if manifest.get("partial"):
        if args.shard:
            k, n = (int(x) for x in args.shard.split("/"))
            count = len((manifest.get("shard") or {}).get("shot_ids") or [])
            label = f"shard {k}/{n}"
        else:
            count = len(manifest.get("selected_clips") or {})
            label = "capability-filtered render"
        state = "complete" if code == 0 else "finished with failures"
        print(
            f"[opsis] {label} {state} ({count} shots). Combine shots/ folders and shard receipts and run: "
            f"opsis assemble --storyboard {Path(storyboard)} --clips-dir <combined-dir>/shots --out final.mp4",
            file=sys.stderr,
        )
        return code
    try:
        from opsis.notify import fire_notification

        event = "job_done" if code == 0 else "job_failed"
        fire_notification(event, {
            "status": manifest.get("status"),
            "out_dir": str(resolved_out_dir),
            "failed_shots": manifest.get("failed_shots") or [],
        })
    except Exception:  # noqa: BLE001 - notify must not change produce exit
        pass
    if not args.json and (manifest.get("outputs") or {}).get("contact_sheet"):
        print(f"[opsis] contact sheet -> {(resolved_out_dir / manifest['outputs']['contact_sheet']).resolve()}", file=sys.stderr)
    if not args.json:
        out_abs = resolved_out_dir.resolve()
        final_video = (manifest.get("outputs") or {}).get("video")
        if code == 0 and final_video:
            print(f"[opsis] output -> {(out_abs / final_video).resolve()}", file=sys.stderr)
        else:
            first_err = ""
            for att in manifest.get("attempts") or []:
                if att.get("status") != "passed" and att.get("backend_detail"):
                    first_err = str(att["backend_detail"]).strip().splitlines()[-1][:160]
                    break
            suffix = f" ({first_err})" if first_err else ""
            print(f"[opsis] failed -> see {(out_abs / 'manifest.json').resolve()}{suffix}", file=sys.stderr)
    return code


_ATTEMPT_RE = re.compile(r"-a(\d+)\.mp4$")


def _find_produce_manifest(clips_dir: Path) -> Path | None:
    """Produce manifest for a clips dir: inside it, or beside it when given <renders>/shots."""
    for candidate in (clips_dir / "manifest.json", clips_dir.parent / "manifest.json"):
        if candidate.is_file():
            return candidate
    return None


def _resolve_manifest_output(output: str, clips_dir: Path, manifest_dir: Path) -> Path | None:
    raw = Path(output)
    options = [raw] if raw.is_absolute() else [
        manifest_dir / raw,
        clips_dir / raw,
        clips_dir.parent / raw,
        clips_dir / raw.name,
    ]
    for option in options:
        if option.is_file():
            return option
    return None


def _latest_attempt_clip(sid: str, clips_dir: Path) -> Path | None:
    """Newest rendered attempt shot-NNN-aK.mp4 (highest K), else any shot-NNN*.mp4."""
    candidates: list[Path] = []
    for folder in (clips_dir, clips_dir / "shots"):
        if folder.is_dir():
            candidates.extend(
                p for p in folder.glob(f"{sid}*.mp4")
                if p.is_file() and (p.name == f"{sid}.mp4" or p.name.startswith((f"{sid}-", f"{sid}_")))
            )
    if not candidates:
        return None
    attempts = []
    for path in candidates:
        match = _ATTEMPT_RE.search(path.name)
        if match and path.name.startswith(sid):
            attempts.append((int(match.group(1)), path.name, path))
    if attempts:
        return max(attempts)[2]
    return sorted(candidates)[-1]


def _shard_receipts(clips_dir: Path) -> tuple[Path, list[dict[str, Any]]]:
    for folder in (clips_dir, clips_dir.parent):
        found: list[dict[str, Any]] = []
        if folder.is_dir():
            for path in sorted(folder.glob("shard-*-of-*.json")):
                doc = load_json(path)
                if isinstance(doc, dict) and isinstance(doc.get("shard"), dict):
                    found.append(doc)
        if found:
            return folder, found
    return clips_dir, []


def select_assembly_clips(
    board: dict[str, Any],
    clips_dir: Path,
    *,
    allow_best_effort: bool = False,
) -> tuple[dict[str, Path], dict[str, str], str | None]:
    """Pick one clip per shot for opsis assemble.

    Preference per shot: the attempt that passed QA in the produce manifest;
    otherwise (best-effort runs) the last attempt the manifest recorded with a
    clip on disk; otherwise the highest-numbered shot-NNN-aK.mp4 on disk.
    Returns (clips, sources, refusal) where refusal is an error string or None.
    """
    clips: dict[str, Path] = {}
    sources: dict[str, str] = {}
    passed: dict[str, str] = {}
    last_recorded: dict[str, str] = {}
    authoritative: dict[str, Any] = {}
    manifest_dir = clips_dir
    manifest_in = _find_produce_manifest(clips_dir)
    if manifest_in is not None:
        manifest_dir = manifest_in.parent
        man = load_json(manifest_in)
        if man.get("status") == "failed" and not allow_best_effort:
            return {}, {}, "produce manifest status is failed"
        if isinstance(man.get("selected_clips"), dict):
            authoritative = man["selected_clips"]
        for attempt in man.get("attempts") or []:
            sid = attempt.get("shot_id")
            output = attempt.get("output")
            if not sid or not output:
                continue
            last_recorded[sid] = output
            if attempt.get("status") == "passed":
                passed[sid] = output
    if manifest_in is None:
        shard_dir, receipts = _shard_receipts(clips_dir)
        if receipts:
            manifest_dir = shard_dir
            for receipt in receipts:
                for sid, entry in (receipt.get("selected_clips") or {}).items():
                    previous = authoritative.get(sid)
                    if previous and previous.get("status") == "passed" and (entry or {}).get("status") != "passed":
                        continue
                    authoritative[sid] = entry
            bad = [
                str(shot["id"]) for shot in board["shots"]
                if str(shot["id"]) in authoritative
                and (authoritative[str(shot["id"])] or {}).get("status") != "passed"
            ]
            if bad and not allow_best_effort:
                return {}, {}, "shard receipt status is failed for: " + ", ".join(bad)
    for shot in board["shots"]:
        sid = shot["id"]
        if sid in authoritative:
            entry = authoritative[sid] or {}
            found = _resolve_manifest_output(str(entry["output"]), clips_dir, manifest_dir) if entry.get("output") else None
            if found is not None:
                clips[sid] = found
                sources[sid] = "manifest:passed" if entry.get("status") == "passed" else "manifest:last-attempt"
            continue
        if sid in passed:
            found = _resolve_manifest_output(passed[sid], clips_dir, manifest_dir)
            if found is not None:
                clips[sid] = found
                sources[sid] = "manifest:passed"
                continue
        if sid in last_recorded:
            found = _resolve_manifest_output(last_recorded[sid], clips_dir, manifest_dir)
            if found is not None:
                clips[sid] = found
                sources[sid] = "manifest:last-attempt"
                continue
        found = _latest_attempt_clip(sid, clips_dir)
        if found is not None:
            clips[sid] = found
            sources[sid] = "latest-attempt"
    from opsis.scenes import fill_scene_clips

    clips = fill_scene_clips(board, clips)
    return clips, sources, None


def cmd_assemble(args: argparse.Namespace) -> int:
    try:
        board = validate_storyboard(load_json(args.storyboard))
        clips_dir = Path(args.clips_dir)
        clips, sources, refusal = select_assembly_clips(
            board, clips_dir, allow_best_effort=args.allow_best_effort
        )
        if refusal:
            man_path = _find_produce_manifest(clips_dir)
            man = load_json(man_path) if man_path else {}
            payload = {
                "ok": False,
                "error": refusal,
                "next_actions": man.get("next_actions") or ["Rerun opsis produce until every shot passes QA."],
            }
            _print(payload, args.json)
            return 3
        from opsis.contact_sheet import read_manifest, relative_location
        from opsis.provenance import write_manifest

        source_manifest_path = _find_produce_manifest(clips_dir)
        source_manifest = read_manifest(source_manifest_path)
        failed = [
            sid for sid, source in sources.items()
            if source == "manifest:last-attempt"
        ]
        target_manifest = Path(args.manifest) if args.manifest else Path(args.out).with_name("manifest.json")
        from opsis.reuse import AudioResolveError, require_assembly_audio

        try:
            audio = require_assembly_audio(
                board,
                args.storyboard,
                explicit=args.audio,
                no_audio=bool(getattr(args, "no_audio", False)),
                previous=source_manifest,
                out_dir=Path(args.out).parent,
            )
        except AudioResolveError as exc:
            payload = {
                "ok": False,
                "error": str(exc),
                "next_actions": ["Pass --audio with the soundtrack, or --no-audio to export a silent video."],
            }
            _print(payload, args.json)
            return 2
        manifest = assemble_video(
            board,
            clips,
            args.out,
            audio=audio,
            manifest_path=args.manifest,
            burn_lyrics=args.burn_lyrics,
            failed_shots=failed,
            status="best_effort" if failed else "passed",
        )
        manifest["clip_sources"] = {
            sid: {"clip": safe_relpath(path, clips_dir if clips_dir in path.parents else path.parent), "source": sources.get(sid)}
            for sid, path in clips.items()
        }
        # Keep the production record when assembly rewrites the same manifest,
        # so a later --resume or --rerender still knows which clips won.
        if source_manifest_path is not None and source_manifest_path.resolve() == target_manifest.resolve():
            for key in (
                "attempts", "previous_attempts", "selected_clips", "preview", "quality",
                "burn_lyrics", "allow_best_effort", "run_settings", "attachments",
                "backend", "personas", "metrics",
            ):
                if key in source_manifest:
                    manifest[key] = source_manifest[key]
            manifest["storyboard"] = relative_location(Path(args.storyboard), target_manifest.parent)
            manifest["shot_order"] = [str(shot["id"]) for shot in board["shots"]]
            write_manifest({k: v for k, v in manifest.items() if k != "manifest_path"}, target_manifest)
    except (SchemaError, FileNotFoundError, RuntimeError, OSError, ValueError) as exc:
        from opsis.assemble import AssembleError

        payload = {"ok": False, "error": str(exc), "next_actions": ["Pass --clips-dir with one passing clip per shot."]}
        if isinstance(exc, AssembleError):
            payload["phase"] = exc.phase
            payload["error_tail"] = exc.tail
            payload["next_actions"] = [f"Assemble failed during {exc.phase}. Fix the cause and rerun opsis assemble."]
            if not args.json:
                print(f"Assemble failed during {exc.phase}", file=sys.stderr)
                if exc.tail:
                    print(exc.tail, file=sys.stderr)
        _print(payload, args.json)
        return 2
    if args.json:
        _print(manifest, True)
    else:
        summary = (manifest.get("assemble_summary") or {}).get("text") or manifest.get("summary")
        probe_check = (manifest.get("assemble_summary") or {}).get("probe_check")
        if summary:
            print(summary)
        if probe_check:
            print(probe_check)
        if not summary:
            _print(manifest, False)
    return 0


def cmd_contact_sheet(args: argparse.Namespace) -> int:
    from opsis.contact_sheet import _layout, make_contact_sheet, read_manifest
    from opsis.provenance import safe_relpath, write_manifest

    try:
        target = Path(args.target)
        dest = make_contact_sheet(
            target,
            out=args.out,
            cols=args.cols,
            tile_width=args.tile_width,
            storyboard=args.storyboard,
        )
        manifest_path = None
        if target.is_dir():
            _, _, manifest_path = _layout(target)
        else:
            candidate = target.parent / "manifest.json"
            if candidate.is_file() and target.name == "final.mp4":
                manifest_path = candidate
        if manifest_path is not None:
            manifest = read_manifest(manifest_path)
            if manifest:
                outputs = manifest.setdefault("outputs", {})
                if isinstance(outputs, dict):
                    outputs["contact_sheet"] = safe_relpath(dest, manifest_path.parent)
                    manifest.pop("contact_sheet_warning", None)
                    write_manifest(manifest, manifest_path)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        _print({"ok": False, "error": str(exc), "next_actions": ["Pass a renders directory, a keyframes directory, or an .mp4 file."]}, args.json)
        return 2
    payload = {"ok": True, "contact_sheet": str(dest), "text": f"[opsis] contact sheet -> {dest}"}
    _print(payload if not args.json else {"ok": True, "contact_sheet": str(dest)}, args.json)
    return 0


def cmd_keyframes(args: argparse.Namespace) -> int:
    from opsis.keyframes import generate_keyframes

    try:
        # Use job inputs if present, otherwise fall back to args
        storyboard, raw_backend, _, _ = _resolve_produce_inputs(args) if _is_job(args.input) else (Path(args.input), "mock", 0, None)
        
        out = Path(args.out_dir) if args.out_dir else Path(storyboard).resolve().parent / "keyframes"
        from opsis.distributed_cli import validate_render_flags
        
        validate_render_flags(args)
        
        # Resolve --backend auto to config render_backend else wangp-cli (never mock)
        def _resolve_backend(raw: str | None) -> str:
            if raw == "auto":
                from opsis.hardware import load_config
                saved = load_config() or {}
                rendered = saved.get("render_backend")
                if not is_real_backend(rendered):
                    return rendered  # allow mock or unknown backends
                return "wangp-cli"
            # Explicit --backend <name> always wins
            if raw is not None:
                return raw
            # Omitted --backend: use mock as legacy default
            return "mock"
        
        backend_name = _resolve_backend(raw_backend)
        if args.gpus is not None:
            from opsis.distributed import run_multi_gpu

            manifest, code = run_multi_gpu(
                storyboard,
                out,
                args.gpus,
                stage="keyframes",
                backend_name=backend_name,  # Use resolved backend
                profile=args.profile,
                shot_ids=args.shots,
                test_count=args.test,
                persona=args.persona,
                look=args.look,
                overwrite=args.overwrite,
                unload_ollama=not args.no_unload_ollama,
                ollama_url=args.ollama_url,
                restore_ollama=not args.no_restore_ollama,
            )
        else:
            manifest, code = generate_keyframes(
                storyboard,
                out,
                backend_name=backend_name,  # Use resolved backend
                shot_ids=args.shots,
                test_count=args.test,
                persona=args.persona,
                look=args.look,
                profile=args.profile,
                gpu=args.gpu,
                overwrite=args.overwrite,
                unload_ollama=not args.no_unload_ollama,
                ollama_url=args.ollama_url,
                restore_ollama=not args.no_restore_ollama,
                shard=args.shard,
                prop_qa=False if args.no_prop_qa else (True if args.prop_qa else None),
            )
    except HardwareError as exc:
        _print({"ok": False, "error": str(exc), "next_actions": ["Run opsis profiles and pass a detected --gpu index."]}, args.json)
        return 2
    except (SchemaError, PersonaError, ValueError, OSError, RuntimeError) as exc:
        _print({"ok": False, "error": str(exc), "next_actions": ["Check the storyboard and WanGP installation, then rerun opsis keyframes."]}, args.json)
        return 2
    if args.json:
        _print(manifest, True)
    else:
        print(
            f"[opsis] keyframes: {len(manifest.get('generated') or [])} generated, "
            f"{len(manifest.get('skipped') or [])} reused, "
            f"{len(manifest.get('failed_shots') or [])} failed -> {out}"
        )
        if (manifest.get("outputs") or {}).get("contact_sheet"):
            print(f"[opsis] contact sheet -> {out / manifest['outputs']['contact_sheet']}")
        if args.shard:
            print(
                f"[opsis] keyframe shard {args.shard} finished. Combine the shard image folders, then run: "
                f"opsis contact-sheet <combined-keyframes-dir> --storyboard {Path(storyboard)}"
            )
    return code


def _is_job(path: str) -> bool:
    doc = load_json(Path(path))
    return isinstance(doc, dict) and doc.get("schema") == "opsis-job/1"


def cmd_persona(args: argparse.Namespace) -> int:
    action = args.persona_action
    try:
        if action == "pull":
            payload = pull_persona(args.name, force=args.force)
        elif action == "import":
            payload = import_persona(args.source, persona_id=args.id, force=args.force)
        elif action == "list":
            items = list_personas()
            payload = {"ok": True, "personas": items}
            if not args.json:
                if not items:
                    print("No personas cached. Run: opsis persona pull claudia")
                for item in items:
                    looks = ", ".join(item["looks"]) or "-"
                    print(f"{item['id']}  ({item['location']})  looks: {looks}")
                return 0
        elif action == "show":
            persona = resolve_persona(args.name)
            payload = {"ok": True, "persona": public_persona(persona)}
        else:
            payload = {"ok": False, "error": "unknown persona action"}
            _print(payload, args.json)
            return 2
    except PersonaError as exc:
        payload = {"ok": False, "error": str(exc), "next_actions": ["Run opsis persona list to see cached personas."]}
        _print(payload, args.json)
        return 2
    _print(payload, args.json)
    return 0



def cmd_score(args: argparse.Namespace) -> int:
    from opsis import metrics as m

    results_dir = Path(args.results_dir) if args.results_dir else m.default_results_dir()
    action = args.action
    if action == "validate":
        if not args.target:
            payload = {"ok": False, "error": "validate needs a result file", "hints": ["Run opsis score validate results/<record_id>.json"]}
            _print(payload, True)
            return 2
        try:
            doc = json.loads(Path(args.target).read_text(encoding="utf-8"))
            errs = m.validate(doc)
        except (OSError, ValueError) as exc:
            errs = [f"unreadable JSON: {exc.__class__.__name__}"]
        if args.json:
            _print({"file": Path(args.target).name, "valid": not errs, "errors": errs}, True)
        elif errs:
            for e in errs:
                print(f"invalid: {e}")
        else:
            print("valid")
        return 2 if errs else 0

    if action == "leaderboard":
        good, bad = m.load_results(results_dir)
        md = m.render_leaderboard(good)
        written = None
        if args.write:
            out = Path(args.out) if args.out else results_dir.parent / "SCORECARD.md"
            out.write_text(md, encoding="utf-8")
            written = out.name
        if args.json:
            _print({"count": len(good), "invalid": bad, "written": written, "markdown": md}, True)
        else:
            if written:
                print(f"wrote {written} ({len(good)} results)", file=sys.stderr)
            else:
                sys.stdout.write(md)
            for name, errs in bad.items():
                print(f"invalid: {name}: " + "; ".join(errs), file=sys.stderr)
        return 2 if bad else 0

    if action == "record":
        report = m.record(
            Path(args.target) if args.target else None,
            results_dir=results_dir,
            shot=args.shot,
            log=Path(args.log) if args.log else None,
            write=not args.dry_run,
            include_failed=args.include_failed,
        )
        if args.json:
            _print(report, True)
        elif not report.get("ok") and not report.get("records"):
            print(f"[opsis score] {report.get('error')}", file=sys.stderr)
            for h in report.get("hints") or []:
                print(f"  hint: {h}", file=sys.stderr)
        else:
            for rec in report.get("records") or []:
                t, r = rec["timings"], rec["render"]
                print(
                    f"[opsis score] {rec['hardware']['label']} | {r['model']} | {r['quality']} | "
                    f"{r['resolution']} {r['frames']}f {r['steps']} steps | s/it {t['sec_per_it']} | wall {t['wall_s']} s | {rec['status']}"
                )
            for name in report.get("written") or []:
                print(f"[opsis score] wrote {report['results_dir']}/{name}", file=sys.stderr)
            for name, errs in (report.get("invalid") or {}).items():
                print(f"invalid: {name}: " + "; ".join(errs), file=sys.stderr)
            if report.get("ok"):
                print("[opsis score] next: opsis score leaderboard --write", file=sys.stderr)
        return 0 if report.get("ok") else 2

    if action == "show":
        renders = Path(args.target) if args.target else m.find_latest_renders()
        if renders is None:
            _print({"ok": False, "error": "no renders folder found", "hints": ["Pass the renders folder: opsis score show <renders-dir>"]}, True)
            return 2
        if renders.is_file():
            renders = renders.parent
        local = None
        try:
            local = json.loads((renders / "metrics.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            local = None
        if not isinstance(local, dict):
            log_text = Path(args.log).read_text(encoding="utf-8", errors="ignore") if args.log else None
            local = m.reconstruct_local(renders, log_text)
        if args.json:
            _print(m.scrub(local), True)
        else:
            hw = local.get("hardware") or {}
            print(f"hardware: {hw.get('label')} ({hw.get('profile')})")
            for s_ in local.get("shots") or []:
                print(
                    f"{s_.get('shot_id')} attempt {s_.get('attempt')}: {s_.get('model')} {s_.get('quality')} "
                    f"{s_.get('resolution')} {s_.get('frames')}f {s_.get('steps')} steps | s/it {s_.get('sec_per_it')} | "
                    f"wall {s_.get('wall_s')} s | peak VRAM {s_.get('peak_vram_mb')} MB | {s_.get('status')}"
                )
            print("next: opsis score record " + renders.name)
        return 0

    payload = {
        "ok": False,
        "error": "opsis score needs an action",
        "hints": [
            "opsis score show [renders-dir]",
            "opsis score record [renders-dir] [--shot 001] [--log file]",
            "opsis score validate results/<record_id>.json",
            "opsis score leaderboard --write",
        ],
    }
    _print(payload, True)
    return 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="opsis", description="Local-first AI video studio orchestrator for WanGP and Wan 2.2.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("doctor", help="Check GPU, ffmpeg, WanGP, Ollama, and disk")
    p.add_argument("--json", action="store_true")
    p.add_argument("--install-dir")
    p.add_argument("--ollama-url")
    p.add_argument("--profile", default=None)
    p.add_argument("--gpu", default=None)
    p.add_argument("--storyboard", default=None, help="Storyboard to check for missing i2v keyframes")
    p.set_defaults(func=cmd_doctor)

    p = sub.add_parser("bootstrap", help="Run the bootstrap installer")
    p.add_argument("--profile", default=None, choices=["24gb-3090", "16gb", "plan-only", "auto", "nvidia-24g", "nvidia-16g", "nvidia-12g", "amd-rocm-24g", "amd-rocm-16g", "bc250-16g", "cpu-orchestrator"])
    p.add_argument("--gpu", default=None)
    p.add_argument("--list-profiles", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--skip-models", action="store_true")
    p.add_argument("--install-dir")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_bootstrap)

    p = sub.add_parser("storyboard", help="Build a beat-locked shots.json")
    p.add_argument("--melos-manifest")
    p.add_argument("--audio")
    p.add_argument("--lyrics")
    p.add_argument("--beats")
    p.add_argument("--profile", default="24gb-3090", choices=["24gb-3090", "16gb", "plan-only", "auto", "nvidia-24g", "nvidia-16g", "nvidia-12g", "amd-rocm-24g", "amd-rocm-16g", "bc250-16g", "intel-xpu", "cpu-orchestrator"])
    p.add_argument("--fps", type=int, default=24)
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--style-prompt", default="original cinematic scene, coherent lighting, natural motion")
    p.add_argument("--lip-sync-vocals", action="store_true")
    p.add_argument("--out", default="shots.json")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_storyboard)

    p = sub.add_parser("qa", help="Run the shot QA gate on one clip")
    p.add_argument("video")
    p.add_argument("--storyboard")
    p.add_argument("--shot")
    p.add_argument("--duration", type=float)
    p.add_argument("--width", type=int)
    p.add_argument("--height", type=int)
    p.add_argument("--fps", type=float)
    p.add_argument("--json", action="store_true")
    _add_qa_bar_flags(p)
    p.set_defaults(func=cmd_qa)

    p = sub.add_parser("qa-stats", help="Recompute QA stats for existing clips without rendering")
    p.add_argument("storyboard", help="shots.json storyboard")
    p.add_argument("--out-dir", default=None, help="Renders directory (default: <storyboard-dir>/renders)")
    p.add_argument("--shot", default=None, help="Only this shot id, for example shot-001 or 001")
    p.add_argument("--json", action="store_true")
    _add_qa_bar_flags(p)
    p.set_defaults(func=cmd_qa_stats)

    p = sub.add_parser("requalify", help="Re-run QA on failed shots already on disk and update the manifest")
    p.add_argument("storyboard", help="shots.json storyboard")
    p.add_argument("--out-dir", default=None, help="Renders directory (default: <storyboard-dir>/renders)")
    p.add_argument("--shot", action="append", default=None, help="Only this shot id; repeat for more than one")
    p.add_argument("--dry-run", action="store_true", help="Report what would change without writing manifest.json")
    p.add_argument("--json", action="store_true")
    _add_qa_bar_flags(p)
    p.set_defaults(func=cmd_requalify)

    p = sub.add_parser("prop-pilot", help="Measure baseline versus new prop keyframes")
    p.add_argument("storyboard", help="shots.json storyboard")
    p.add_argument("--shots", required=True, help="Three shot ids, for example 001,002,003")
    p.add_argument("--seeds", default="11,22,33")
    p.add_argument("--out-dir", default="prop-pilot")
    p.add_argument("--backend", default="wangp-cli", choices=["mock", "wangp-cli", "rocm", "xpu", "cuda"])
    p.set_defaults(func=cmd_prop_pilot)

    p = sub.add_parser("lint", help="Check a storyboard for continuity errors before rendering")
    p.add_argument("storyboard", help="shots.json storyboard")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_lint)

    p = sub.add_parser("craft-stats", help="Report storyboard framing, camera motion, hands, duration, beat-grid, and anchor-set stats")
    p.add_argument("storyboard", help="shots.json storyboard")
    p.add_argument("--anchor-set", default=None, help="Anchor setting label to count returns for, for example 'hardware lab'")
    p.add_argument("--beat-tolerance", type=float, default=None, help="Seconds a cut may sit off the nearest beat (default: one frame)")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_craft_stats)

    p = sub.add_parser("scene", help="Merge consecutive shots into a chained scene, or list scenes")
    ssub = p.add_subparsers(dest="scene_action", required=True)
    q = ssub.add_parser("merge", help="Atomically mark consecutive shots as one chained scene")
    q.add_argument("storyboard", help="shots.json storyboard")
    q.add_argument("--shots", required=True, metavar="IDS", help="Consecutive shot ids, for example 012,013")
    q.add_argument("--dry-run", action="store_true", help="Validate and print the merge without writing")
    q.add_argument("--json", action="store_true")
    q = ssub.add_parser("list", help="List chained scenes in a storyboard")
    q.add_argument("storyboard", help="shots.json storyboard")
    q.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_scene)

    p = sub.add_parser("produce", help="Render shots, QA them, retry failures, and assemble")
    p.add_argument("input", help="shots.json or an opsis-job/1 file")
    p.add_argument("--out-dir", default=None, help="Output directory (default: <storyboard-dir>/renders)")
    p.add_argument("--backend", default=None, choices=["mock", "wangp-cli", "wangp-mcp", "comfyui", "rocm", "xpu", "cuda"])
    p.add_argument("--max-attempts", type=int, default=None)
    p.add_argument("--allow-best-effort", action="store_true")
    p.add_argument("--no-ship-on-fail", action="store_true", default=True, help="Default: refuse to ship if any shot fails all attempts")
    p.add_argument("--audio")
    p.add_argument("--no-audio", action="store_true", help="Export a silent video even if the storyboard declares audio")
    p.add_argument("--ollama-url")
    p.add_argument("--no-unload-ollama", action="store_true")
    p.add_argument("--no-restore-ollama", action="store_true")
    p.add_argument("--profile", default=None)
    p.add_argument("--gpu", default=None)
    p.add_argument(
        "--test",
        nargs="?",
        const=3,
        default=None,
        type=_positive_int,
        metavar="N",
        help="Render only the first N shots (default 3 when --test is passed with no number)",
    )
    p.add_argument(
        "--shots",
        default=None,
        metavar="IDS",
        help="Comma-separated shot ids to render, for example 001,010,032",
    )
    p.add_argument("--persona", default=None, help="Persona id or path; overrides the storyboard persona")
    p.add_argument("--look", default=None, help="Look name used as the default wardrobe; per-shot look/wardrobe still wins")
    p.add_argument(
        "--rerender",
        default=None,
        metavar="IDS",
        help="Re-render only these shot ids (for example 017,037) and reassemble the full video",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="Reuse passing clips and render only missing or failed shots, then reassemble",
    )
    p.add_argument("--burn-lyrics", action="store_true", help="Burn lyric subtitles into the assembled video")
    p.add_argument(
        "--quality",
        choices=["draft", "fast", "final"],
        default=None,
        help=(
            "WanGP render preset. draft: 832x480, 12 steps, 16 fps, max ~5 s (quick smoke test). "
            "fast: 832x480, 20 steps, 16 fps. final (default): storyboard resolution, 25 steps, 16 fps. "
            "--resume and --rerender reuse the previous run's quality unless this is set."
        ),
    )
    p.add_argument(
        "--pilot",
        action="store_true",
        help="Render only the first chained scene, print QA, wall time, and a projected full-run time",
    )
    p.add_argument(
        "--yes",
        action="store_true",
        help="After a successful --pilot, continue the rest of the storyboard without prompting",
    )
    p.add_argument(
        "--allow-t2v-fallback",
        action="store_true",
        help="Render i2v shots that have no keyframe by falling back to text-to-video",
    )
    p.add_argument("--json", action="store_true")
    p.add_argument("--progress-jsonl", default=None, help="Write ui-event/1 NDJSON progress to this file")
    _add_qa_bar_flags(p)
    from opsis.distributed_cli import add_render_flags

    add_render_flags(p, video=True)
    p.set_defaults(func=cmd_produce)

    p = sub.add_parser("persona", help="Pull, import, list, and show offline persona bundles")
    psub = p.add_subparsers(dest="persona_action", required=True)
    q = psub.add_parser("pull", help="Fetch a known persona source into the offline cache")
    q.add_argument("name")
    q.add_argument("--force", action="store_true", help="Re-download even if cached")
    q.add_argument("--json", action="store_true")
    q = psub.add_parser("import", help="Import a persona folder or JSON file (path or URL) into the cache")
    q.add_argument("source")
    q.add_argument("--id", default=None)
    q.add_argument("--force", action="store_true")
    q.add_argument("--json", action="store_true")
    q = psub.add_parser("list", help="List project-local and cached personas")
    q.add_argument("--json", action="store_true")
    q = psub.add_parser("show", help="Show one persona")
    q.add_argument("name")
    q.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_persona)

    p = sub.add_parser("profiles", help="List hardware profiles, detected GPUs, and the selected profile")
    p.add_argument("--json", action="store_true")
    p.add_argument("--profile", default=None)
    p.add_argument("--gpu", default=None)
    p.set_defaults(func=cmd_profiles)

    p = sub.add_parser("score", help="Hardware metrics scorecard: show, record, validate, leaderboard (Polygraph-style)")
    p.add_argument("action", nargs="?", choices=["show", "record", "validate", "leaderboard"])
    p.add_argument("target", nargs="?", help="renders dir (show/record) or result file (validate)")
    p.add_argument("--results-dir", default=None, help="Ledger directory (default: <Opsis checkout>/results)")
    p.add_argument("--shot", default=None, help="Record only this shot, for example 001")
    p.add_argument("--log", default=None, help="Saved WanGP console output to parse for s/it and timings")
    p.add_argument("--include-failed", action="store_true", help="Also record failed attempts")
    p.add_argument("--dry-run", action="store_true", help="Show the scrubbed records without writing them")
    p.add_argument("--write", action="store_true", help="leaderboard: write SCORECARD.md")
    p.add_argument("--out", default=None, help="leaderboard: output file (default: SCORECARD.md beside results/)")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_score)

    p = sub.add_parser("contact-sheet", help="Make a labeled JPEG contact sheet from renders, keyframes, or a video")
    p.add_argument("target", help="Renders directory, its shots/ directory, a keyframes directory, or an .mp4 file")
    p.add_argument("--out", default=None, help="Output JPEG (default: contact-sheet.jpg in the target directory)")
    p.add_argument("--cols", type=int, default=4, help="Tiles per row (default 4)")
    p.add_argument("--tile-width", type=int, default=416, help="Width of each tile in pixels (default 416)")
    p.add_argument("--storyboard", default=None, help="Optional shots.json for shot order")
    p.add_argument("--json", action="store_true")
    p.add_argument("--progress-jsonl", default=None, help="Write ui-event/1 NDJSON progress to this file")
    p.set_defaults(func=cmd_contact_sheet)

    p = sub.add_parser("keyframes", help="Generate one scene still per shot and a contact sheet")
    p.add_argument("input", help="shots.json or an opsis-job/1 file")
    p.add_argument("--out-dir", default=None, help="Output directory (default: <storyboard-dir>/keyframes)")
    p.add_argument("--backend", default="wangp-cli", choices=["auto", "mock", "wangp-cli"])
    p.add_argument("--shots", default=None, metavar="IDS", help="Comma-separated shot ids, for example 017,041")
    p.add_argument("--test", nargs="?", const=3, default=None, type=_positive_int, metavar="N",
                   help="Generate only the first N keyframes (default 3)")
    p.add_argument("--persona", default=None, help="Persona id or path; overrides the storyboard persona")
    p.add_argument("--look", default=None, help="Look name used as the default wardrobe")
    p.add_argument("--profile", default=None)
    p.add_argument("--gpu", default=None)
    p.add_argument("--overwrite", action="store_true", help="Regenerate existing keyframes (default: skip them)")
    p.add_argument("--ollama-url")
    p.add_argument("--no-unload-ollama", action="store_true")
    p.add_argument("--no-restore-ollama", action="store_true")
    p.add_argument("--prop-qa", action="store_true", help="Run prop QA on every shot that declares props")
    p.add_argument("--no-prop-qa", action="store_true", help="Disable the prop QA keyframe gate")
    p.add_argument("--json", action="store_true")
    p.add_argument("--progress-jsonl", default=None, help="Write ui-event/1 NDJSON progress to this file")
    from opsis.distributed_cli import add_render_flags

    add_render_flags(p, video=False)
    p.set_defaults(func=cmd_keyframes)

    p = sub.add_parser("assemble", help="Trim, concatenate, mux audio, and strip metadata")
    p.add_argument("--storyboard", required=True)
    p.add_argument("--clips-dir", required=True)
    p.add_argument("--out", default="final.mp4")
    p.add_argument("--audio")
    p.add_argument("--no-audio", action="store_true", help="Export a silent video even if the storyboard declares audio")
    p.add_argument("--manifest")
    p.add_argument("--allow-best-effort", action="store_true")
    p.add_argument("--burn-lyrics", action="store_true", help="Burn lyric subtitles into the assembled video")
    p.add_argument("--json", action="store_true")
    p.add_argument("--progress-jsonl", default=None, help="Write ui-event/1 NDJSON progress to this file")
    p.set_defaults(func=cmd_assemble)

    p = sub.add_parser("tui", help="Open the Opsis terminal dashboard")
    p.add_argument("input", nargs="?", default="shots.json", help="Storyboard or Opsis job file")
    p.add_argument("--out-dir", default=None)
    p.add_argument("--backend", default=None, choices=["mock", "wangp-cli", "wangp-mcp", "comfyui", "rocm", "xpu", "cuda"])
    p.add_argument("--profile", default=None)
    p.add_argument("--audio", default=None)
    p.add_argument("--quality", default=None, choices=["draft", "fast", "final"])
    p.add_argument("--snapshot", action="store_true", help="Print ui-state/1 JSON and exit")
    p.set_defaults(func=cmd_tui)

    p = sub.add_parser("next", help="Print the guided next action")
    p.add_argument("input", nargs="?", default="shots.json")
    p.add_argument("--out-dir", default=None)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_next)

    from opsis.distributed_cli import add_distributed_parsers

    add_distributed_parsers(sub)

    p = sub.add_parser("where", help="Print discovered Opsis, Melos, WanGP, and project roots")
    p.add_argument("--json", action="store_true")
    p.add_argument("--no-create-config", action="store_true", help="Do not create ~/.config/bubo/paths.toml")
    p.set_defaults(func=cmd_where)

    p = sub.add_parser("projects", help="List shots.json files under discovered project roots")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_projects)

    p = sub.add_parser("status", help="Show running or detached job progress")
    p.add_argument("storyboard", nargs="?", default=None)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_status)

    p = sub.add_parser("clean", help="List or prune failed/superseded attempt files and temps")
    p.add_argument("--out-dir", default="renders")
    p.add_argument("--dry-run", action="store_true", default=True, help="List files without deleting (default)")
    p.add_argument("--apply", action="store_true", help="Delete the listed files")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_clean)

    p = sub.add_parser("agent-test", help="Run agent-in-the-loop functional tests against expected samples")
    p.add_argument("--scenario", default=None, choices=["draft-assemble", "reroll-failed", "resume-interrupted", "e2e-song-to-video"])
    p.add_argument("--all", action="store_true", help="Run the Opsis scenario battery")
    p.add_argument("--with-melos", action="store_true", help="Also run the Melos battery and the song-to-video scenario")
    p.add_argument("--melos-repo", default=None, help="Melos checkout that contains skills/melos/SKILL.md")
    p.add_argument("--backend", default="mock", choices=["mock", "real", "wangp-cli"])
    p.add_argument("--model", default=None, help="Hermes model id, for example a ~9B Ollama tag")
    p.add_argument("--agent", default=None, choices=["hermes", "stub"], help="Real Hermes agent, or a stub transcript for CI")
    p.add_argument("--keep-workspace", action="store_true", help="Keep temp workspaces after a pass")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_agent_test)
    return parser


def cmd_where(args: argparse.Namespace) -> int:
    from opsis.paths import discover_paths

    from opsis.paths import format_where

    payload = discover_paths(create_config=not bool(getattr(args, "no_create_config", False)))
    if args.json:
        _print(payload, True)
    else:
        print(format_where(payload))
    return 0 if payload.get("ok") else 1


def cmd_projects(args: argparse.Namespace) -> int:
    from opsis.paths import list_projects

    from opsis.paths import format_projects

    payload = list_projects()
    if args.json:
        _print(payload, True)
    else:
        print(format_projects(payload))
    return 0 if payload.get("ok") else 1


def cmd_status(args: argparse.Namespace) -> int:
    from opsis.job_status import format_status, job_status
    from opsis.notify import fire_notification

    payload = job_status(args.storyboard, args.out_dir)
    if payload.get("status") == "running" and not payload.get("worker_alive") and payload.get("worker_pid"):
        fire_notification("worker_died", {
            "out_dir": payload.get("out_dir"),
            "status": payload.get("status"),
            "current_shot": payload.get("current_shot"),
        })
    if args.json:
        _print(payload, True)
    else:
        print(format_status(payload))
    return 0 if payload.get("ok") else 1


def cmd_clean(args: argparse.Namespace) -> int:
    from opsis.clean import apply_clean, format_clean, plan_clean

    plan = plan_clean(args.out_dir)
    payload = apply_clean(plan) if args.apply else plan
    if args.json:
        _print(payload, True)
    else:
        print(format_clean(payload))
    return 0 if payload.get("ok") else 1


def cmd_agent_test(args: argparse.Namespace) -> int:
    from opsis.agent_test import run_battery

    return run_battery(args)


_PROGRESS_STEPS = {
    "keyframes": "keyframes",
    "produce": "produce",
    "assemble": "assemble",
    "contact-sheet": "contact-sheet",
}


def _progress_input_paths(args: argparse.Namespace) -> list[Path]:
    paths: list[Path] = []
    for attr in ("input", "storyboard", "target", "manifest"):
        value = getattr(args, attr, None)
        if value:
            paths.append(Path(value))
    return paths


def _validate_progress_path(args: argparse.Namespace, path: Path) -> str | None:
    resolved = path.expanduser().resolve()
    if resolved.name in {"manifest.json", "shots.json", "job.json"}:
        return "--progress-jsonl must name a separate event file"
    for candidate in _progress_input_paths(args):
        try:
            if candidate.expanduser().resolve() == resolved:
                return "--progress-jsonl must name a separate event file"
        except OSError:
            continue
    return None


def cmd_next(args: argparse.Namespace) -> int:
    from opsis.mitos_guide import opsis_next_payload

    input_path = Path(args.input).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve() if args.out_dir else (input_path.parent / "renders")
    payload = opsis_next_payload({"input": str(input_path), "out_dir": str(out_dir)})
    if args.json:
        _print(payload, True)
    else:
        print(payload["action"]["what"])
    return 0 if payload.get("ok") else 1


def cmd_tui(args: argparse.Namespace) -> int:
    from opsis.ui_manifest import load_state
    
    # Resolve --backend auto to config render_backend else wangp-cli (never mock)
    raw_backend = getattr(args, 'backend', None)
    def _resolve_backend(raw: str | None) -> str:
        if raw == "auto":
            from opsis.hardware import load_config
            saved = load_config() or {}
            rendered = saved.get("render_backend")
            if not is_real_backend(rendered):
                return rendered  # allow mock or unknown backends
            # auto -> wangp-cli (default for GPU profiles)
            return "wangp-cli"
        # Explicit --backend <name> always wins
        if raw is not None:
            return raw
        # Omitted --backend: use mock as legacy default (until job or config specifies otherwise)
        return "mock"
    backend = _resolve_backend(raw_backend)
    
    input_path = Path(args.input).expanduser()
    try:
        resolved_input = input_path.resolve()
        project_dir = resolved_input.parent
        if resolved_input.suffix == ".json":
            try:
                doc = load_json(resolved_input)
            except (OSError, ValueError, json.JSONDecodeError):
                doc = None
            if isinstance(doc, dict) and doc.get("schema") == "opsis-job/1":
                storyboard = Path(str(doc.get("storyboard") or ""))
                if not storyboard.is_absolute():
                    storyboard = resolved_input.parent / storyboard
                project_dir = storyboard.resolve().parent
        out_dir = Path(args.out_dir).expanduser().resolve() if args.out_dir else (project_dir / "renders")
        from opsis.ui_controller import _opening_step
        
        state = load_state(
            resolved_input,
            out_dir,
            step=_opening_step({
                "input": str(resolved_input),
                "out_dir": str(out_dir),
                "profile": args.profile,
                "backend": backend,  # Use resolved backend (auto->config or wangp-cli)
            }),
            profile=args.profile,
            backend=backend,  # Pass resolved backend
        )
    except ValueError as exc:
        print(f"opsis tui: {exc}", file=sys.stderr)
        return 2
    if args.quality:
        state["options"]["quality"] = args.quality
    if args.snapshot:
        _print(state, True)
        return 0
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        print("opsis tui requires an interactive terminal; use --snapshot for JSON state", file=sys.stderr)
        return 2
    try:
        import textual  # noqa: F401
    except ImportError:
        print(
            'opsis tui requires the optional Textual dependency. Install it from the Opsis checkout with: python -m pip install -e ".[tui]"',
            file=sys.stderr,
        )
        return 2
    config = {
        "input": str(resolved_input),
        "out_dir": str(out_dir),
        "backend": args.backend,
        "profile": args.profile,
        "audio": str(Path(args.audio).expanduser().resolve()) if args.audio else None,
        "quality": args.quality,
        "quality_changed": False,
    }
    from opsis.tui import run_app

    return int(run_app(config) or 0)


def main(argv: list[str] | None = None) -> int:
    global _CURRENT_ARGV
    parser = build_parser()
    _CURRENT_ARGV = list(argv) if argv is not None else sys.argv[1:]
    args = parser.parse_args(argv)
    progress_path = getattr(args, "progress_jsonl", None)
    if not progress_path:
        return int(args.func(args))
    event_path = Path(progress_path)
    error = _validate_progress_path(args, event_path)
    if error:
        print(error, file=sys.stderr)
        return 2
    step = _PROGRESS_STEPS.get(getattr(args, "command", ""), getattr(args, "command", "produce"))
    import signal

    from opsis.ui_state import event_session

    previous_term = None

    def _on_term(signum, frame):  # noqa: ARG001
        raise KeyboardInterrupt

    in_main = False
    try:
        import threading

        in_main = threading.current_thread() is threading.main_thread()
    except Exception:  # noqa: BLE001
        in_main = False
    if in_main:
        previous_term = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGTERM, _on_term)
    try:
        with event_session(event_path, step) as writer:
            writer.emit("run_started")
            try:
                code = int(args.func(args))
            except KeyboardInterrupt:
                writer.emit("run_finished", exit_code=130, cancelled=True)
                raise
            except Exception as exc:
                writer.emit("run_finished", exit_code=1, message=exc.__class__.__name__)
                raise
            writer.emit("run_finished", exit_code=code)
            return code
    finally:
        if in_main and previous_term is not None:
            signal.signal(signal.SIGTERM, previous_term)


if __name__ == "__main__":
    sys.exit(main())
