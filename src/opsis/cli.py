"""Opsis command line."""

from __future__ import annotations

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
from opsis.qa import evaluate_shot
from opsis.qa_loop import ShotSelectionError, produce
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


def _print(payload: Any, as_json: bool) -> None:
    if as_json:
        print(json.dumps(payload, indent=2))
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


def _resolve_produce_inputs(args: argparse.Namespace) -> tuple[Path, str, int, Path | None]:
    target = Path(args.input)
    backend = args.backend
    max_attempts = args.max_attempts
    audio = Path(args.audio) if args.audio else None
    if target.suffix == ".json":
        doc = load_json(target)
        if isinstance(doc, dict) and doc.get("schema") == "opsis-job/1":
            job = validate_job(doc)
            storyboard = Path(job["storyboard"])
            if not storyboard.is_absolute():
                storyboard = target.parent / storyboard
            backend = args.backend or job.get("backend", "mock")
            if args.max_attempts is None:
                max_attempts = int(job.get("max_attempts", 3))
            if audio is None and job.get("audio"):
                audio = Path(job["audio"])
                if not audio.is_absolute():
                    audio = target.parent / audio
            return storyboard, backend or "mock", int(max_attempts or 3), audio
    return target, backend or "mock", int(max_attempts or 3), audio


def cmd_produce(args: argparse.Namespace) -> int:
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
        manifest, code = produce(
            storyboard,
            resolved_out_dir,
            backend_name=backend,
            max_attempts=max_attempts,
            allow_best_effort=args.allow_best_effort,
            audio=audio,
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
    except (SchemaError, ValueError, OSError, json.JSONDecodeError) as exc:
        payload = {"ok": False, "error": str(exc), "next_actions": ["Validate the storyboard or job JSON and rerun opsis produce."]}
        _print(payload, args.json)
        return 2
    _print(manifest, args.json)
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
    manifest_dir = clips_dir
    manifest_in = _find_produce_manifest(clips_dir)
    if manifest_in is not None:
        manifest_dir = manifest_in.parent
        man = load_json(manifest_in)
        if man.get("status") == "failed" and not allow_best_effort:
            return {}, {}, "produce manifest status is failed"
        for attempt in man.get("attempts") or []:
            sid = attempt.get("shot_id")
            output = attempt.get("output")
            if not sid or not output:
                continue
            last_recorded[sid] = output
            if attempt.get("status") == "passed":
                passed[sid] = output
    for shot in board["shots"]:
        sid = shot["id"]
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
        manifest = assemble_video(
            board,
            clips,
            args.out,
            audio=args.audio,
            manifest_path=args.manifest,
            burn_lyrics=args.burn_lyrics,
        )
        manifest["clip_sources"] = {
            sid: {"clip": safe_relpath(path, clips_dir if clips_dir in path.parents else path.parent), "source": sources.get(sid)}
            for sid, path in clips.items()
        }
    except (SchemaError, FileNotFoundError, RuntimeError, OSError, ValueError) as exc:
        payload = {"ok": False, "error": str(exc), "next_actions": ["Pass --clips-dir with one passing clip per shot."]}
        _print(payload, args.json)
        return 2
    _print(manifest, args.json)
    return 0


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
            print(json.dumps({"file": Path(args.target).name, "valid": not errs, "errors": errs}, sort_keys=True))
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
            print(json.dumps({"count": len(good), "invalid": bad, "written": written, "markdown": md}, indent=2, sort_keys=True))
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
            print(json.dumps(report, indent=2))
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
            print(json.dumps(m.scrub(local), indent=2))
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
    p.add_argument("--profile", default="24gb-3090", choices=["24gb-3090", "16gb", "plan-only", "auto", "nvidia-24g", "nvidia-16g", "nvidia-12g", "amd-rocm-24g", "amd-rocm-16g", "bc250-16g", "cpu-orchestrator"])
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
    p.set_defaults(func=cmd_qa)

    p = sub.add_parser("produce", help="Render shots, QA them, retry failures, and assemble")
    p.add_argument("input", help="shots.json or an opsis-job/1 file")
    p.add_argument("--out-dir", default=None, help="Output directory (default: <storyboard-dir>/renders)")
    p.add_argument("--backend", default=None, choices=["mock", "wangp-cli", "wangp-mcp", "comfyui"])
    p.add_argument("--max-attempts", type=int, default=None)
    p.add_argument("--allow-best-effort", action="store_true")
    p.add_argument("--no-ship-on-fail", action="store_true", default=True, help="Default: refuse to ship if any shot fails all attempts")
    p.add_argument("--audio")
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
    p.add_argument("--burn-lyrics", action="store_true", help="Burn lyric subtitles into the assembled video")
    p.add_argument(
        "--quality",
        choices=["draft", "fast", "final"],
        default="final",
        help=(
            "WanGP render preset. draft: 832x480, 12 steps, 16 fps, max ~5 s (quick smoke test). "
            "fast: 832x480, 20 steps, 16 fps. final (default): storyboard resolution, 25 steps, 16 fps."
        ),
    )
    p.add_argument("--json", action="store_true")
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

    p = sub.add_parser("assemble", help="Trim, concatenate, mux audio, and strip metadata")
    p.add_argument("--storyboard", required=True)
    p.add_argument("--clips-dir", required=True)
    p.add_argument("--out", default="final.mp4")
    p.add_argument("--audio")
    p.add_argument("--manifest")
    p.add_argument("--allow-best-effort", action="store_true")
    p.add_argument("--burn-lyrics", action="store_true", help="Burn lyric subtitles into the assembled video")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_assemble)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
