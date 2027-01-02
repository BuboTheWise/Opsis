"""Command-line entry points for distributed rendering."""

from __future__ import annotations

import argparse
import json
import signal
import sys
import threading
from pathlib import Path
from typing import Any

from opsis import distributed as d
from opsis.hardware import HardwareError
from opsis.personas import PersonaError
from opsis.schema import SchemaError


def _positive(value: str) -> int:
    try:
        n = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive integer") from exc
    if n <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return n


def shard_arg(value: str) -> str:
    try:
        k, n = d.parse_shard(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    return f"{k}/{n}"


def gpus_arg(value: str) -> str:
    try:
        return ",".join(str(g) for g in d.parse_gpus(value))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _emit(payload: dict[str, Any], as_json: bool) -> None:
    if as_json:
        from opsis.cli import _CURRENT_ARGV
        from opsis.paths import attach_human_fields

        clean = {k: v for k, v in payload.items() if k != "text"}
        print(json.dumps(attach_human_fields(clean, _CURRENT_ARGV), indent=2))
    elif "text" in payload:
        print(payload["text"])
    else:
        print(json.dumps(payload, indent=2))


def _guarded(fn: Any) -> Any:
    def wrapper(args: argparse.Namespace) -> int:
        try:
            return int(fn(args))
        except (HardwareError, PersonaError, SchemaError, ValueError, OSError, RuntimeError) as exc:
            _emit({"ok": False, "error": str(exc), "text": f"[opsis] error: {exc}"}, bool(getattr(args, "json", False)))
            return 2
    wrapper.__name__ = fn.__name__
    return wrapper


@_guarded
def cmd_capabilities(args: argparse.Namespace) -> int:
    caps = d.node_capabilities(args.profile, args.gpu)
    models = ", ".join(caps["video_models"]) or "none"
    lines = [
        f"[opsis] profile: {caps['profile']} (tier {caps['tier']})",
        f"  video models: {models}",
        f"  keyframes: {'yes' if caps['keyframes'] else 'no'}",
        f"  14B lip-sync: {'yes' if caps['lip_sync_14b'] else 'no'}",
        f"  assemble: {'yes' if caps['assemble'] else 'no'}",
    ]
    if caps["tier"] == "16gb":
        lines.append("  hint: add --allow-5b-fallback to render every shot with wan2.2-ti2v-5b")
    _emit({**caps, "text": "\n".join(lines)}, args.json)
    return 0


@_guarded
def cmd_queue(args: argparse.Namespace) -> int:
    action = args.queue_action
    if action == "init":
        queue_info = d.init_queue(
            args.input,
            args.dir,
            audio=args.audio,
            quality=args.quality,
            stage=args.stage,
            persona=args.persona,
            look=args.look,
            backend=args.backend,
        )
        text = (
            f"[opsis] queue initialized: {len(queue_info['shot_ids'])} shot(s), stage {queue_info['stage']} -> {args.dir}\n"
            f"[opsis] next: opsis worker {args.dir} --backend {queue_info.get('backend') or 'wangp-cli'}"
        )
        _emit({**queue_info, "text": text}, args.json)
        return 0
    if action == "status":
        _emit(d.queue_status(args.dir, stale_minutes=args.stale_minutes), args.json)
        return 0
    manifest, code = d.finish_queue(
        args.dir,
        audio=args.audio,
        allow_best_effort=args.allow_best_effort,
        burn_lyrics=args.burn_lyrics,
    )
    root = Path(args.dir)
    folder = root / ("keyframes" if manifest.get("kind") == "keyframes" else "renders")
    if code == 0:
        if manifest.get("kind") == "keyframes":
            text = f"[opsis] queue finished -> {folder / 'contact-sheet.jpg'}"
        else:
            text = (
                f"[opsis] queue finished -> {folder / 'final.mp4'}\n"
                f"[opsis] contact sheet -> {folder / 'contact-sheet.jpg'}"
            )
    else:
        text = f"[opsis] queue not finished; run opsis queue status {args.dir}"
    _emit({**manifest, "text": text}, args.json)
    return code


@_guarded
def cmd_worker(args: argparse.Namespace) -> int:
    old = None

    def on_term(signum: int, frame: Any) -> None:
        raise KeyboardInterrupt

    if threading.current_thread() is threading.main_thread():
        old = signal.signal(signal.SIGTERM, on_term)
    try:
        report, code = d.run_worker(
            args.dir,
            backend_name=args.backend,
            profile=args.profile,
            gpu=args.gpu,
            capable_only=args.capable_only,
            allow_5b_fallback=args.allow_5b_fallback,
            max_shots=args.max_shots,
            stale_minutes=args.stale_minutes,
            once=args.once,
            unload_ollama=not args.no_unload_ollama,
            ollama_url=args.ollama_url,
            restore_ollama=not args.no_restore_ollama,
        )
    except KeyboardInterrupt:
        print("[opsis] worker interrupted; released its claim", file=sys.stderr, flush=True)
        return 130
    finally:
        if old is not None:
            signal.signal(signal.SIGTERM, old)
    if args.json:
        _emit(report if isinstance(report, dict) else {"ok": True, "report": report}, True)
    return code


def add_distributed_parsers(sub: Any) -> None:
    p = sub.add_parser("capabilities", help="Show which render jobs this machine can run")
    p.add_argument("--profile", default=None)
    p.add_argument("--gpu", default=None)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_capabilities)

    p = sub.add_parser("queue", help="Create, inspect, or finish a shared-folder render queue")
    qsub = p.add_subparsers(dest="queue_action", required=True)

    q = qsub.add_parser("init", help="Snapshot a storyboard and its media into a shared queue")
    q.add_argument("input", help="shots.json or an opsis-job/1 file")
    q.add_argument("--dir", required=True, help="New shared queue directory")
    q.add_argument("--audio")
    q.add_argument("--quality", choices=["draft", "fast", "final"], default=None)
    q.add_argument("--stage", choices=["video", "keyframes"], default="video")
    q.add_argument("--persona", default=None)
    q.add_argument("--look", default=None)
    q.add_argument("--backend", choices=["auto", "mock", "wangp-cli"], default=None,
                   help="Default backend for workers (default: wangp-cli)")
    q.add_argument("--json", action="store_true")
    q.set_defaults(func=cmd_queue)

    q = qsub.add_parser("status", help="Show queue progress")
    q.add_argument("dir")
    q.add_argument("--stale-minutes", type=float, default=45.0)
    q.add_argument("--json", action="store_true")
    q.set_defaults(func=cmd_queue)

    q = qsub.add_parser("finish", help="Assemble completed queue results and make a contact sheet")
    q.add_argument("dir")
    q.add_argument("--audio")
    q.add_argument("--allow-best-effort", action="store_true")
    q.add_argument("--burn-lyrics", action="store_true")
    q.add_argument("--json", action="store_true")
    q.set_defaults(func=cmd_queue)

    p = sub.add_parser("worker", help="Claim and render shots from a shared-folder queue")
    p.add_argument("dir", help="Queue directory created by opsis queue init")
    p.add_argument("--backend", default=None, choices=["auto", "mock", "wangp-cli"],
                   help="Render backend (default: queue setting or wangp-cli)")
    p.add_argument("--profile", default=None)
    p.add_argument("--gpu", default=None)
    p.add_argument("--capable-only", action="store_true",
                   help="Only claim shots this machine can render (workers always respect capabilities)")
    p.add_argument("--allow-5b-fallback", "--fallback-to-5b", dest="allow_5b_fallback", action="store_true",
                   help="Render shots beyond this machine's capabilities with wan2.2-ti2v-5b")
    p.add_argument("--max-shots", type=_positive, default=None, metavar="N")
    p.add_argument("--stale-minutes", type=float, default=45.0,
                   help="Recover claims with no heartbeat for this many minutes (default 45)")
    p.add_argument("--once", action="store_true", help="Render at most one shot")
    p.add_argument("--ollama-url")
    p.add_argument("--no-unload-ollama", action="store_true")
    p.add_argument("--no-restore-ollama", action="store_true")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_worker)


def add_render_flags(p: argparse.ArgumentParser, *, video: bool) -> None:
    p.add_argument("--shard", default=None, type=shard_arg, metavar="K/N",
                   help="Render only deterministic shard K of N (1 <= K <= N); do not assemble")
    p.add_argument("--gpus", default=None, type=gpus_arg, metavar="LIST",
                   help="Run one parallel worker per local GPU, for example 0,1")
    if video:
        p.add_argument("--capable-only", action="store_true",
                       help="Skip shots whose model exceeds this machine's capabilities")
        p.add_argument("--allow-5b-fallback", "--fallback-to-5b", dest="allow_5b_fallback", action="store_true",
                       help="Render shots beyond this machine's capabilities with wan2.2-ti2v-5b")


def validate_render_flags(args: argparse.Namespace) -> None:
    if getattr(args, "gpus", None) is not None:
        if getattr(args, "gpu", None) is not None:
            raise d.DistributedError("--gpus cannot be used together with --gpu")
        if getattr(args, "shard", None) is not None:
            raise d.DistributedError("--gpus cannot be used together with --shard")
