"""Headless command builder and disconnect-safe job controller for the TUI."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from queue import Empty, Queue
from typing import Any

from opsis.schema import load_json, validate_job
from opsis.ui_manifest import load_state, merge_checkpoint_qa
from opsis.ui_state import EventReader, apply_event

JOB_NAME = ".tui-job.json"
LOG_NAME = ".tui-job.log"


def _opening_step(config: dict[str, Any]) -> str:
    from opsis.staleness import opening_step

    key = load_state(config["input"], config["out_dir"], step="keyframes", profile=config.get("profile"), backend=config.get("backend"))
    produce = load_state(config["input"], config["out_dir"], step="produce", profile=config.get("profile"), backend=config.get("backend"))
    assemble = next((step.get("status") for step in produce.get("steps") or [] if step.get("id") == "assemble"), "queued")
    return opening_step(list(key.get("items") or []), list(produce.get("items") or []), str(assemble or "queued"))


def _project_dir(config: dict[str, Any]) -> Path:
    source = Path(config["input"]).resolve()
    try:
        doc = load_json(source)
    except (OSError, ValueError):
        return source.parent
    if isinstance(doc, dict) and doc.get("schema") == "opsis-job/1":
        job = validate_job(doc)
        storyboard = Path(str(job["storyboard"]))
        if not storyboard.is_absolute():
            storyboard = source.parent / storyboard
        return storyboard.resolve().parent
    return source.parent


def _resolved_storyboard(config: dict[str, Any]) -> Path:
    source = Path(config["input"]).resolve()
    try:
        doc = load_json(source)
    except (OSError, ValueError):
        return source
    if isinstance(doc, dict) and doc.get("schema") == "opsis-job/1":
        job = validate_job(doc)
        storyboard = Path(str(job["storyboard"]))
        if not storyboard.is_absolute():
            storyboard = source.parent / storyboard
        return storyboard.resolve()
    return source


def _events_path(config: dict[str, Any], step: str) -> Path:
    name = "contact-sheet.events.jsonl" if step == "contact-sheet" else f"{step}.events.jsonl"
    return _project_dir(config) / ".opsis-ui" / name


def job_path(config: dict[str, Any]) -> Path:
    return Path(config["out_dir"]).resolve() / JOB_NAME


def _pid_alive(pid: int, start_time: str | None = None) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    stat = Path(f"/proc/{pid}/stat")
    if not stat.exists():
        return True
    try:
        text = stat.read_text(encoding="utf-8")
        state = text.split(")")[-1].split()[0]
        if state == "Z":
            return False
        if start_time is not None:
            current = text.split(")")[-1].split()[19]
            if str(current) != str(start_time):
                return False
    except (OSError, IndexError):
        return True
    return True


def _proc_start_time(pid: int) -> str | None:
    try:
        text = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
        return text.split(")")[-1].split()[19]
    except (OSError, IndexError):
        return None


def _read_job(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return doc if isinstance(doc, dict) else None


def _resolve_step_audio(config: dict[str, Any], storyboard: Path, out_dir: Path) -> Path | None:
    from opsis.contact_sheet import read_manifest
    from opsis.reuse import AudioResolveError, require_assembly_audio
    from opsis.schema import validate_storyboard

    board = validate_storyboard(load_json(storyboard))
    previous = read_manifest(out_dir / "manifest.json") if (out_dir / "manifest.json").is_file() else None
    try:
        return require_assembly_audio(
            board,
            storyboard,
            explicit=config.get("audio"),
            previous=previous,
            out_dir=out_dir,
        )
    except AudioResolveError as exc:
        raise ValueError(str(exc)) from exc


def build_command(
    config: dict[str, Any],
    state: dict[str, Any],
    action: str,
    item_ids: list[str] | None = None,
) -> list[str]:
    step = str(state.get("active_step") or "produce")
    options = state.get("options") or {}
    from opsis.hardware import resolve_render_backend

    raw_backend = config.get("backend") or options.get("backend")
    backend = resolve_render_backend(
        str(raw_backend) if raw_backend else None,
        omitted_default="wangp-cli",
    )
    quality = str(config.get("quality") or options.get("quality") or "draft")
    project = _project_dir(config)
    out_dir = Path(config["out_dir"]).resolve()
    storyboard = _resolved_storyboard(config)
    argv = [sys.executable, "-m", "opsis"]

    def add_profile(cmd: list[str]) -> None:
        if config.get("profile"):
            cmd.extend(["--profile", str(config["profile"])])

    def add_audio(cmd: list[str]) -> None:
        audio = _resolve_step_audio(config, storyboard, out_dir)
        if audio is not None:
            cmd.extend(["--audio", str(audio)])

    def add_events(cmd: list[str], event_step: str) -> None:
        cmd.extend(["--progress-jsonl", str(_events_path(config, event_step))])

    if action == "prop-pilot":
        ids = [str(x) for x in (item_ids or config.get("prop_pilot_shots") or [])]
        if len(ids) != 3:
            raise ValueError("Mark exactly three prop shots, then start the prop pilot.")
        seeds = str(config.get("prop_pilot_seeds") or "11,22,33")
        key_backend = "mock" if backend == "mock" else "wangp-cli"
        argv.extend([
            "prop-pilot", str(Path(config["input"]).resolve()),
            "--shots", ",".join(ids),
            "--seeds", seeds,
            "--out-dir", str(project / "prop-pilot"),
            "--backend", key_backend,
        ])
        return argv

    if action == "contact-sheet":
        directory = project / "keyframes" if step == "keyframes" else out_dir
        if not directory.is_dir():
            raise ValueError("No output directory exists for a contact sheet.")
        argv.extend(["contact-sheet", str(directory), "--storyboard", str(storyboard)])
        add_events(argv, "contact-sheet")
        return argv

    if step == "storyboard":
        raise ValueError("Create or edit the storyboard with opsis storyboard before opening the TUI.")

    if action == "reroll":
        ids = [str(x) for x in (item_ids or [])]
        known = [str(item["id"]) for item in state.get("items") or []]
        if not ids:
            raise ValueError("Select at least one shot to re-roll.")
        unknown = [item_id for item_id in ids if item_id not in known]
        if unknown:
            raise ValueError("Unknown shot id: " + ", ".join(unknown))
        ordered = [item_id for item_id in known if item_id in set(ids)]
        joined = ",".join(ordered)
        if step == "assemble":
            raise ValueError("Select Step 2 or Step 3 to re-roll shots.")
        if step == "keyframes":
            key_backend = "mock" if backend == "mock" else "wangp-cli"
            argv.extend([
                "keyframes", str(Path(config["input"]).resolve()),
                "--out-dir", str(project / "keyframes"),
                "--backend", key_backend,
                "--shots", joined, "--overwrite",
            ])
            add_profile(argv)
            add_events(argv, "keyframes")
            return argv
        if not (out_dir / "manifest.json").is_file():
            raise ValueError("No previous render exists; start Step 3 first.")
        argv.extend([
            "produce", str(Path(config["input"]).resolve()),
            "--out-dir", str(out_dir),
            "--backend", backend,
            "--rerender", joined,
        ])
        add_profile(argv)
        add_audio(argv)
        if config.get("quality_changed") or config.get("quality"):
            argv.extend(["--quality", quality])
        if options.get("allow_best_effort"):
            argv.append("--allow-best-effort")
        add_events(argv, "produce")
        return argv

    if action == "pilot":
        argv.extend([
            "produce", str(Path(config["input"]).resolve()),
            "--out-dir", str(out_dir),
            "--backend", backend,
            "--pilot",
        ])
        add_profile(argv)
        add_audio(argv)
        argv.extend(["--quality", quality])
        add_events(argv, "produce")
        return argv

    if action != "start":
        raise ValueError(f"unknown action: {action}")

    if step == "keyframes":
        key_backend = "mock" if backend == "mock" else "wangp-cli"
        argv.extend([
            "keyframes", str(Path(config["input"]).resolve()),
            "--out-dir", str(project / "keyframes"),
            "--backend", key_backend,
        ])
        add_profile(argv)
        add_events(argv, "keyframes")
        return argv

    if step == "produce":
        argv.extend([
            "produce", str(Path(config["input"]).resolve()),
            "--out-dir", str(out_dir),
            "--backend", backend,
        ])
        resume = (out_dir / "manifest.json").is_file()
        if resume:
            argv.append("--resume")
        add_profile(argv)
        add_audio(argv)
        if (not resume) or config.get("quality_changed") or config.get("quality"):
            argv.extend(["--quality", quality])
        if options.get("allow_best_effort"):
            argv.append("--allow-best-effort")
        add_events(argv, "produce")
        return argv

    if step == "assemble":
        argv.extend([
            "assemble",
            "--storyboard", str(storyboard),
            "--clips-dir", str(out_dir),
            "--out", str(out_dir / "final.mp4"),
            "--manifest", str(out_dir / "manifest.json"),
        ])
        audio = _resolve_step_audio(config, storyboard, out_dir)
        if audio is not None:
            argv.extend(["--audio", str(audio)])
        if options.get("allow_best_effort"):
            argv.append("--allow-best-effort")
        add_events(argv, "assemble")
        return argv

    raise ValueError(f"cannot start step {step}")


class Controller:
    def __init__(self, config: dict[str, Any]) -> None:
        self.config = dict(config)
        self.state = load_state(
            config["input"],
            config["out_dir"],
            step=_opening_step(config),
            profile=config.get("profile"),
            backend=config.get("backend"),
        )
        if config.get("quality"):
            self.state["options"]["quality"] = config["quality"]
        if config.get("backend"):
            self.state["options"]["backend"] = config["backend"]
        self.logs: deque[str] = deque(maxlen=1000)
        self.running = False
        self.attached = False
        self.proc: subprocess.Popen[Any] | None = None
        self.reader: EventReader | None = None
        self._log_queue: Queue[str] = Queue()
        self._thread: threading.Thread | None = None
        self._log_offset = 0
        self._descendants: dict[int, str] = {}
        self._started = 0.0
        self._finished_run: dict[str, Any] | None = None
        self.assemble_banner: str | None = None
        self.assemble_idle: str | None = None
        self.assemble_error: str | None = None
        self._step = self.state.get("active_step")
        self._cancel_requested = False
        self.job: dict[str, Any] | None = None
        if self.reattach():
            command = " ".join(str(part) for part in (self.job or {}).get("command") or [])
            step = "produce"
            if " keyframes " in f" {command} " or command.endswith(" keyframes") or "keyframes" in command:
                step = "keyframes"
            elif "assemble" in command:
                step = "assemble"
            elif "prop-pilot" in command:
                step = str(self.state.get("active_step") or "produce")
            try:
                self.select_step(step)
            except ValueError:
                pass

    def worker_status(self) -> dict[str, Any]:
        job = self.job or _read_job(job_path(self.config)) or {}
        pid = int(job.get("pid") or 0)
        alive = _pid_alive(pid, job.get("start_time")) if pid else False
        return {
            "pid": pid or None,
            "alive": alive,
            "idle": not alive,
            "detached": bool(alive and self.proc is None),
        }

    def reattach(self) -> bool:
        path = job_path(self.config)
        job = _read_job(path)
        if not job:
            return False
        pid = int(job.get("pid") or 0)
        if not _pid_alive(pid, job.get("start_time")):
            return False
        self.job = job
        self.running = True
        self.attached = True
        events = Path(str(job.get("events_path") or ""))
        self.reader = EventReader(events) if events else None
        log_path = Path(str(job.get("log_path") or ""))
        if log_path.is_file():
            try:
                text = log_path.read_text(encoding="utf-8", errors="replace")
                for line in text.splitlines()[-1000:]:
                    self.logs.append(line)
                self._log_offset = log_path.stat().st_size
            except OSError:
                self._log_offset = 0
        self._started = time.monotonic()
        return True

    def select_step(self, step: str) -> None:
        if self.running:
            raise ValueError("A command is already running.")
        self.state = load_state(
            self.config["input"],
            self.config["out_dir"],
            step=step,
            profile=self.config.get("profile"),
            backend=self.config.get("backend") or self.state["options"].get("backend"),
        )
        if self.config.get("quality"):
            self.state["options"]["quality"] = self.config["quality"]
        self._preserve_options()
        self._step = step

    def refresh(self) -> None:
        if self.running:
            return
        previous_options = dict(self.state.get("options") or {})
        self.state = load_state(
            self.config["input"],
            self.config["out_dir"],
            step=self.state.get("active_step") or "produce",
            profile=self.config.get("profile"),
            backend=self.config.get("backend") or previous_options.get("backend"),
        )
        self.state["options"].update({k: previous_options[k] for k in previous_options})
        if self._finished_run is not None:
            self.state["run"] = dict(self._finished_run)

    def _preserve_options(self) -> None:
        if self.config.get("quality"):
            self.state["options"]["quality"] = self.config["quality"]
        if self.config.get("backend"):
            self.state["options"]["backend"] = self.config["backend"]

    def start(self, action: str, item_ids: list[str] | None = None) -> None:
        if self.running:
            raise ValueError("A command is already running.")
        if action in {"start", "pilot", "reroll"} and str(self.state.get("active_step") or "") == "produce":
            from opsis.keyframes import missing_keyframe_error, missing_keyframe_ids
            from opsis.schema import load_json, validate_storyboard
            from opsis.storyboard import prepare_board

            board_path = Path(self.config["input"]).resolve()
            board = validate_storyboard(load_json(board_path))
            board, _ = prepare_board(board, storyboard_dir=board_path.parent)
            missing = missing_keyframe_ids(board, board_path.parent)
            if missing and not self.config.get("allow_t2v_fallback"):
                raise ValueError(missing_keyframe_error(board_path, missing)["error"])
        argv = build_command(self.config, self.state, action, item_ids)
        event_step = "contact-sheet" if action == "contact-sheet" else str(self.state.get("active_step") or "produce")
        events = _events_path(self.config, event_step)
        if events.exists():
            events.unlink()
        events.parent.mkdir(parents=True, exist_ok=True)
        out_dir = Path(self.config["out_dir"]).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        log_path = out_dir / LOG_NAME
        log_path.write_text("", encoding="utf-8")
        log_handle = log_path.open("ab")
        popen_kwargs: dict[str, Any] = {
            "shell": False,
            "stdin": subprocess.DEVNULL,
            "stdout": log_handle,
            "stderr": subprocess.STDOUT,
            "env": {**os.environ, "PYTHONUNBUFFERED": "1"},
        }
        if os.name == "posix":
            popen_kwargs["start_new_session"] = True
        launch = list(argv)
        systemd = _systemd_scope_prefix()
        if systemd:
            launch = systemd + launch
        self.proc = subprocess.Popen(launch, **popen_kwargs)
        log_handle.close()
        start_time = _proc_start_time(self.proc.pid)
        self.job = {
            "pid": self.proc.pid,
            "command": argv,
            "started_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "log_path": str(log_path),
            "events_path": str(events),
            "start_time": start_time,
        }
        job_path(self.config).write_text(json.dumps(self.job, indent=2) + "\n", encoding="utf-8")
        self.reader = EventReader(events)
        self.running = True
        self.attached = True
        self._cancel_requested = False
        self._log_offset = 0
        self._started = time.monotonic()
        self._finished_run = None
        self.assemble_banner = None
        self.assemble_idle = None
        self.assemble_error = None
        self._step = event_step
        self.logs.clear()
        self.state["run"]["status"] = "running"
        self.state["run"]["step"] = event_step

    def _drain_log_file(self) -> None:
        job = self.job or {}
        log_path = Path(str(job.get("log_path") or ""))
        if not log_path.is_file():
            return
        try:
            with log_path.open("rb") as handle:
                handle.seek(self._log_offset)
                chunk = handle.read()
                self._log_offset = handle.tell()
        except OSError:
            return
        if not chunk:
            return
        text = chunk.decode("utf-8", errors="replace")
        pending = getattr(self, "_log_pending", "")
        data = pending + text
        parts = data.replace("\r", "\n").split("\n")
        self._log_pending = parts.pop()
        for line in parts:
            if line:
                self.logs.append(line)

    def _record_descendants(self) -> None:
        pid = None
        if self.proc is not None:
            pid = self.proc.pid
        elif self.job:
            pid = int(self.job.get("pid") or 0)
        if not pid:
            return
        found = _linux_descendants(pid)
        self._descendants.update(found)

    def poll(self) -> None:
        if not self.running:
            return
        self._record_descendants()
        self._drain_log_file()
        if self.reader is not None:
            for event in self.reader.poll():
                apply_event(self.state, event)
        try:
            merge_checkpoint_qa(self.state, self.config["out_dir"])
        except Exception:  # noqa: BLE001 - a partial checkpoint must not break the dashboard
            pass
        if self.state.get("run"):
            started = self.job.get("started_at") if self.job else None
            if started:
                try:
                    t0 = datetime.strptime(started, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
                    self.state["run"]["elapsed_s"] = max(
                        0, int((datetime.now(timezone.utc) - t0).total_seconds())
                    )
                except ValueError:
                    self.state["run"]["elapsed_s"] = max(0, int(time.monotonic() - self._started))
        alive = False
        exit_code = None
        if self.proc is not None:
            exit_code = self.proc.poll()
            alive = exit_code is None
        elif self.job:
            alive = _pid_alive(int(self.job.get("pid") or 0), self.job.get("start_time"))
        if alive:
            return
        self._finalize(exit_code)

    def _finalize(self, exit_code: int | None) -> None:
        self._drain_log_file()
        if self.reader is not None:
            for event in self.reader.poll():
                apply_event(self.state, event)
        if self.proc is not None:
            try:
                self.proc.wait(timeout=1)
            except Exception:  # noqa: BLE001
                pass
            if exit_code is None:
                exit_code = self.proc.returncode
        self._kill_leftover_descendants()
        finished = dict(self.state.get("run") or {})
        if finished.get("status") == "running":
            finished["exit_code"] = 0 if exit_code == 0 else (exit_code if exit_code is not None else 1)
            finished["status"] = "passed" if finished["exit_code"] == 0 else "failed"
            finished["cancelled"] = bool(self._cancel_requested)
        self._finished_run = finished
        previous_running = [
            item["id"] for item in self.state.get("items") or [] if item.get("status") == "running"
        ]
        self.running = False
        self.attached = False
        self.proc = None
        try:
            self.refresh()
        except Exception:  # noqa: BLE001
            pass
        self.state["run"] = finished
        if self._step == "assemble":
            self._capture_assemble_result(finished)
        if self._cancel_requested:
            for item in self.state.get("items") or []:
                if item["id"] in previous_running and item.get("status") not in {"passed", "reused"}:
                    item["status"] = "failed"
                    item["error"] = "cancelled"
        step = self._step
        if step and step != "contact-sheet":
            for entry in self.state.get("steps") or []:
                if entry.get("id") == step:
                    entry["status"] = finished.get("status") or entry.get("status")
        job_file = job_path(self.config)
        if job_file.exists() and not self._cancel_requested:
            # Leave the job file for inspection; mark it finished.
            try:
                job = _read_job(job_file) or {}
                job["alive"] = False
                job["exit_code"] = finished.get("exit_code")
                job_file.write_text(json.dumps(job, indent=2) + "\n", encoding="utf-8")
            except OSError:
                pass

    def _capture_assemble_result(self, finished: dict[str, Any]) -> None:
        from opsis.assemble import format_assemble_summary, format_probe_check, relative_output_path, verify_assembled_file
        from opsis.schema import validate_storyboard

        out_dir = Path(self.config["out_dir"]).resolve()
        final = out_dir / "final.mp4"
        logs = list(self.logs)
        if finished.get("status") == "passed" and final.is_file():
            try:
                board = validate_storyboard(load_json(_resolved_storyboard(self.config)))
                expect_audio = any("audio muxed" in line for line in logs) or bool(self.config.get("audio"))
                # Prefer the manifest flag when present.
                manifest_path = out_dir / "manifest.json"
                if manifest_path.is_file():
                    try:
                        man = load_json(manifest_path)
                        if "audio_muxed" in man:
                            expect_audio = bool(man.get("audio_muxed"))
                    except (OSError, ValueError):
                        pass
                probe = verify_assembled_file(final, board, expect_audio=expect_audio)
                summary = format_assemble_summary(final, probe, audio_muxed=bool(probe.get("has_audio")))
                probe_line = format_probe_check(probe)
                self.assemble_banner = f"{summary}\n{probe_line}"
                rel = relative_output_path(final)
                self.assemble_idle = f"{rel} exists — play with: ffplay {rel}"
                self.assemble_error = None if probe.get("ok") else probe_line
            except Exception as exc:  # noqa: BLE001
                rel = relative_output_path(final)
                self.assemble_banner = f"Assemble complete: {rel}"
                self.assemble_idle = f"{rel} exists — play with: ffplay {rel}"
                self.assemble_error = str(exc)
            return
        phase = None
        tail_lines: list[str] = []
        for line in logs:
            if line.startswith("Assemble failed during "):
                phase = line.split("Assemble failed during ", 1)[-1].strip()
                tail_lines = []
                continue
            if phase:
                tail_lines.append(line)
        if phase:
            tail = "\n".join(tail_lines[-12:]).strip()
            self.assemble_error = f"Assemble failed during {phase}" + (f"\n{tail}" if tail else "")
            self.assemble_banner = self.assemble_error
            self.assemble_idle = self.assemble_error
        elif finished.get("status") == "failed":
            err = next((line for line in reversed(logs) if line.strip()), "assemble failed")
            self.assemble_error = err
            self.assemble_banner = err
            self.assemble_idle = err

    def cancel(self) -> None:
        if not self.running:
            return
        self._cancel_requested = True
        self._record_descendants()
        pid = self.proc.pid if self.proc is not None else int((self.job or {}).get("pid") or 0)
        if pid:
            _stop_tree(pid, self._descendants, self.proc)
        self.poll()
        if self.running:
            self._finalize(1)
        job_file = job_path(self.config)
        try:
            if job_file.exists():
                job_file.unlink()
        except OSError:
            pass

    def detach(self) -> None:
        """Leave the worker running and drop UI handles."""
        self.proc = None
        self.attached = False

    def close(self) -> None:
        # Disconnect-safe: closing the UI detaches instead of killing the job.
        self.detach()

    def _kill_leftover_descendants(self) -> None:
        _kill_leftover_descendants_impl(self._descendants)


def _systemd_scope_prefix() -> list[str] | None:
    if os.name != "posix":
        return None
    from shutil import which

    if not which("systemd-run"):
        return None
    try:
        proc = subprocess.run(
            ["systemd-run", "--user", "--scope", "--quiet", "true"],
            check=False, capture_output=True, timeout=2,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0:
        return None
    return ["systemd-run", "--user", "--scope", "--quiet", "--"]


def _linux_descendants(root: int) -> dict[int, str]:
    found: dict[int, str] = {}
    proc = Path("/proc")
    if not proc.is_dir():
        return found
    children: dict[int, list[int]] = {}
    starts: dict[int, str] = {}
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            text = (entry / "stat").read_text(encoding="utf-8")
            after = text.split(")")[-1].split()
            ppid = int(after[1])
            start = after[19]
            pid = int(entry.name)
        except (OSError, IndexError, ValueError):
            continue
        children.setdefault(ppid, []).append(pid)
        starts[pid] = start
    stack = [root]
    seen = {root}
    while stack:
        current = stack.pop()
        for child in children.get(current, []):
            if child in seen:
                continue
            seen.add(child)
            found[child] = starts.get(child, "")
            stack.append(child)
    return found


def _stop_tree(pid: int, descendants: dict[int, str], proc: subprocess.Popen[Any] | None) -> None:
    def _signal(target: int, sig: int) -> None:
        try:
            os.kill(target, sig)
        except (ProcessLookupError, PermissionError, OSError):
            pass

    _signal(pid, signal.SIGINT)
    deadline = time.time() + 5
    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            break
        if proc is None and not _pid_alive(pid):
            break
        time.sleep(0.1)
    extra = _linux_descendants(pid)
    descendants.update(extra)
    try:
        os.killpg(pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError, OSError):
        _signal(pid, signal.SIGTERM)
    for child, start in list(descendants.items()):
        if _pid_alive(child, start or None):
            _signal(child, signal.SIGTERM)
    time.sleep(2)
    try:
        os.killpg(pid, getattr(signal, "SIGKILL", signal.SIGTERM))
    except (ProcessLookupError, PermissionError, OSError):
        _signal(pid, getattr(signal, "SIGKILL", signal.SIGTERM))
    for child, start in list(descendants.items()):
        if _pid_alive(child, start or None):
            _signal(child, getattr(signal, "SIGKILL", signal.SIGTERM))
    if proc is not None:
        try:
            proc.wait(timeout=1)
        except Exception:  # noqa: BLE001
            pass


def _kill_leftover_descendants_impl(descendants: dict[int, str]) -> None:
    for child, start in list(descendants.items()):
        if _pid_alive(child, start or None):
            try:
                os.kill(child, signal.SIGTERM)
            except (ProcessLookupError, PermissionError, OSError):
                pass
    time.sleep(0.2)
    for child, start in list(descendants.items()):
        if _pid_alive(child, start or None):
            try:
                os.kill(child, getattr(signal, "SIGKILL", signal.SIGTERM))
            except (ProcessLookupError, PermissionError, OSError):
                pass


