"""Opsis Textual dashboard: a render-health monitor over ui-state/1."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import DataTable, Footer, ProgressBar, RichLog, Static

from opsis.progress import format_duration, format_eta
from opsis.qa import format_qa_stats
from opsis.mitos_guide import OpsisGuide
from opsis.ui_controller import Controller
from opsis.ui_gpu import format_gpu_vitals, read_gpu_vitals
from opsis.ui_progress import (
    anomaly_alerts,
    format_clip_cell,
    format_prop_badge,
    format_inner_progress,
    format_render_cell,
    health_counts,
    parse_renderer_progress,
)

IDLE_HINT = "Idle — press s to start/resume this step, 1-4 to switch steps, ? for help"


STEP_LABELS = {
    "storyboard": "Step 1 Plan",
    "keyframes": "Step 2 Keyframes",
    "produce": "Step 3 Produce",
    "assemble": "Step 4 Assemble",
}

HELP_TEXT = """Opsis dashboard help

Workflow
  1 Plan        storyboard is already loaded
  2 Keyframes   s starts or resumes stills
  3 Produce     s starts or resumes the video render
  4 Assemble    s builds final.mp4 from existing clips

Keys
  s          Start / resume this step only. It never chains through all four steps.
  q Ctrl+C   Detach safely (render keeps running)
  x          Stop the job (asks y/n)
  Space      Mark or unmark the highlighted shot
  r          Re-roll marked shots (or the highlighted shot)
  Enter / i  Inspect clip timing, QA, and file paths
  v          Cycle quality draft / fast / final
  b          Toggle best-effort
  c          Rebuild the contact sheet
  p          Show the prop review sheet path
  P          Run the prop pilot on three marked shots
  l          Show or hide the raw log
  f          Refresh from disk
  1-4        Switch steps
  ? / Esc    Close this help
"""


def _rough_eta(state: dict[str, Any], count: int) -> str:
    walls = []
    for item in state.get("items") or []:
        value = item.get("render_s")
        if isinstance(value, (int, float)) and value > 0:
            walls.append(float(value))
    if not walls or count <= 0:
        return "unknown"
    seconds = (sum(walls) / len(walls)) * count
    return format_eta(seconds)


def _step_status(state: dict[str, Any]) -> str:
    step = str(state.get("active_step") or "")
    label = STEP_LABELS.get(step, step)
    items = list(state.get("items") or [])
    pending = sum(1 for item in items if item.get("status") not in {"passed", "reused"})
    if step == "produce":
        action = f"s starts video for {pending} pending shots"
    elif step == "keyframes":
        action = f"s starts stills for {pending} pending shots"
    elif step == "assemble":
        action = "s builds final.mp4 from the clips already rendered"
    else:
        action = "s does not start a render on this step"
    return f"You are on {label}. {action}."


def _plain(value: Any) -> str:
    return "" if value is None else str(value)


def _fallback_text(fallback: Any) -> str:
    if not isinstance(fallback, dict) or not fallback:
        return "none"
    source = fallback.get("from") or "?"
    dest = fallback.get("to") or "?"
    reason = fallback.get("reason") or "model fallback"
    return f"{source} -> {dest} ({reason})"


def _home_prefix(path: str | None) -> str:
    if not path:
        return "not available"
    home = str(Path.home())
    if path.startswith(home):
        return "~" + path[len(home):]
    return path


class InspectModal(ModalScreen[None]):
    BINDINGS = [Binding("escape", "dismiss_modal", "Close")]

    def __init__(self, text: str) -> None:
        super().__init__()
        self._text = text

    def compose(self) -> ComposeResult:
        yield Static(self._text, id="ui-inspect")

    def action_dismiss_modal(self) -> None:
        self.dismiss(None)


class HelpModal(ModalScreen[None]):
    BINDINGS = [
        Binding("escape", "dismiss_modal", "Close"),
        Binding("?", "dismiss_modal", "Close"),
    ]

    def compose(self) -> ComposeResult:
        yield Static(HELP_TEXT, id="ui-help")

    def action_dismiss_modal(self) -> None:
        self.dismiss(None)


class PilotModal(ModalScreen[bool]):
    BINDINGS = [
        Binding("y", "yes", "Pilot first"),
        Binding("n", "no", "Full run"),
        Binding("escape", "no", "Full run"),
    ]

    def compose(self) -> ComposeResult:
        yield Static(
            "This storyboard has chained scenes. Render a pilot of the first chained scene first? "
            "Press y to pilot, n to start the full run.",
            id="ui-pilot",
        )

    def action_yes(self) -> None:
        self.dismiss(True)

    def action_no(self) -> None:
        self.dismiss(False)


class StartModal(ModalScreen[bool]):
    """Confirm a long start. y confirms; any other key cancels."""

    BINDINGS = [Binding("y", "yes", "Start")]

    def __init__(self, text: str) -> None:
        super().__init__()
        self._text = text

    def compose(self) -> ComposeResult:
        yield Static(self._text, id="ui-start")

    def action_yes(self) -> None:
        self.dismiss(True)

    def on_key(self, event) -> None:  # noqa: ANN001
        if event.key != "y":
            event.stop()
            self.dismiss(False)


class ConfirmModal(ModalScreen[bool]):
    BINDINGS = [
        Binding("y", "yes", "Stop"),
        Binding("n", "no", "Keep running"),
        Binding("escape", "no", "Keep running"),
    ]

    def compose(self) -> ComposeResult:
        yield Static(
            "Stop the running job? This sends SIGTERM to the worker. Press y to stop, n to keep it running.",
            id="ui-confirm",
        )

    def action_yes(self) -> None:
        self.dismiss(True)

    def action_no(self) -> None:
        self.dismiss(False)


class OpsisApp(OpsisGuide, App[None]):
    CSS = """
    Screen { layout: vertical; }
    #ui-header, #ui-steps, #ui-health, #ui-alert, #ui-inner, #ui-gpu, #ui-timing, #ui-message {
        height: auto;
        padding: 0 1;
    }
    #ui-alert { color: #ffcc66; }
    #ui-alert.assemble-ok { color: #7dcea0; }
    #ui-alert.assemble-fail { color: #ff6b6b; }
    #ui-health { color: #9cdcfe; }
    #ui-body { height: 1fr; }
    #ui-items { width: 3fr; }
    #ui-side { width: 2fr; }
    #ui-log { height: 1fr; }
    #ui-inspect-pane { height: auto; max-height: 14; }
    InspectModal, HelpModal { align: center middle; }
    #ui-inspect {
        width: 72;
        max-width: 90%;
        height: auto;
        padding: 1 2;
        background: $surface;
        border: solid $accent;
    }
    #ui-help {
        width: 72;
        max-width: 90%;
        height: auto;
        padding: 1 2;
        background: $surface;
        border: solid $accent;
    }
    """
    BINDINGS = [
        Binding("q", "quit_detach", "Detach", priority=True),
        Binding("ctrl+c", "quit_detach", "Detach", priority=True),
        Binding("1", "step_1", "Plan"),
        Binding("2", "step_2", "Keyframes"),
        Binding("3", "step_3", "Produce"),
        Binding("4", "step_4", "Assemble"),
        Binding("space", "toggle_mark", "Mark"),
        Binding("enter", "inspect", "Inspect"),
        Binding("i", "inspect", "Inspect"),
        Binding("f", "refresh", "Refresh"),
        Binding("s", "start_step", "Start"),
        Binding("r", "reroll", "Re-roll"),
        Binding("v", "cycle_quality", "Quality"),
        Binding("b", "toggle_best", "Best-effort"),
        Binding("c", "contact", "Contact"),
        Binding("p", "prop_review", "Prop review"),
        Binding("P", "prop_pilot", "Prop pilot"),
        Binding("x", "stop_job", "Stop"),
        Binding("l", "toggle_log", "Log"),
        Binding("?", "help", "Help"),
    ]

    def __init__(self, config: dict[str, Any]) -> None:
        OpsisGuide.__init__(self, config)
        App.__init__(self)
        self.config = dict(config)
        self.controller = Controller(config)
        self.marked: set[str] = set()
        self.highlight_id: str | None = None
        self.show_log = True
        self.inner: dict[str, Any] | None = None
        self._last_log_len = 0
        self._prev_handlers: dict[int, Any] = {}
        self._status_message: str | None = None
        self._item_columns: list[Any] = []

    def compose(self) -> ComposeResult:
        yield Static("", id="ui-header")
        yield Static("", id="ui-steps")
        yield Static("", id="ui-health")
        yield Static("", id="ui-alert")
        yield Static("", id="ui-inner")
        yield Static("", id="ui-gpu")
        with Horizontal(id="ui-body"):
            yield DataTable(id="ui-items", cursor_type="row")
            with Vertical(id="ui-side"):
                yield ProgressBar(id="ui-progress", total=100, show_eta=False)
                yield Static("", id="ui-timing")
                yield Static("", id="ui-inspect-pane")
                yield RichLog(id="ui-log", max_lines=1000, markup=False, highlight=False, wrap=True)
        yield Static("", id="ui-message")
        yield Footer()

    def on_mount(self) -> None:
        table = self.query_one("#ui-items", DataTable)
        self._item_columns = [
            table.add_column("ID", width=10),
            table.add_column("Section", width=7),
            table.add_column("Status", width=18),
            table.add_column("Clip E/M", width=17),
            table.add_column("Render", width=9),
            table.add_column("Try/Seed", width=12),
            table.add_column("QA"),
            table.add_column("Props", width=7),
        ]
        self._install_signals()
        self.refresh_view()
        self.set_interval(0.25, self._tick)
        self.set_interval(1.0, self._idle_refresh)
        self.set_interval(2.0, self._gpu_refresh)

    def on_resize(self) -> None:
        body = self.query_one("#ui-body")
        body.styles.layout = "vertical" if self.size.width < 100 else "horizontal"

    def _install_signals(self) -> None:
        import signal

        def _detach(signum, frame):  # noqa: ARG001
            self.controller.detach()
            self.exit()

        for sig in (getattr(signal, "SIGHUP", None), getattr(signal, "SIGTERM", None)):
            if sig is None:
                continue
            self._prev_handlers[sig] = signal.getsignal(sig)
            signal.signal(sig, _detach)

    def on_unmount(self) -> None:
        import signal

        try:
            self.controller.close()
        finally:
            for sig, handler in self._prev_handlers.items():
                signal.signal(sig, handler)

    def _tick(self) -> None:
        try:
            self.controller.poll()
        except Exception as exc:  # noqa: BLE001
            self._set_status(str(exc))
            return
        self._consume_logs()
        self.refresh_view()

    def _idle_refresh(self) -> None:
        if self.controller.running:
            return
        try:
            self.controller.refresh()
        except Exception as exc:  # noqa: BLE001
            self._set_status(str(exc))
            return
        self.refresh_view()

    def _gpu_refresh(self) -> None:
        text = format_gpu_vitals(read_gpu_vitals())
        self.query_one("#ui-gpu", Static).update(text)

    def _consume_logs(self) -> None:
        log = self.query_one("#ui-log", RichLog)
        lines = list(self.controller.logs)
        new = lines[self._last_log_len :]
        self._last_log_len = len(lines)
        for line in new:
            parsed = parse_renderer_progress(line)
            if parsed:
                self.inner = parsed
            if self.show_log:
                log.write(_plain(line))

    def refresh_view(self) -> None:
        state = self.controller.state
        project = state.get("project") or {}
        options = state.get("options") or {}
        active = str(state.get("active_step") or "")
        header = (
            f"Opsis | {_plain(project.get('name'))} | Profile: {_plain(project.get('hardware_profile'))} | "
            f"{_plain(options.get('backend'))} {_plain(options.get('quality'))} | "
            f"[bold reverse] {STEP_LABELS.get(active, active)} [/]"
        )
        self.query_one("#ui-header", Static).update(header)
        parts = []
        for step in state.get("steps") or []:
            label = f"Step {step.get('number')} {step.get('label')} [{step.get('status')}]"
            if step.get("id") == state.get("active_step"):
                label = f"[bold reverse]>{label}<[/]"
            parts.append(label)
        self.query_one("#ui-steps", Static).update(" -> ".join(parts))

        counts = health_counts(state)
        worker = self.controller.worker_status()
        run = state.get("run") or {}
        elapsed = format_duration(float(run.get("elapsed_s") or 0))
        eta = "--" if run.get("eta_s") is None else format_eta(float(run.get("eta_s") or 0))
        worker_txt = "idle"
        if worker.get("alive"):
            worker_txt = f"PID {worker.get('pid')} alive"
            if worker.get("detached"):
                worker_txt += " detached"
        health = (
            f"Passed {counts['passed']}  Failed {counts['failed']}  Retrying {counts['retrying']}  "
            f"Active {counts['active']}  Pending {counts['pending']}  Stale {counts['stale']}  Skipped {counts['skipped']}  "
            f"{counts['percent']}%  Elapsed {elapsed}  ETA {eta}  Worker {worker_txt}"
        )
        self.query_one("#ui-health", Static).update(health)
        alerts = anomaly_alerts(state)
        alert_widget = self.query_one("#ui-alert", Static)
        banner = self.controller.assemble_banner if state.get("active_step") == "assemble" else None
        if banner and not self.controller.running:
            alert_widget.update(banner)
            alert_widget.set_class(not bool(self.controller.assemble_error), "assemble-ok")
            alert_widget.set_class(bool(self.controller.assemble_error), "assemble-fail")
        else:
            alert_widget.update(" | ".join(alerts))
            alert_widget.set_class(False, "assemble-ok")
            alert_widget.set_class(False, "assemble-fail")
        self.query_one("#ui-inner", Static).update("Live: " + format_inner_progress(self.inner))

        self._show_prop_pilot_report()
        self._sync_item_table(state, run)
        total = counts["total"] or 1
        done = counts["passed"] + counts["failed"] + counts["skipped"]
        if state.get("active_step") == "assemble" and run.get("percent") is not None:
            self.query_one("#ui-progress", ProgressBar).update(progress=int(run.get("percent") or 0))
        else:
            self.query_one("#ui-progress", ProgressBar).update(progress=int(done / total * 100))
        completed = run.get("completed") if run.get("total") else done
        total_run = run.get("total") or counts["total"]
        if state.get("active_step") == "assemble" and run.get("shot_total"):
            completed = run.get("shot_index") or 0
            total_run = run.get("shot_total")
        self.query_one("#ui-timing", Static).update(
            f"{completed}/{total_run} | Elapsed {elapsed} | ETA {eta}"
        )
        self._update_inspector()
        self._refresh_status()

    def _item_row_values(self, item: dict[str, Any], run: dict[str, Any]) -> tuple[str, ...]:
        item_id = str(item["id"])
        shown = f"*{item_id}" if item_id in self.marked else item_id
        clip = format_clip_cell(item.get("duration_s"), item.get("measured_duration_s"))
        render = format_render_cell(item, run)
        attempt = "-" if item.get("attempt") is None else str(item.get("attempt"))
        seed = "-" if item.get("seed") is None else str(item.get("seed"))
        qa = _plain(item.get("error") or "")
        if not qa:
            warnings = item.get("qa_warnings") or ((item.get("qa_stats") or {}).get("warnings") if isinstance(item.get("qa_stats"), dict) else None) or []
            if warnings:
                qa = "warn " + ", ".join(str(c) for c in warnings)
        status = item.get("assemble_status") or item.get("status")
        if item.get("segment_progress") and str(status) in {"running", "queued", "passed", "reused", "failed"}:
            if str(status) == "running" or (
                item.get("segment_index") and item.get("segment_count")
                and int(item.get("segment_index") or 0) < int(item.get("segment_count") or 0)
            ):
                status = f"{status} {item['segment_progress']}"
            elif item.get("segment_count"):
                status = f"{status} {item['segment_progress']}"
        return (
            shown,
            _plain(item.get("section")),
            _plain(status),
            clip,
            render,
            f"{attempt} / {seed}",
            qa,
            format_prop_badge(item.get("prop_qa")),
        )

    def _sync_item_table(self, state: dict[str, Any], run: dict[str, Any]) -> None:
        table = self.query_one("#ui-items", DataTable)
        items = list(state.get("items") or [])
        wanted = [str(item["id"]) for item in items]
        existing = [str(row.key.value) for row in table.ordered_rows]
        if existing != wanted:
            scroll_x = table.scroll_x
            scroll_y = table.scroll_y
            cursor_row = table.cursor_row
            selected = self.highlight_id
            table.clear()
            for item in items:
                table.add_row(*self._item_row_values(item, run), key=str(item["id"]))
            restore_row = None
            if selected:
                try:
                    restore_row = table.get_row_index(selected)
                except Exception:  # noqa: BLE001
                    restore_row = None
            if restore_row is None and cursor_row is not None and 0 <= cursor_row < table.row_count:
                restore_row = cursor_row
            if restore_row is not None:
                table.move_cursor(row=restore_row, scroll=False)
            table.scroll_to(x=scroll_x, y=scroll_y, animate=False)
            return
        columns = self._item_columns or list(table.columns.keys())
        for item in items:
            key = str(item["id"])
            values = self._item_row_values(item, run)
            for column, value in zip(columns, values):
                current = table.get_cell(key, column)
                if str(current) != str(value):
                    table.update_cell(key, column, value)

    def _qa_detail_text(self, item: dict[str, Any] | None) -> str:
        if not item:
            return "none"
        error = item.get("error") or ""
        warnings = item.get("qa_warnings") or []
        if not error and warnings:
            error = "warn " + ", ".join(str(c) for c in warnings)
        if not error:
            error = "none"
        stats_text = format_qa_stats(item.get("qa_stats") if isinstance(item.get("qa_stats"), dict) else None)
        if stats_text:
            return f"{error}\n{stats_text}"
        return str(error)

    def _set_status(self, text: str | None) -> None:
        self._status_message = text
        self._refresh_status()

    def _refresh_status(self) -> None:
        if self._status_message:
            text = self._status_message
        elif self.controller.running and (self.controller.state.get("active_step") == "assemble" or self.controller._step == "assemble"):
            text = str((self.controller.state.get("run") or {}).get("message") or "Assembling…")
        elif not self.controller.running:
            if (
                self.controller.state.get("active_step") == "assemble"
                and self.controller.assemble_idle
            ):
                text = self.controller.assemble_idle
            else:
                text = _step_status(self.controller.state)
        else:
            text = ""
        self.query_one("#ui-message", Static).update(text)

    def _current_item(self) -> dict[str, Any] | None:
        table = self.query_one("#ui-items", DataTable)
        if table.row_count == 0:
            return None
        row = table.cursor_row
        items = self.controller.state.get("items") or []
        if row is None or row < 0 or row >= len(items):
            return items[0] if items else None
        item = items[row]
        self.highlight_id = str(item["id"])
        return item

    def _update_inspector(self) -> None:
        item = self._current_item()
        artifacts = self.controller.state.get("artifacts") or {}
        if not item:
            self.query_one("#ui-inspect-pane", Static).update("No shot selected")
            return
        run = self.controller.state.get("run") or {}
        text = (
            f"{item.get('id')}  {item.get('status')}  attempt {item.get('attempt') or '-'}\n"
            f"Clip: {format_clip_cell(item.get('duration_s'), item.get('measured_duration_s'))}  "
            f"Render: {format_render_cell(item, run)}\n"
            f"QA: {self._qa_detail_text(item)}\n"
            f"fallback: {_fallback_text(item.get('model_fallback'))}\n"
            f"artifact: {_home_prefix(item.get('artifact'))}\n"
            f"manifest: {_home_prefix(artifacts.get('manifest'))}"
        )
        self.query_one("#ui-inspect-pane", Static).update(text)

    def on_data_table_row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        if event.row_key is not None:
            self.highlight_id = str(event.row_key.value)
            self._update_inspector()

    def action_step_1(self) -> None:
        self._select("storyboard")

    def action_step_2(self) -> None:
        self._select("keyframes")

    def action_step_3(self) -> None:
        self._select("produce")

    def action_step_4(self) -> None:
        self._select("assemble")

    def _select(self, step: str) -> None:
        try:
            self.controller.select_step(step)
        except ValueError as exc:
            self._set_status(str(exc))
            return
        self.marked.clear()
        self._status_message = None
        self.refresh_view()

    def action_toggle_mark(self) -> None:
        item = self._current_item()
        if not item:
            return
        item_id = str(item["id"])
        if item_id in self.marked:
            self.marked.remove(item_id)
        else:
            self.marked.add(item_id)
        self.refresh_view()

    def action_inspect(self) -> None:
        item = self._current_item() or {}
        artifacts = self.controller.state.get("artifacts") or {}
        run = self.controller.state.get("run") or {}
        text = "\n".join([
            f"id: {item.get('id')}",
            f"status: {item.get('status')}",
            f"clip: {format_clip_cell(item.get('duration_s'), item.get('measured_duration_s'))}",
            f"render: {format_render_cell(item, run)}",
            f"error: {item.get('error') or 'none'}",
            *(self._qa_detail_text(item).splitlines()[1:] if item.get("qa_stats") else []),
            f"artifact: {_home_prefix(item.get('artifact'))}",
            f"manifest: {_home_prefix(artifacts.get('manifest'))}",
            f"contact sheet: {_home_prefix(artifacts.get('contact_sheet'))}",
            f"final: {_home_prefix(artifacts.get('final'))}",
        ])
        self.push_screen(InspectModal(text))

    def action_refresh(self) -> None:
        try:
            if self.controller.running:
                self.controller.poll()
            else:
                self.controller.refresh()
        except Exception as exc:  # noqa: BLE001
            self._set_status(str(exc))
        else:
            if not self.controller.running:
                self._status_message = None
        self.refresh_view()

    def action_start_step(self) -> None:
        plan = self._start_plan()
        if plan is not None:
            def _confirmed(confirm: bool | None) -> None:
                if confirm:
                    self._start_after_confirm()

            self.push_screen(StartModal(plan), _confirmed)
            return
        self._start_after_confirm()

    def _start_after_confirm(self) -> None:
        if self._needs_pilot_prompt():
            def _done(confirm: bool | None) -> None:
                if confirm:
                    self._launch("pilot")
                else:
                    self._launch("start")

            self.push_screen(PilotModal(), _done)
            return
        self._launch("start")

    def _start_plan(self) -> str | None:
        step = str(self.controller.state.get("active_step") or "")
        items = list(self.controller.state.get("items") or [])
        pending = [
            item for item in items
            if item.get("status") in {"queued", "failed", "stale", None}
        ]
        if step == "produce":
            count = len(pending) or len(items)
        elif step == "keyframes" and len(pending) > 3:
            count = len(pending)
        else:
            return None
        label = STEP_LABELS.get(step, step)
        eta = _rough_eta(self.controller.state, count)
        return (
            f"{label}: {count} shots. Rough ETA {eta}. "
            "Press y to start. Any other key cancels."
        )

    def _needs_pilot_prompt(self) -> bool:
        step = str(self.controller.state.get("active_step") or "")
        if step != "produce":
            return False
        out_dir = Path(self.controller.config["out_dir"])
        if (out_dir / "manifest.json").is_file():
            return False
        try:
            from opsis.schema import load_json, validate_storyboard
            from opsis.scenes import group_scenes

            board = validate_storyboard(load_json(self.controller.config["input"]))
            return any(scene.get("chained") for scene in group_scenes(board))
        except Exception:  # noqa: BLE001
            return False

    def action_reroll(self) -> None:
        ids = list(self.marked)
        if not ids:
            item = self._current_item()
            if item:
                ids = [str(item["id"])]
        self._launch("reroll", ids)

    def action_contact(self) -> None:
        self._launch("contact-sheet")

    def _show_prop_pilot_report(self) -> None:
        if self.controller.running or self._status_message:
            return
        project = Path(str((self.controller.state.get("project") or {}).get("input") or "."))
        report_path = project.resolve().parent / "prop-pilot" / "prop-pilot-report.json"
        if not report_path.is_file():
            return
        try:
            from opsis.prop_pilot import format_verdict_table

            report = json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        report["report_path"] = str(report_path)
        self._status_message = format_verdict_table(report)

    def action_prop_pilot(self) -> None:
        ids = list(self.marked)
        if len(ids) != 3:
            self._set_status("Mark exactly three prop shots, then press P.")
            return
        self.controller.config["prop_pilot_shots"] = ids
        self.controller.config["prop_pilot_seeds"] = "11,22,33"
        self._launch("prop-pilot", ids)

    def action_prop_review(self) -> None:
        review = ((self.controller.state.get("artifacts") or {}).get("prop_review"))
        path = Path(review) if review else None
        if path is None or not path.is_file():
            project = Path(str((self.controller.state.get("project") or {}).get("input") or "."))
            candidate = project.resolve().parent / "keyframes" / "prop-review.png"
            path = candidate if candidate.is_file() else None
        if path is None:
            self._set_status("No prop-review.png yet. Run keyframes with prop QA first.")
            return
        self._set_status(str(path))

    def _launch(self, action: str, item_ids: list[str] | None = None) -> None:
        if self.controller.running:
            self._set_status("A command is already running.")
            return
        try:
            self.controller.start(action, item_ids)
        except (ValueError, OSError) as exc:
            self._set_status(str(exc))
            return
        self._status_message = None
        self.controller.assemble_banner = None
        self.controller.assemble_idle = None
        self.controller.assemble_error = None
        self._last_log_len = 0
        self.query_one("#ui-log", RichLog).clear()
        self.refresh_view()

    def action_cycle_quality(self) -> None:
        if self.controller.running:
            self._set_status("A command is already running.")
            return
        order = ["draft", "fast", "final"]
        current = str(self.controller.state["options"].get("quality") or "draft")
        nxt = order[(order.index(current) + 1) % len(order)] if current in order else "draft"
        self.controller.state["options"]["quality"] = nxt
        self.config["quality"] = nxt
        self.config["quality_changed"] = True
        self.controller.config["quality"] = nxt
        self.controller.config["quality_changed"] = True
        self.refresh_view()

    def action_toggle_best(self) -> None:
        if self.controller.running:
            self._set_status("A command is already running.")
            return
        options = self.controller.state["options"]
        options["allow_best_effort"] = not bool(options.get("allow_best_effort"))
        self.refresh_view()

    def action_toggle_log(self) -> None:
        self.show_log = not self.show_log
        self.query_one("#ui-log", RichLog).display = self.show_log

    def action_stop_job(self) -> None:
        if not self.controller.running:
            self._set_status("No running job to stop.")
            return

        def _done(confirm: bool | None) -> None:
            if confirm:
                self.run_worker(self._cancel_worker, thread=True)

        self.push_screen(ConfirmModal(), _done)

    def _cancel_worker(self) -> None:
        self.controller.cancel()

    def action_help(self) -> None:
        if isinstance(self.screen, HelpModal):
            self.screen.dismiss(None)
            return
        self.push_screen(HelpModal())

    def action_quit_detach(self) -> None:
        self.controller.detach()
        self.exit()


def run_app(config: dict[str, Any]) -> int:
    OpsisApp(config).run()
    return 0
