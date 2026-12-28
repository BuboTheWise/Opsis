"""Batch progress and rolling time estimates for keyframe and video renders."""

from __future__ import annotations

import sys
import time
from contextvars import ContextVar, Token
from typing import Callable, Iterable


def format_duration(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    if total < 60:
        return f"{total}s"
    if total < 3600:
        minutes, secs = divmod(total, 60)
        return f"{minutes}m {secs:02d}s"
    hours, rest = divmod(total, 3600)
    return f"{hours}h {rest // 60}m"


def format_eta(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    if total < 60:
        return f"{total}s"
    minutes = max(1, int(round(total / 60)))
    if minutes < 60:
        return f"{minutes}m"
    hours, mins = divmod(minutes, 60)
    return f"{hours}h {mins}m"


def progress_tag(idx: int, total: int) -> str:
    pct = round(idx / total * 100) if total > 0 else 0
    return f"[{idx}/{total} · {pct}%]"


def _now() -> float:
    return time.monotonic()


class BatchProgress:
    """Track one run. Only shots actually rendered in this run affect the ETA."""

    def __init__(
        self,
        kind: str,
        shot_ids: Iterable[object],
        pending: Iterable[object] | None = None,
        *,
        clock: Callable[[], float] | None = None,
        label: str = "",
    ) -> None:
        self.kind = kind
        self.ids = [str(sid) for sid in shot_ids]
        self.positions = {sid: i for i, sid in enumerate(self.ids, 1)}
        self.pending = set(self.ids if pending is None else (str(sid) for sid in pending))
        self.clock = clock or _now
        self.label = label
        self.started = self.clock()
        self.shot_starts: dict[str, float] = {}
        self.rendered = 0
        self.render_seconds = 0.0

    def tag(self, sid: object) -> str:
        return progress_tag(self.positions[str(sid)], len(self.ids))

    def _print(self, sid: object, message: str) -> None:
        prefix = f"{self.label}: " if self.label else ""
        print(f"[opsis] {prefix}{self.tag(sid)} {self.kind} {sid} {message}", file=sys.stderr, flush=True)

    def begin(self, sid: object) -> None:
        self.shot_starts[str(sid)] = self.clock()

    def start(
        self,
        sid: object,
        attempt: int,
        backend: str,
        model: object = None,
        seed: int | None = None,
        error: str | None = None,
        expected_duration_s: float | None = None,
        measured_duration_s: float | None = None,
    ) -> None:
        details = f"attempt {attempt}, {backend}"
        if model:
            details += f", model {model}" if self.kind == "keyframe" else f", {model}"
        self._print(sid, f"({details}) ...")
        try:
            from opsis.ui_state import emit_item

            emit_item(
                str(sid),
                "running",
                stage="keyframes" if self.kind == "keyframe" else "produce",
                attempt=int(attempt),
                seed=None if seed is None else int(seed),
                error=error,
                expected_duration_s=expected_duration_s,
                measured_duration_s=measured_duration_s,
            )
        except Exception:  # noqa: BLE001 - progress events must never break a render
            pass

    def remaining_after(self, sid: object) -> int:
        return len(self.pending - {str(sid)})

    def eta(self, sid: object) -> float | None:
        if not self.rendered:
            return None
        return self.render_seconds / self.rendered * self.remaining_after(sid)

    def finish(
        self,
        sid: object,
        status: str,
        error: str | None = None,
        *,
        rendered: bool = True,
        artifact: str | None = None,
        attempt: int | None = None,
        seed: int | None = None,
        expected_duration_s: float | None = None,
        measured_duration_s: float | None = None,
    ) -> None:
        key = str(sid)
        now = self.clock()
        duration = max(0.0, now - self.shot_starts.pop(key, now))
        self.pending.discard(key)
        if status != "reused" and rendered:
            self.rendered += 1
            self.render_seconds += duration
        elapsed = format_duration(now - self.started)
        timing = f"elapsed {elapsed}"
        remaining = self.remaining_after(key)
        estimate = self.eta(key)
        if remaining > 0 and estimate is not None:
            timing += f" · ~{format_eta(estimate)} left"
        if status == "reused":
            message = f"reused ({timing})"
        elif status == "failed":
            reason = " ".join(str(error or "").split())
            message = f"failed in {format_duration(duration)}"
            if reason:
                message += f": {reason}"
            message += f" ({timing})"
        else:
            message = f"{status} in {format_duration(duration)} ({timing})"
        self._print(sid, message)
        try:
            from opsis.ui_state import emit_item

            stage = "keyframes" if self.kind == "keyframe" else "produce"
            if status in {"done", "passed"}:
                mapped, mapped_error = "passed", None
            elif status == "reused":
                mapped, mapped_error = "reused", None
            elif status == "failed":
                mapped, mapped_error = "failed", error
            else:
                mapped, mapped_error = "failed", status
            emit_item(
                str(sid),
                mapped,
                stage=stage,
                attempt=attempt,
                seed=seed,
                artifact=artifact,
                error=mapped_error,
                expected_duration_s=expected_duration_s,
                measured_duration_s=measured_duration_s,
            )
        except Exception:  # noqa: BLE001
            pass


_worker_progress: ContextVar[BatchProgress | None] = ContextVar("opsis_worker_progress", default=None)


def set_worker_progress(progress: BatchProgress) -> Token[BatchProgress | None]:
    return _worker_progress.set(progress)


def reset_worker_progress(token: Token[BatchProgress | None]) -> None:
    _worker_progress.reset(token)


def batch_progress(kind: str, shot_ids: Iterable[object], pending: Iterable[object]) -> BatchProgress:
    """Use the shared queue tracker when a distributed worker renders a single shot."""
    shared = _worker_progress.get()
    if shared is not None:
        return shared
    return BatchProgress(kind, shot_ids, pending)
