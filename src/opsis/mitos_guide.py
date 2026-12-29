"""Thin Mitos subclass for the Opsis guided path."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from mitos.action import KeyHint, NextAction
from mitos.app import MitosApp
from mitos.engine import TableEngine, next_payload
from mitos.logs import WangpLogParser
from mitos.remedies import Remedy, RemedyRegistry
from mitos.steps import StepModel

from opsis.ui_manifest import load_state


def _steps_from_disk(config: dict[str, Any]) -> StepModel:
    source = Path(config["input"])
    out_dir = Path(config["out_dir"])
    project = source.resolve().parent
    plan_done = source.is_file()
    key_done = (project / "keyframes" / "manifest.json").is_file()
    produce_done = (out_dir / "manifest.json").is_file()
    assemble_done = (out_dir / "final.mp4").is_file()
    rows = [
        {"id": "storyboard", "number": 1, "label": "Plan", "status": "done" if plan_done else "pending", "needs_work": not plan_done},
        {"id": "keyframes", "number": 2, "label": "Keyframes", "status": "done" if key_done else "pending", "needs_work": not key_done},
        {"id": "produce", "number": 3, "label": "Produce", "status": "done" if produce_done else "pending", "needs_work": not produce_done},
        {"id": "assemble", "number": 4, "label": "Assemble", "status": "done" if assemble_done else "pending", "needs_work": not assemble_done},
    ]
    model = StepModel.from_iterable(rows)
    model.open_on_first_needing_work()
    return model


class OpsisAdapter:
    tool = "opsis"

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config

    def load_steps(self, snapshot: dict[str, Any] | None = None) -> StepModel:
        return _steps_from_disk(self.config)

    def current_step_id(self) -> str:
        return self.load_steps().active_id or "storyboard"


def opsis_table(snapshot: dict[str, Any], steps: StepModel) -> NextAction:
    active = steps.active()
    step_id = active.id if active else "keyframes"
    items = snapshot.get("items") or []
    pending = [item for item in items if item.get("status") not in {"passed", "reused"}]
    labels = {
        "storyboard": "Finish the storyboard",
        "keyframes": "Make or refresh keyframes",
        "produce": "Produce the current shots",
        "assemble": "Assemble the final video",
    }
    if active and not active.needs_work and all(not step.needs_work for step in steps.steps):
        return NextAction(
            kind="done",
            step_id=step_id,
            title="Done",
            what="Nothing left to run",
            why="All Opsis steps are complete",
            how_many=0,
            command="opsis next --json",
            keys=[KeyHint("q", "Detach")],
        )
    return NextAction(
        kind="run_step",
        step_id=step_id,
        title=labels.get(step_id, step_id),
        what=labels.get(step_id, step_id),
        why="s runs only the current step and never chains steps",
        how_many=len(pending) or 1,
        command=f"opsis {step_id if step_id != 'storyboard' else 'storyboard'}",
        needs_confirm=step_id in {"produce", "assemble"},
        keys=[
            KeyHint("enter", "Run next action"),
            KeyHint("s", "Run current step only"),
            KeyHint("l", "Toggle raw log"),
            KeyHint("q", "Detach"),
        ],
    )


class OpsisGuide(MitosApp):
    tool = "opsis"

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        super().__init__(config)
        self.adapter = OpsisAdapter(self.config)
        self.engine = TableEngine(
            snapshot_fn=self._snapshot,
            steps_fn=self.adapter.load_steps,
            table=opsis_table,
            run_fn=self._run_step,
            tool=self.tool,
        )

    def _snapshot(self) -> dict[str, Any]:
        try:
            return load_state(self.config["input"], self.config.get("out_dir"))
        except Exception:
            return {"items": []}

    def step_adapter(self) -> OpsisAdapter:
        return self.adapter

    def next_engine(self) -> TableEngine:
        return self.engine

    def remedy_registry(self) -> RemedyRegistry:
        return RemedyRegistry(
            [Remedy("BLACK_FRAMES", "A shot is black.", "Check the still, then re-roll only the failed shots.")]
        )

    def log_parsers(self) -> list[WangpLogParser]:
        return [WangpLogParser()]

    def _run_step(self) -> dict[str, Any]:
        step = self.adapter.current_step_id()
        return {"ok": True, "step": step, "chained": False, "message": f"Ran {step} only."}


def opsis_next_payload(config: dict[str, Any]) -> dict[str, Any]:
    return next_payload(OpsisGuide(config).next_engine(), "opsis")
