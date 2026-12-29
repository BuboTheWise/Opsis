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

from opsis.staleness import opening_step
from opsis.ui_manifest import load_state


def _steps_from_disk(config: dict[str, Any]) -> StepModel:
    source = Path(config["input"])
    plan_done = source.is_file()
    opening = "storyboard" if not plan_done else "keyframes"
    assemble_status = "queued"
    try:
        key = load_state(config["input"], config["out_dir"], step="keyframes")
        produce = load_state(config["input"], config["out_dir"], step="produce")
        assemble_status = str(
            next((step.get("status") for step in produce.get("steps") or [] if step.get("id") == "assemble"), "queued")
        )
        if plan_done:
            opening = opening_step(list(key.get("items") or []), list(produce.get("items") or []), assemble_status)
    except Exception:
        opening = "keyframes" if plan_done else "storyboard"
    order = ["storyboard", "keyframes", "produce", "assemble"]
    labels = {"storyboard": "Plan", "keyframes": "Keyframes", "produce": "Produce", "assemble": "Assemble"}
    rows = []
    for index, step_id in enumerate(order, start=1):
        done = plan_done and order.index(step_id) < order.index(opening)
        if step_id == "assemble" and assemble_status == "passed":
            done = True
        rows.append(
            {
                "id": step_id,
                "number": index,
                "label": labels[step_id],
                "status": "done" if done else "pending",
                "needs_work": not done,
            }
        )
    model = StepModel.from_iterable(rows)
    model.select(opening if plan_done or opening == "storyboard" else "storyboard")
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
