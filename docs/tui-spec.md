# Opsis terminal UI specification

Status: **implemented**. This document defines `opsis tui`, a keyboard-first terminal view of the Opsis pipeline. Opsis and Melos implement the same `ui-state/1` and `ui-event/1` contracts independently; neither package depends on the other.

The existing deterministic CLI remains the only way to execute work. A small local model (about 9B) on a standalone 16 GB BC-250 box continues to drive every numbered step through the CLI, without installing or opening the TUI.

## 1. Architecture

```d2
direction: down
engine: Layer 1 - Existing opsis CLI verbs {
  shape: rectangle
}
data: Layer 1 - Manifests + NDJSON events {
  state: ui-state/1
}
tui: Layer 2 - opsis tui (Textual)
future: Layer 3 - Future web or desktop UI
engine -> data: writes
data -> tui: reads
data -> future: reads
tui -> engine: launches CLI subprocess
future -> engine: launches CLI subprocess
```

| Layer | Responsibility |
|---|---|
| 1. Deterministic engine and state/event contract | Existing CLI verbs, existing manifests, optional NDJSON progress events, and a standard-library-only adapter that produces `ui-state/1`. |
| 2. Thin terminal UI | Textual renders `ui-state/1`, displays logs, and launches existing CLI verbs as managed child processes. |
| 3. Future web/desktop UI | Any later frontend reads the same state and events and invokes the same CLI verbs. |

Rules for every layer:

- The UI never renders, runs QA, chooses seeds, retries, or edits `shots.json`, keyframes, or manifests itself.
- Existing CLI behavior, exit codes, human-readable output, and `--json` output stay unchanged when the new optional flags are absent.
- Existing manifest schemas stay readable. No migration is required.
- VRAM handoff, QA gates, and provenance remain inside the existing CLI.
- v1 targets Linux. Distributed multi-GPU, shard, and shared-queue rendering remain available through the existing CLI.

## 2. Pipeline steps and inputs

| Step | id | Label | CLI verb | Source of truth |
|---|---|---|---|---|
| 1 | storyboard | Plan | `opsis storyboard` (run from the CLI before opening the TUI) | `shots.json` |
| 2 | keyframes | Keyframes + contact sheet | `opsis keyframes` | `<project-dir>/keyframes/manifest.json` |
| 3 | produce | Video production + contact sheet | `opsis produce` | `<out-dir>/manifest.json` |
| 4 | assemble | Assemble | `opsis assemble` | `<out-dir>/final.mp4` |

These steps combine the README workflow: Step 1 is planning, Step 2 is keyframes, and Step 3 covers both the draft cut (`draft` quality) and the full production cut or surgical rerender. Step 4 rebuilds the assembled video from existing clips.

Definitions used below:

- `<project-dir>` is the directory containing the resolved `shots.json`.
- `<out-dir>` is `--out-dir` when given, otherwise `<project-dir>/renders`.
- All paths passed to child commands are absolute, resolved against the current working directory when the TUI starts.
- Event files live in `<project-dir>/.opsis-ui/<step>.events.jsonl`. They are local runtime data and must not be committed.

The input may be `shots.json` (`opsis-storyboard/1`) or an `opsis-job/1` file. For a job file, resolve its `storyboard` path relative to the job file, as `_resolve_produce_inputs` does.

## 3. Layer 1 — Shared state (`ui-state/1`)

`src/opsis/ui_state.py` uses only the Python standard library (Python 3.10+). It must not import Textual, Rich, or any rendering backend.

Example state:

```json
{
  "schema": "ui-state/1",
  "app": "opsis",
  "project": {
    "name": "demo",
    "input": "/home/<user>/project/shots.json",
    "out_dir": "/home/<user>/project/renders",
    "hardware_profile": "bc250-16g"
  },
  "active_step": "keyframes",
  "steps": [
    {
      "number": 1,
      "id": "storyboard",
      "label": "Plan",
      "status": "passed"
    },
    {
      "number": 2,
      "id": "keyframes",
      "label": "Keyframes + contact sheet",
      "status": "queued"
    },
    {
      "number": 3,
      "id": "produce",
      "label": "Video production + contact sheet",
      "status": "queued"
    },
    {
      "number": 4,
      "id": "assemble",
      "label": "Assemble",
      "status": "queued"
    }
  ],
  "items": [
    {
      "id": "shot-001",
      "label": "shot-001",
      "section": "i2v",
      "stage": "produce",
      "status": "queued",
      "duration_s": 6.5,
      "attempt": null,
      "seed": 1000,
      "artifact": null,
      "error": null
    }
  ],
  "run": {
    "run_id": null,
    "step": null,
    "status": "queued",
    "cancelled": false,
    "elapsed_s": 0,
    "eta_s": null,
    "completed": 0,
    "total": 0,
    "exit_code": null,
    "item_ids": []
  },
  "artifacts": {
    "manifest": null,
    "contact_sheet": null,
    "final": null,
    "review": null,
    "history": []
  },
  "options": {
    "backend": "wangp-cli",
    "quality": "draft",
    "allow_best_effort": false
  },
  "warnings": []
}
```

Field rules:

- Every field shown is always present. Unknown values are `null`.
- Status values for steps, items, and runs are exactly `queued`, `running`, `passed`, `failed`, `reused`, `stale`. Cancellation is represented by `run.cancelled = true`; a cancelled run has status `failed`.
- `project`, item, and artifact paths are absolute local paths or `null`. Frontends display paths under the current home directory with that prefix replaced by `~`.
- `items` preserves storyboard order. Item ids are unique strings.
- `duration_s` is the media duration in seconds. `attempt` and `seed` are integers or `null`.
- `run.elapsed_s` and `run.eta_s` are non-negative seconds. `eta_s = null` means unknown.
- `run.item_ids` lists the items targeted by the current run. `run.total` is its length. `run.completed` counts targeted items whose status is `passed`, `failed`, or `reused`.
- `artifacts.history` is a list of absolute paths, empty when there is no history.
- `warnings` is a list of strings.
- Readers ignore unknown additional fields within version 1. A different major schema is rejected.

### 3.1 Functions in `ui_state.py`

| Function | Behavior |
|---|---|
| `make_item(id, *, label=None, section="", stage="produce", status="queued", duration_s=None, attempt=None, seed=None, artifact=None, error=None) -> dict` | Return one item. `id` is converted to `str`; `label` defaults to that id. |
| `make_state(project, steps, items, active_step, *, artifacts=None, options=None, warnings=None) -> dict` | Return a complete state with `schema = "ui-state/1"`, `app = "opsis"`, and the initial run object shown above. If `artifacts` or `options` is omitted, use the defaults shown in the example; if provided, merge the provided keys over a fresh copy of those defaults. |
| `validate_state(state) -> dict` | Return the same state if valid; otherwise raise `ValueError`. Check schema, app, required top-level fields, all status values, unique item ids, and that `active_step` is one of the step ids. |
| `apply_event(state, event) -> dict` | Apply one event in place and return the state, following section 4.3. |

## 4. Layer 1 — NDJSON progress events (`ui-event/1`)

### 4.1 Transport

Add optional `--progress-jsonl PATH` to `opsis keyframes`, `opsis produce`, `opsis assemble`, and `opsis contact-sheet`.

- The command creates the parent directory, truncates `PATH`, and writes one UTF-8 JSON object per line, flushing after every line.
- Each invocation is one run. `run_id` is `uuid.uuid4().hex[:16]`; `seq` starts at 1 and increases by 1 per event.
- Events never go to stdout or stderr, so `--json` output remains parseable.
- Without `--progress-jsonl`, no event file is written.
- If `PATH` resolves to the command's input file, or its basename is `manifest.json`, `shots.json`, `job.json`, reject it before executing: print `--progress-jsonl must name a separate event file` to stderr and return 2.
- If writing an event fails with `OSError`, print one warning to stderr, disable further event writing for that run, and let the command continue.

### 4.2 Event object

```json
{
  "schema": "ui-event/1",
  "app": "opsis",
  "run_id": "3f2a9c1d8b7e6a50",
  "seq": 2,
  "type": "item",
  "step": "produce",
  "elapsed_s": 1.5,
  "eta_s": null,
  "item_ids": [],
  "item": {
    "id": "shot-001",
    "status": "running",
    "stage": "produce",
    "attempt": 1,
    "seed": 1000,
    "artifact": null,
    "error": null
  },
  "exit_code": null,
  "cancelled": false,
  "message": null
}
```

Every event contains all of these fields.

| `type` | Meaning |
|---|---|
| `run_started` | First event. The CLI wrapper writes it with empty `item_ids`. The engine may write a second `run_started` once it knows the targeted items; that second event replaces the targeted list. |
| `item` | Updates one work item. `item` is an object with the seven fields shown above. |
| `run_finished` | Last event. Contains `exit_code`, `cancelled`, and an optional `message`. |

`step` is `keyframes`, `produce`, `assemble`, or `contact-sheet`.

### 4.3 Writer, reader, and reducer

Implement these in `src/opsis/ui_state.py`:

- `EventWriter(path, step, clock=time.monotonic)` and `EventWriter.emit(type, *, item=None, item_ids=None, exit_code=None, cancelled=False, message=None) -> dict`. Use a `threading.Lock` so concurrent writes do not interleave.
- `event_session(path, step)`: context manager that installs an `EventWriter` in a `ContextVar` and restores the previous value on exit. `current_writer() -> EventWriter | None` returns the active writer.
- `emit_item(id, status, *, stage, attempt=None, seed=None, artifact=None, error=None) -> None`: emit an item event if a writer is active; otherwise do nothing.
- `emit_targets(item_ids) -> None`: emit the second `run_started` with the targeted ids if a writer is active; otherwise do nothing.
- `EventReader(path)` with `poll() -> list[dict]` and a `warnings` list:
  - Open in binary mode and remember the byte offset.
  - A missing file returns an empty list.
  - Return only complete newline-terminated lines. Leave a trailing partial line unread until a later poll.
  - If the file size becomes smaller than the saved offset, restart at offset 0.
  - Skip blank lines. For invalid UTF-8, invalid JSON, a non-object, a wrong schema, or a wrong app, append a warning containing the byte offset and skip that line.
  - Skip events with an unknown `type` and append a warning.
- `apply_event`:
  - `run_started`: if `run_id` differs from `state.run.run_id`, reset `run` to its initial values and store the new `run_id` and `step`. If `item_ids` is non-empty, set `run.item_ids` to that list and set each existing targeted item to `queued`. Set `run.status = "running"`.
  - `item`: find the item by id. If absent, append `make_item(...)` with the event's values. Otherwise always replace `status`, `stage`, and `error`; replace `attempt`, `seed`, and `artifact` only when the event value is not `null`.
  - `run_finished`: store `exit_code` and `cancelled`; set `run.status` to `passed` when `exit_code == 0`, otherwise `failed`. If any targeted item is still `running`, set it to `failed` and set its error to `cancelled` when cancelled, otherwise `run ended before item finished`.
  - Ignore an event whose `run_id` differs from the current run unless it is `run_started`.
  - For every applied event, copy `elapsed_s` and `eta_s` into `run`, recompute `completed` and `total`, and set the matching pipeline step's status to `run.status` (`contact-sheet` events do not change a pipeline step).
  - On a successful `run_finished`, before recomputing counts, set `run.item_ids` to the targeted ids that exist in `state.items` and are not `queued`. This excludes unused later attempts when Melos stops after a passing take.
  - Readers return events in file order; the reducer does not store a separate history of sequence numbers.

### 4.4 Timing and ETA

`EventWriter` computes `elapsed_s` from its clock. For ETA it keeps the durations of the last five items that reached `passed` or `failed`, excluding `reused` items.

- Start an item's timer on its first `running` event in the run.
- When the item reaches `passed` or `failed`, record its duration once.
- `eta_s` is `null` until at least one duration is recorded. Then it is the average recorded duration multiplied by the number of targeted items not yet `passed`, `failed`, or `reused`.
- On `run_finished`, `eta_s` is `0` for exit code 0 and `null` otherwise.

## 5. Layer 1 — Manifest adapter

`src/opsis/ui_manifest.py` exposes:

```python
def load_state(
    input_path: str | Path,
    out_dir: str | Path | None = None,
    *,
    step: str = "produce",
    profile: str | None = None,
    backend: str | None = None,
) -> dict: ...
```

It is read-only, uses no Textual imports, starts no subprocesses, and returns a validated `ui-state/1`. If the input file is missing, invalid JSON, or not the expected schema, raise `ValueError` with the input filename and reason. If an optional manifest is missing, treat it as absent. If an optional manifest cannot be parsed or is not an object, treat it as absent and append a warning naming that file. Resolve relative artifact paths against the directory containing the manifest that records them.

### 5.1 Project and options

- `project.name`: name of `<project-dir>`.
- `project.hardware_profile`: first non-empty value among `profile`, `OPSIS_PROFILE`, `profile` in `opsis.hardware.load_config()`, render manifest `hardware_selection.profile`, storyboard `profile`, and `auto`.
- `options.backend`: first value among `backend`, render manifest `backend` if it is one of `mock`, `wangp-cli`, `wangp-mcp`, `comfyui`, the input job's `backend` (or `mock` when the input is an `opsis-job/1` without `backend`), saved config `backend` if valid, and `wangp-cli`. The TUI therefore does not silently render mock clips when the user has a real backend configured.
- `options.quality`: render manifest `quality` if it is `draft`, `fast`, or `final`; otherwise `draft`.
- `options.allow_best_effort`: boolean render manifest `allow_best_effort`, default `false`.

### 5.2 Items

Create one item per `shots[]` entry, in order. Set `id` and `label` to the shot id, `section` to `mode` (default `i2v`), `duration_s` to the shot duration, and `seed` to the shot seed.

When `step == "keyframes"`, set `stage = "keyframes"` and read `<project-dir>/keyframes/manifest.json`:

- Read `keyframes[<id>]`. If absent, the item stays `queued`.
- `status = "passed"` maps to `passed`; if the id is also in the manifest's `skipped` list, map to `reused`.
- `status = "failed"` maps to `failed`; copy `error`.
- `attempt` = `generation`; `seed` = recorded `seed` when present; `artifact` = recorded `output`.
- If the still exists and its stored `prompt_hash` is missing or differs from the current effective keyframe inputs, set the item to `stale`.

For every other step, set `stage = "produce"` and read `<out-dir>/manifest.json`:

- Find the attempt for this shot in `attempts[]` with the highest `attempt`, matching `shot_id`. Copy its `attempt` and `seed`.
- If `selected_clips[<id>]` exists, use its `status` and `output`: `passed` → `passed`, `failed` → `failed`, `missing` → `queued`.
- Otherwise use the latest attempt's `status` and `output`, mapping `passed` and `failed` directly.
- If the resulting status is `passed` and the latest attempt has `backend_detail == "reused existing clip"`, set `reused`.
- If the id is in `failed_shots`, set `failed`.
- For a failed item, set `error` to the latest attempt's `failure_codes` joined by `, `, or `render failed` if there are none.
- If a passed or reused clip's keyframe file hash or motion inputs differ from the values stored on `selected_clips`, set the item to `stale`.

For either view, if an item is `passed` or `reused` and its artifact is missing on disk, set the item to `queued`, set `artifact` to `null`, and append a warning.

### 5.3 Steps and artifacts

- Step 1 `storyboard`: `passed`, because a valid storyboard was loaded.
- Step 2 `keyframes`: derive from the keyframe manifest's per-shot statuses using the aggregation below.
- Step 3 `produce`: derive from the render manifest's per-shot statuses using the aggregation below.
- Step 4 `assemble`: `passed` if `<out-dir>/final.mp4` exists and the render manifest `status` is `passed` or `best_effort`; otherwise `queued`.
- Aggregation: no manifest → `queued`; manifest `status == "running"` → `running`; any failed item → `failed`; any stale item → `queued`; all items `passed` or `reused` → `passed` (or `reused` if every item is `reused`); otherwise `queued`.
- `artifacts.manifest`: the active view's manifest if it exists.
- `artifacts.contact_sheet`: `outputs.contact_sheet` from the active manifest if it is a string; otherwise `contact-sheet.jpg` beside that manifest if it exists.
- `artifacts.final`: `<out-dir>/final.mp4` if it exists.
- `artifacts.review`: the same value as `artifacts.contact_sheet`.


## 6. Layer 1 — Emitting events from the CLI

Wrap command execution in `main()` of `src/opsis/cli.py`. When `--progress-jsonl` is present:

1. Validate the event path and enter `event_session`.
2. Emit `run_started`.
3. Call the existing command handler.
4. On return, emit `run_finished` with the returned exit code.
5. On `KeyboardInterrupt`, emit `run_finished` with exit code 130 and `cancelled = true`, then re-raise.
6. On any other exception, emit `run_finished` with exit code 1 and the exception class name, then re-raise.

During an event-enabled command only, install a SIGTERM handler in the main thread that raises `KeyboardInterrupt`, and restore the previous handler afterward. This lets existing cleanup and VRAM restoration run when the TUI cancels a command.

Engine hooks:

- In `BatchProgress.start`, emit `running` for the shot. Map `kind == "keyframe"` to stage `keyframes` and all other kinds to `produce`.
- Add optional keyword arguments `seed=None` and `artifact=None` to `BatchProgress.start` and `BatchProgress.finish` respectively. Pass the actual seed from `qa_loop.py` and `keyframes.py`, and pass the resulting clip or keyframe path to `finish`.
- In `BatchProgress.finish`, emit the item result: `done` and `passed` → `passed`; `reused` → `reused`; `failed` → `failed`. Any other value → `failed` with the original value as the error.
- In `produce`, after creating `progress`, call `emit_targets` with `render_ids`. For each reused shot, emit `reused` if its clip passed, otherwise `failed`, with its clip path.
- In `generate_keyframes`, after creating `progress`, call `emit_targets` with the ids of `pending` shots. For each id in `skipped`, emit `reused` with the existing keyframe path.
- Preserve all existing `BatchProgress` text output and timing behavior.
- For distributed runs invoked directly with `--progress-jsonl`, the CLI wrapper still writes the start and finish events; item events are written only by progress trackers in that same process. The TUI launches local runs only.
- `assemble` and `contact-sheet` emit only run start and finish events.


## 7. Layer 1 — Existing incremental video commands

Opsis already provides the required surgical commands. The TUI uses them without changing their semantics:

- `opsis produce <input> --out-dir <out-dir> --resume` reuses passing clips.
- `opsis produce <input> --out-dir <out-dir> --rerender <ids>` rerenders only the listed shots; the engine chooses new attempts and seeds.
- `opsis keyframes <input> --out-dir <project-dir>/keyframes` skips existing keyframes.
- `opsis keyframes <input> --out-dir <project-dir>/keyframes --shots <ids> --overwrite` regenerates only the listed keyframes.

## 8. Layer 2 — Installation and CLI entry

Add this optional dependency under `[project.optional-dependencies]` in `pyproject.toml`:

```toml
tui = ["textual>=0.86,<9"]
```

Textual is MIT licensed. Do not add it to the base dependencies or the `dev` extra.

```fish
python -m pip install -e ".[tui]"
opsis tui shots.json --out-dir renders --backend wangp-cli
opsis tui shots.json --snapshot
```

Arguments:

| Argument | Default | Meaning |
|---|---|---|
| `input` | `shots.json` | Storyboard or Opsis job file. |
| `--out-dir` | `<project-dir>/renders` | Output directory shown and used by the TUI. |
| `--backend` | resolved as in 5.1 | `mock`, `wangp-cli`, `wangp-mcp`, or `comfyui`. |
| `--profile` | resolved as in 5.1 | Hardware profile forwarded to keyframe and produce commands. |
| `--audio` | none | Soundtrack forwarded to produce and assemble. |
| `--quality` | resolved as in 5.1 | Initial `draft`, `fast`, or `final` selection. |
| `--snapshot` | off | Print the initial `ui-state/1` as JSON to stdout and exit 0, without importing Textual. |

Behavior:

- `--snapshot` works without Textual.
- If Textual cannot be imported, print exactly this line to stderr and return 2:
  ```text
  opsis tui requires the optional Textual dependency. Install it from the Opsis checkout with: python -m pip install -e ".[tui]"
  ```
- Import Textual only inside the TUI module, and import the TUI module lazily from the CLI handler.
- If the input cannot be loaded, print `opsis tui: <error>` to stderr and return 2.
- If stdout or stdin is not a terminal and `--snapshot` is absent, print `opsis tui requires an interactive terminal; use --snapshot for JSON state` to stderr and return 2.
- Opening the TUI never starts a render.

- Before the dashboard is implemented, the interactive handler prints `opsis tui: dashboard is not installed in this build` to stderr and returns 2 after the checks above. The dashboard build replaces this placeholder.

The CLI handler builds exactly this `config` dictionary: `input` (absolute path), `out_dir` (absolute path), `backend`, `profile`, `audio` (absolute path or `None`), `quality`, and `quality_changed = False`. Unspecified optional CLI values are `None`. `--snapshot` applies an explicit `--quality` to the returned state's `options.quality`.

## 9. Layer 2 — Read-only dashboard

`src/opsis/tui.py` defines `OpsisApp(textual.app.App)` with constructor `OpsisApp(config: dict)`. `config` contains the parsed CLI values as a plain dictionary with absolute `input` and `out_dir` paths.

The TUI works over SSH, in Alacritty, and inside tmux. It requires no browser, X11, or Wayland session. Use Textual's built-in dark theme.

```text
+-------------------------------------------------------------------------------+
| Opsis | <project> | Profile: <hardware profile> | <options>                     |
| Step 1 ... [passed] -> Step 2 ... [running] -> Step 3 ... [queued]             |
+---------------------------------------------+---------------------------------+
| Work items                                  | Overall progress                |
| ID | Section | Status | Duration | Attempt/Seed | Elapsed | ETA               |
|                                             | Live log                        |
+---------------------------------------------+---------------------------------+
| Message line                                                                  |
| Footer keybindings                                                            |
+-------------------------------------------------------------------------------+
```

Widgets and ids:

- `Static#ui-header`: application, project name, hardware profile, current options, and the active step in bold reverse.
- `Static#ui-steps`: numbered steps joined by ` -> `, each with a text status badge. Mark the active step with surrounding `>` and `<` in bold reverse, for example `>Step 2 Keyframes [queued]<`.
- On launch, `active_step` is `keyframes` when any still is missing or stale. Otherwise it is the first incomplete step.
- `Horizontal#ui-body`: contains `DataTable#ui-items` (width 3 fractions) and `Vertical#ui-side` (width 2 fractions).
- `DataTable#ui-items`: cursor type `row`, columns `ID`, `Section`, `Status`, `Duration`, `Attempt / Seed`. Format duration as `6.5s` or `-`; format attempt and seed as `1 / 1000`, using `-` for null values. Prefix marked rows' ids with `*`.
- `ProgressBar#ui-progress`: overall progress for the current run. If no run has occurred, show completed items out of all items.
- `Static#ui-timing`: `<completed>/<total> | Elapsed <time> | ETA <time>`. Show unknown ETA as `--`.
- `RichLog#ui-log`: scrollable, wrapped, `max_lines=1000`, `markup=False`, `highlight=False`.
- `Static#ui-message`: latest warning or action message.
- `Footer`: keybindings.

At widths below 100 columns, stack the side pane below the table by setting `#ui-body` to vertical layout. Render all project data and log lines as plain text, never as markup.

Read-only keys:

| Key | Action |
|---|---|
| Up / Down | Move through work items. |
| `1`–`4` | Select the active pipeline step and reload its state. |
| Space | Mark or unmark the highlighted item. |
| Enter / `i` | Inspect the highlighted item: open a modal showing its id, status, error, artifact path, manifest path, contact sheet path, and final video path. Show `not available` for missing paths. Escape closes the modal. |
| Tab | Move focus between the table and log. |
| `f` | Reload state from disk. |
| `q` / Ctrl+C | Quit and restore the terminal. |

Preserve the highlighted item by id across refreshes. Clear marks when changing steps. While idle, refresh from manifests every 1 second. If a refresh fails, keep the last good state and show the error in `#ui-message`.

## 10. Layer 2 — Command mapping

`src/opsis/ui_controller.py` is standard-library-only and contains both command construction and subprocess management.

```python
def build_command(config: dict, state: dict, action: str, item_ids: list[str] | None = None) -> list[str]: ...
```

`action` is `start`, `reroll`, or `contact-sheet`. Raise `ValueError` with a user-readable message when the action is unavailable. Every returned command starts with `[sys.executable, "-m", "opsis"]`. The tables below omit that prefix. Append `--progress-jsonl <project-dir>/.opsis-ui/<step>.events.jsonl` to every command (use `contact-sheet.events.jsonl` for contact sheets).

Common arguments:

- Produce common: `<input> --out-dir <out-dir> --backend <options.backend>`.
- Keyframe common: `<input> --out-dir <project-dir>/keyframes --backend <keyframe-backend>`. The keyframe backend is `mock` when `options.backend == "mock"`, otherwise `wangp-cli`.
- Append `--profile <profile>` to produce and keyframe commands only when the user passed `--profile` to the TUI.
- Append `--audio <absolute audio>` to produce and assemble only when the user passed `--audio`.

| Active step | `start` | `reroll` |
|---|---|---|
| `storyboard` | Unavailable: `Create or edit the storyboard with opsis storyboard before opening the TUI.` | Same error. |
| `keyframes` | `keyframes <keyframe common>` | `keyframes <keyframe common> --shots <ids> --overwrite` |
| `produce` | `produce <produce common>`, plus `--resume` if `<out-dir>/manifest.json` exists | `produce <produce common> --rerender <ids>` |
| `assemble` | `assemble --storyboard <resolved shots.json> --clips-dir <out-dir> --out <out-dir>/final.mp4 --manifest <out-dir>/manifest.json` | Unavailable: `Select Step 2 or Step 3 to re-roll shots.` |

Additional rules:

- `<ids>` is the comma-separated selected ids in storyboard order. Reject unknown ids and an empty reroll selection.
- Rerolling a video requires `<out-dir>/manifest.json`; otherwise raise `No previous render exists; start Step 3 first.`
- For a fresh produce run, append `--quality <options.quality>`.
- For resume or rerender, append `--quality <options.quality>` only if `config["quality_changed"]` is true or the TUI was started with `--quality`. Otherwise the existing CLI reuses the previous quality.
- Append `--allow-best-effort` to produce and assemble when that option is true.
- For assemble without an explicit `--audio`, call `opsis.reuse.restore_audio(previous, board, board_path, out)` and append the recovered audio path if one is returned.
- `contact-sheet`: `contact-sheet <directory> --storyboard <resolved shots.json>`, where `<directory>` is `<project-dir>/keyframes` on Step 2 and `<out-dir>` otherwise. If the directory does not exist, raise `No output directory exists for a contact sheet.`

## 11. Layer 2 — Managed subprocess lifecycle

`class Controller(config)`:

- `state`: current `ui-state/1`.
- `logs`: `collections.deque(maxlen=1000)` of output lines.
- `running`: true while a managed child has not been finalized.
- `select_step(step)` and `refresh()`: reload through `load_state`. Reject `select_step` while running with `ValueError("A command is already running.")`.
- `start(action, item_ids=None)`: build the command and launch it. If already running, raise `ValueError("A command is already running.")`.
- `poll()`: non-blocking update; read new events, drain queued log lines, update elapsed time, and finalize an exited child.
- `cancel()`: stop the active child and all descendants; no-op when idle.
- `close()`: call `cancel()`; idempotent.

Launch with `subprocess.Popen`:

```python
subprocess.Popen(
    argv,
    shell=False,
    stdin=subprocess.DEVNULL,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    start_new_session=True,
    env={**os.environ, "PYTHONUNBUFFERED": "1"},
)
```

- Delete the previous event file for that step before launching, if it exists. Never delete manifests or media.
- Read output in one daemon thread, decoding UTF-8 with replacement and splitting on both `\n` and `\r`. Put lines into a queue; only the main thread mutates state.
- Preserve user-selected options across manifest reloads.
- While running, apply events to the in-memory state and do not replace it with manifest reloads.
- On exit, join the reader with a timeout of 1 second, drain remaining logs and events, reload manifests, and retain the finished `run` object. If no `run_finished` event arrived, synthesize the finished state from the exit code.
- If the run was cancelled, mark items that were running before cancellation as `failed` with error `cancelled`, unless the reloaded manifest shows them as `passed` or `reused`.
- Set the finished step's status from the run result for every step except contact-sheet actions.

Cancellation must also stop descendants that create their own sessions, as `opsis.backends.run_in_process_group` does:

1. During each poll and at the beginning of cancellation, record all descendants by reading Linux `/proc/<pid>/stat` (parent pid and process start time). Track pid plus start time to avoid acting on a reused pid.
2. Send `SIGINT` to the root child so the CLI can clean up and restore VRAM.
3. Wait up to 5 seconds for the root to exit.
4. Collect descendants again, then send `SIGTERM` to the root process group and every recorded descendant that is still alive.
5. Wait up to 2 seconds, then send `SIGKILL` to any remaining recorded processes and the root process group.
6. Reap the root child. Ignore processes that have already exited.
7. On non-Linux POSIX systems, use the root process group for the same sequence.

After a child exits on its own, terminate any recorded descendants that remain alive using the same SIGTERM/SIGKILL sequence. Cancellation and quitting preserve completed artifacts and checkpoints so the next start can resume.

## 12. Layer 2 — Interactive actions

Connect `OpsisApp` to `Controller`. Poll the controller every 0.25 seconds with `set_interval`, append new log lines to `#ui-log`, and update widgets.

| Key | Action |
|---|---|
| `s` | Launch or resume the active step using `start`. `s` runs only the current step and never chains through all four. On Produce, and on Keyframes when more than 3 stills would be generated, open a confirm modal with the step, item count, and rough ETA. `y` confirms; any other key cancels. |
| `r` | Re-roll marked items, or the highlighted item if none are marked. |
| `v` | Cycle quality: `draft` → `fast` → `final` → `draft`; set `config["quality_changed"] = True`. |
| `b` | Toggle `allow_best_effort`. |
| `c` | Rebuild the contact sheet through `opsis contact-sheet`. |
| `x` | Cancel the active command and remain in the TUI. |
| `q` / Ctrl+C | Cancel and clean up any active command, then quit. |

- While a command is running, reject launch, re-roll, step changes, and option changes with the message `A command is already running.`
- Show `ValueError` and launch `OSError` messages in `#ui-message`; keep the TUI open.
- Register `q` and Ctrl+C as priority bindings.
- Run cleanup in `on_unmount`, in a `finally` block around the application, and when the TUI receives SIGTERM or SIGHUP. Restore previous signal handlers on exit.
- Run cancellation without freezing the terminal: use a Textual thread worker for `x`; on quit, finish cleanup before the process exits.

## 13. Layer 3 — Future web/desktop UI compatibility

A future web or desktop UI uses the same core elements: pipeline step bar, work-item table, progress and ETA, log tail, and artifact inspector.

| Access | Allowed boundary |
|---|---|
| Read | `shots.json`, `opsis-job/1`, `keyframes/manifest.json`, `<out-dir>/manifest.json`, through `opsis.ui_manifest.load_state` or `opsis tui <input> --snapshot`; NDJSON files through `opsis.ui_state.EventReader`; state updates through `apply_event`. |
| Write | Only `opsis.ui_controller.build_command` and `Controller`, which invoke the existing CLI verbs. |
| Forbidden | Importing `opsis.tui` for backend behavior, writing manifests directly, calling render backends directly, or parsing human-readable logs to determine state. |

Adding optional fields keeps version 1. Removing fields, renaming fields, or changing status meanings requires `ui-state/2` or `ui-event/2`. A change to either shared schema must be mirrored in the Melos specification. A future local web server, if built, must bind to loopback by default; this specification does not add a server.

## 14. Build units and tests

Seven build units implement this specification. Each unit includes its own tests.

| Unit | Change | Files | Requires | Sections |
|---|---|---|---|---|
| B1 | Shared state and event primitives | `src/opsis/ui_state.py`, `tests/test_ui_state.py` | none | 3, 4 |
| B2 | Manifest-to-state adapter | `src/opsis/ui_manifest.py`, `tests/test_ui_manifest.py` | B1 | 5 |
| B3 | CLI progress event emission | `src/opsis/cli.py`, `src/opsis/progress.py`, `src/opsis/qa_loop.py`, `src/opsis/keyframes.py`, `tests/test_ui_events_cli.py` | B1 | 4.1, 6 |
| B4 | Optional extra and CLI entry | `pyproject.toml`, `src/opsis/cli.py`, `tests/test_tui_cli.py` | B2 | 8 |
| B5 | Read-only Textual dashboard | `src/opsis/tui.py`, `src/opsis/cli.py`, `tests/test_tui_dashboard.py`, `tests/test_tui_cli.py` | B4 | 9 |
| B6 | Headless command and subprocess controller | `src/opsis/ui_controller.py`, `tests/test_ui_controller.py` | B2, B3, B4 | 10, 11 |
| B7 | Interactive TUI actions | `src/opsis/tui.py`, `tests/test_tui_actions.py`, `tests/test_tui_dashboard.py` | B5, B6 | 12 |

All tests run offline with temporary directories and synthetic data. Use the `mock` backend or fake child processes; no GPU or model download is needed. Textual tests call `pytest.importorskip("textual")` and run `async with app.run_test(size=(120, 40))` inside `asyncio.run()`, so they do not require an additional async pytest plugin. Controller tests inject fake child commands by monkeypatching `build_command`.
## Disconnect-Safe Detached Execution (SSH / Client Reboot Resilience)

Long-running jobs launched from the TUI MUST survive client disconnects (`SIGHUP`), closed terminal windows, or remote client reboots without interrupting the active render on the GPU host:

1. **Detached launch:** The controller spawns the CLI worker in its own session (`start_new_session=True`, or via `systemd-run --user --scope` when available) with stdout/stderr redirected to a persistent job log file and structured progress written to the persistent NDJSON events file, plus a small job state/PID file (`<out-dir>/.tui-job.json` with `pid`, `command`, `started_at`, `log_path`, `events_path`).
2. **Disconnect vs. Cancel:**
   - Exiting the TUI (`q`) or losing the SSH connection (`SIGHUP`) **detaches only**—it MUST NOT terminate the running worker.
   - Only an explicit **Stop / Cancel** action (`x` / confirmation) sends `SIGTERM` (and cleans up child processes in the worker's process group).
3. **Automatic reattach:** Launching `tui` against a workspace with a live `.tui-job.json` PID automatically reattaches to its event stream and log tail, restoring live progress, ETA, and status with zero interruption.
4. **Future web/desktop parity:** Because job lifetime is decoupled from UI client lifetime, closing a browser tab or desktop client later behaves identically.
