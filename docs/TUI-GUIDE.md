# Opsis terminal dashboard — user guide

This is a first-time guide for sitting at a terminal and using `opsis tui`. You do not need to know how the video engine works. Press keys, watch the health line, and stop a run if the yellow warning says the same failure is repeating.

The dashboard is a window onto the same pipeline as the command line. Opening it never starts a render. Work starts only when you press `s` (or `r` / `c`).

For the engineering contract, see [tui-spec.md](tui-spec.md). For the command-line production path, see the [operator runbook](RUNBOOK.md).

## Install and launch

You need a storyboard file first. If you do not have one yet:

```bash
opsis storyboard --audio track.mp3 --lyrics lyrics.txt --out shots.json
```

From the Opsis checkout, install the optional dashboard extra, then open the dashboard:

```bash
pip install -e ".[tui]"
opsis tui shots.json
```

If Opsis was installed with `./bootstrap.sh`, use that environment's Python:

```bash
.venv/bin/python -m pip install -e ".[tui]"
opsis tui shots.json --out-dir renders --backend wangp-cli --audio track.mp3 --quality draft
```

Useful launch options:

| Option | What it does |
|---|---|
| `shots.json` | Storyboard to watch. Defaults to `shots.json` in the current folder. |
| `--out-dir renders` | Folder for clips, `manifest.json`, and the contact sheet. Defaults to `renders/` next to the storyboard. |
| `--backend wangp-cli` | Real GPU renderer. Use `--backend mock` only for a dry run with no GPU. |
| `--audio track.mp3` | Soundtrack used when you produce or assemble. |
| `--quality draft` | Starting quality: `draft`, `fast`, or `final`. You can also cycle this later with `v`. |
| `--snapshot` | Print the current status as JSON and exit. No dashboard, no Textual required. |

The dashboard needs a real terminal (SSH, tmux, or a local window). It does not need a browser or a graphical desktop.

If Textual is missing, Opsis prints:

```text
opsis tui requires the optional Textual dependency. Install it from the Opsis checkout with: python -m pip install -e ".[tui]"
```

## I just opened it — what do I press?

1. Look at the numbered steps at the top. The active step is bold and inverted. The status line names it, for example `You are on Step 2 Keyframes. s starts stills for 4 pending shots.`
2. The dashboard opens on Step 2 when any keyframe is missing or stale. Otherwise it opens on the first incomplete step. Press `s` to generate missing and stale stills. If that would generate more than 3 stills, press `y` to confirm. Any other key cancels.
3. Review `keyframes/contact-sheet.jpg`. Fix bad stills before spending GPU time on video.
4. Press `3` to open **Produce**, then `s`. A confirm modal shows the step, the shot count, and a rough ETA. Press `y` to start. Any other key cancels. A clip is stale when its keyframe file or motion prompt changed; `s` re-renders stale clips and keeps passing clips that are still current.
5. Watch the health line. If the yellow banner says consecutive shots failed the same way, press `x`, then `y`, and inspect the failed shots.
6. When the shots look right, press `4`, then `s`, to assemble `final.mp4`. Watch the status line until it says assemble is complete.
7. Press `?` at any time for the on-screen cheat sheet. Press `q` to leave the dashboard.

While the dashboard is idle, the status line names the active step and what `s` will do, for example:

```text
You are on Step 2 Keyframes. s starts stills for 4 pending shots.
```

## The four steps

| Key | Step | What `s` does |
|---|---|---|
| `1` | Plan | Nothing to render. Create or edit `shots.json` with `opsis storyboard` before opening the dashboard. |
| `2` | Keyframes | Generate missing scene stills into `keyframes/`. Existing stills are kept. |
| `3` | Produce | Start a video render, or resume one that already has a `manifest.json`. Passing clips are reused. |
| `4` | Assemble | Build `final.mp4` from the clips already in the output folder. The soundtrack comes from `--audio`, or from the storyboard `audio` / `source.path` when `--audio` was not given. |

A typical first production:

```bash
opsis tui shots.json --out-dir renders --backend wangp-cli --audio track.mp3 --quality draft
```

Then: `2`, `s`, wait, `3`, `s`, wait, `4`, `s`, wait until the assemble banner appears.

## Step 4 — Assemble

Press `4`, then `s`. Assemble is running when the status line shows progress such as:

```text
Assembling 17/46 (37%) · retiming shot-017 · ETA 1m 10s
```

Each shot row's **Status** changes to `assembling` while that clip is retimed, then `assembled`. The **QA** column keeps the produce result, including warnings. Rows update in place, so the table does not jump or lose your scroll position.

Later phases appear on the same status line: `concatenating`, `muxing audio`, `stripping metadata`, and `verifying final.mp4`.

You know assemble finished when a green banner appears:

```text
Assemble complete: renders/final.mp4 · 5:42 · 312 MB · audio muxed
Probe ok: duration 5:42 (storyboard 5:42) · audio stream present
```

The idle line then says the file exists and how to play it, for example `renders/final.mp4 exists — play with: ffplay renders/final.mp4`.

If the storyboard declares audio and that file cannot be found, assemble fails instead of writing a silent video. Pass `--audio` when opening the dashboard, or fix the storyboard path. A silent export is allowed only with `opsis assemble --no-audio`.

If assemble fails, the banner names the failing phase and shows the ffmpeg error tail. `final.mp4` is written only after the probe check succeeds, so a crash cannot leave a partial `final.mp4`.

You cannot switch steps while a job is running. Detach with `q` or stop with `x` first.

## Key cheat sheet

Press `?` in the dashboard to open this list. Press `Esc` or `?` again to close it.

| Key | Action |
|---|---|
| `1` `2` `3` `4` | Switch to Plan, Keyframes, Produce, or Assemble |
| `s` | Start or resume the current step only. It never chains through all four steps. Produce always asks for `y`. Keyframes asks when more than 3 stills would be generated. |
| `q` or `Ctrl+C` | Detach safely. The dashboard closes; a running render keeps going |
| `x` | Stop the running job. Asks you to confirm with `y` (stop) or `n` (keep running) |
| `Space` | Mark or unmark the highlighted shot (a `*` appears on its id) |
| `r` | Re-roll the marked shots, or the highlighted shot if none are marked |
| `Enter` or `i` | Inspect the highlighted shot: status, QA result, and file paths |
| `v` | Cycle quality: `draft` → `fast` → `final` → `draft` |
| `b` | Toggle best-effort (assemble even if some shots failed QA) |
| `c` | Rebuild the contact sheet |
| `p` | Show the path of `keyframes/prop-review.png`, or say that it is not there yet |
| `P` | Run the prop pilot on the three marked shots. Seeds default to `11,22,33`. The job detaches with `q` and reattaches when the TUI reopens. When it finishes, the status line shows the verdict table and the report path. |
| `l` | Show or hide the raw log |
| `f` | Refresh status from disk |
| `?` | Open or close this help |
| Arrow keys | Move through the shot list |
| Mouse wheel | Scroll the shot list |
| `Tab` | Move focus between the shot list and the log |

To re-roll a few bad shots: move to a shot, press `Space` to mark it, repeat for the others, then press `r`. On Keyframes this regenerates those stills. On Produce this re-renders only those clips.

Quality, best-effort, re-roll, and contact sheet are blocked while a job is running. The status line will say `A command is already running.`

## How to read the dashboard

### Health line

Near the top you will see counts like:

```text
Passed 12  Failed 1  Retrying 1  Active 1  Pending 30  Skipped 2  33%  Elapsed 1h 02m  ETA 2h 10m  Worker PID 12345 alive
```

| Count | Meaning |
|---|---|
| **Passed** | This shot finished and passed QA. |
| **Failed** | This shot used up its attempts, or the last attempt failed. |
| **Retrying** | This shot is rendering again after a failed attempt. |
| **Active** | This shot is rendering right now. |
| **Pending** | This shot has not been rendered yet. |
| **Skipped** | This shot was reused from an earlier successful result. No new GPU work. |

`Worker idle` means nothing is running. `Worker PID … alive` means a render is in progress. `detached` means you (or a previous session) left the dashboard while that worker kept going, and this session has reattached to it.

**Elapsed** is wall-clock time for the whole run. **ETA** is the remaining estimate: the average of the last five shots that finished (`passed` or `failed`), multiplied by how many targeted shots are still unfinished. Reused shots do not enter that average. A retry stays on the same shot, so its extra GPU time is included in that shot's duration and therefore in later ETA values. ETA stays `--` until at least one shot has finished rendering.

### Shot table columns

| Column | Meaning |
|---|---|
| **ID** | Shot id. A `*` prefix means the shot is marked for re-roll. A chained scene is one row named by its first shot. |
| **Section** | Storyboard mode, usually `i2v`, `t2v`, or `s2v`. |
| **Status** | `queued`, `running`, `passed`, `failed`, `reused`, or `stale`. A stale still or clip no longer matches the current storyboard inputs. A chained scene adds segment progress, for example `running seg 2/3`. Clip E/M uses the combined scene duration. |
| **Clip E/M** | Expected storyboard clip length vs measured length of the rendered clip, for example `6.94s / 6.94s`. For a chained scene the expected length is the combined slot, and the measured length is the joined clip, not the first window. Before a clip exists the measured side is `--`. A trailing `!` means the measured length differs from expected by more than the QA duration tolerance (0.45s). |
| **Render** | Wall-clock GPU time for that shot, including every retry. `--` while queued, a live elapsed value such as `4m 12s` while running, `11m 14s` when finished, and `reused` when the clip was kept from an earlier pass. |
| **Try/Seed** | Attempt number and seed, for example `2 / 1000`. |
| **QA** | Last QA failure, including while a retry is running, for example `RESOLUTION_MISMATCH (got 832x464, expected 832x480)`. A passed shot with little motion shows `warn LOW_MOTION`, which is a warning rather than a failure. Empty when the latest finished attempt passed with no warning. |
| **Props** | Prop QA badge: `OK`, `MISS`, `OFF`, `SCALE`, or `SKIP`. Blank when the shot has no prop QA result. |

`Clip E/M` is media length, not render time. A 7-second clip can still take many minutes of GPU work; that cost is the **Render** column.

### Yellow warning banner

The yellow line under the health counts is the anomaly alert. It appears when:

- One or more shots failed QA. Inspect those shots before spending more GPU time.
- A single shot is retrying after a clean pass, for example `Retrying shot-009 (attempt 2/3) — RESOLUTION_MISMATCH (...)`. That is a calm retry notice. The previous QA reason stays in the **QA** column and inspector while the retry runs.
- Repeated retries (`attempt 3/3`), two or more shots retrying at once, or two or more failed shots. Those banners say the failures usually mean a systemic problem.
- Two or more shots in a row failed with the **same** QA code, for example `RESOLUTION_MISMATCH`. Retries will likely fail the same way.

**When to stop:** if the banner says consecutive shots failed with the same code, or retries look systemic, press `x`, then `y`. Do not let the batch burn more GPU hours. Highlight a failed shot and press `Enter` or `i` to read the exact QA numbers, fix the cause (wrong size, missing keyframe, frozen clip, and so on), then start again.

A single failed shot that later retries and passes is normal. A repeating identical failure is not.

### Live WanGP progress

The `Live:` line is the current shot's inner progress, parsed from the renderer log. A typical line looks like:

```text
Live: window 1/2 · denoise 5/12 · Low Noise
```

| Piece | Meaning |
|---|---|
| `model load / VRAM preload` | The model is loading. The GPU is busy even though denoise has not started. |
| `window 1/2` | Long shots can render in more than one sliding window. |
| `denoise 5/12` | Denoising step 5 of 12 for the current window. |
| `Low Noise` (or similar) | The current phase name from the renderer. |

`Live: idle` means no renderer progress line has arrived yet.

### GPU vitals

If `nvidia-smi` or `rocm-smi` is available, a line under the live progress shows GPU use, for example:

```text
GPU 98%  VRAM 22100/24576 MB  71C
```

That is utilization, memory used / total, and temperature. An empty line means the dashboard could not read GPU stats on this machine. High VRAM during a render is expected. If utilization stays near 0% for a long time while a worker is alive, check the raw log with `l`.

### Inspect a failed shot

Move to the shot and press `Enter` or `i`. The inspect panel shows the shot id, status, clip expected/measured length, render time, QA text, and file paths. The same QA text also appears in the shot table's **QA** column and in the small inspector under the progress bar. While a retry is running, that QA text is the previous attempt's failure.

QA text includes the measured numbers when Opsis has them, for example:

```text
RESOLUTION_MISMATCH (got 832x464, expected 832x480)
DURATION_MISMATCH (got 4.80s, expected 5.06s)
FPS_MISMATCH (got 24.00, expected 16.00)
```

When the attempt recorded QA stats, inspect and the right-hand detail panel also show those measurements in plain words, for example:

```text
FROZEN_CLIP
motion 0.12 (frozen below 0.30)
black ratio 0.00
luma jump 1.20
mean luma 40.0
frames 48
measured 2.00s, 24.00 fps, 832x480
```

A passed shot with little motion, often a lighting fade, shows a warning instead of a failure:

```text
warn LOW_MOTION
motion 0.58 low (warn below 0.80, frozen below 0.30)
```

`motion` is the mean frame-to-frame change. `FROZEN_CLIP` is a hard fail only below the frozen bar (`0.30` for a normal shot, `0.15` for lip-sync, `0.20` for intentionally slow shots). `LOW_MOTION` is a warning between that frozen bar and `0.80`. A warning does not retry the shot. Older `manifest.json` files that only stored the failure code still open; inspect then shows the code without the extra lines.

To recompute the same stats for clips already on disk, without rendering:

```bash
opsis qa-stats shots.json --out-dir renders
opsis qa-stats shots.json --out-dir renders --shot shot-001 --json
```

`--shot` accepts `shot-001` or `001`. `--json` prints the numeric fields for a script or a small model. This command does not change QA thresholds and does not write a new render.

To re-check failed shots after a threshold change, without rendering:

1. Confirm no render worker is alive for that output folder.
2. Run `opsis requalify shots.json --out-dir renders`.
3. Add `--dry-run` first if you only want the report.
4. Add `--shot shot-009` (repeat `--shot` for more ids) to limit the check.
5. If a shot now passes, `manifest.json` is updated so `opsis assemble` can use the existing clip.

Other codes you may see: `BLACK_FRAMES`, `FROZEN_CLIP`, `LOW_MOTION`, `INVALID_VIDEO`, `FLICKER_SPIKE`, `UNKNOWN_MODEL_TYPE`. Press `Esc` to close the inspect panel.

The contact sheet (`c`, or `contact-sheet.jpg` in the output folder) is the fastest way to scan every shot at once. `FAIL` on a tile marks a shot that did not pass QA. `WARN` marks a passed shot with `LOW_MOTION`.

## Leave the dashboard without killing the render

Long renders survive SSH drops, closed windows, and a laptop reboot on your side. The GPU host keeps working.

When you press `s`, Opsis starts the worker in the background and writes `<out-dir>/.tui-job.json` (plus `.tui-job.log`). That file records the worker process id, the command, and where the log and progress events live.

| You do this | What happens |
|---|---|
| Press `q` or `Ctrl+C` | **Detach.** The dashboard closes. The render keeps running. |
| Close the terminal or lose SSH | **Detach.** Same as `q`. The worker is not killed. |
| Press `x`, then `y` | **Stop.** Opsis asks the worker to shut down, then cleans up leftover processes. Completed clips stay on disk. |
| Press `x`, then `n` or `Esc` | Keep running. |

To watch the same job again, run the **same** `opsis tui` command you used before, with the same storyboard and `--out-dir`. If `.tui-job.json` still points at a live worker, the dashboard reattaches automatically and restores progress, ETA, and the log tail.

```bash
opsis tui shots.json --out-dir renders --backend wangp-cli --audio track.mp3 --quality draft
```

After a clean finish, `.tui-job.json` may remain with `"alive": false`. That is leftover status, not a running job. Starting again with `s` is safe: Produce resumes and reuses passing clips.

Remember: `q` leaves the GPU working. `x` stops it.

## Chained ~15 s scenes

1. Merge two adjacent slots: `opsis scene merge shots.json --shots 012,013`
2. Open the dashboard on that storyboard. Produce shows the scene as one row.
3. Press `3`, then `s`. If this is the first produce of a storyboard with chained scenes, the dashboard asks whether to pilot the first chained scene. The status uses the planned window count, for example `seg 1/3` on a 14.88 s draft scene.
4. If the machine stops, reopen the same `opsis tui` command and press `s`. Finished segments stay on disk.

## If something looks stuck

- Status says idle and `s` does nothing useful on step 1: Plan is CLI-only. Run `opsis storyboard …` and reopen the dashboard.
- `s` on Produce says a previous render is required for re-roll: start with `s` first so a `manifest.json` exists, then re-roll.
- Yellow banner with the same QA code on consecutive shots: stop with `x`, inspect with `i`, fix the cause, then `s` to resume.
- You detached and the GPU is still busy: that is expected. Reopen `opsis tui` with the same `--out-dir` to watch, or press `x` after reattaching if you really want to stop.
- Raw renderer output is hidden: press `l` to show the log again.
