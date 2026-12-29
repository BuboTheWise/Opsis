# Opsis operator runbook

Use this runbook to turn an existing storyboard into a reviewed video. Commands are in **fish** syntax and run from the directory containing `shots.json`. If `opsis` is not on `PATH`, replace it with the full path to the installed executable, for example `/home/<user>/Desktop/Opsis/.venv/bin/opsis`.

**Prefer a keyboard dashboard?** Follow the [TUI user guide](TUI-GUIDE.md). Open `opsis tui shots.json` after installing the optional `[tui]` extra. Press `?` for help. The dashboard opens on Keyframes when a still is missing or stale. `s` runs only the current step. Produce asks you to confirm with `y` before it starts. `q` detaches without stopping the job, and `x` stops it.

Generate and review keyframes **before** animating them. A bad still becomes a bad video, and a video shot costs far more GPU time.

## Step 0 — Check the host and GPU

```fish
opsis doctor --json
opsis persona show claudia --json
ollama ps
nvidia-smi
```

Install with `./bootstrap.sh` from the Opsis checkout if needed. Optional CPU prop QA needs the extra and a one-time local weight download:

```fish
.venv/bin/pip install -e '.[prop-qa]'
.venv/bin/python -c 'from opsis.prop_qa import DINO_WEIGHTS, OWL_WEIGHTS; from transformers import AutoImageProcessor, AutoModel, Owlv2ForObjectDetection, Owlv2Processor; Owlv2Processor.from_pretrained(OWL_WEIGHTS); Owlv2ForObjectDetection.from_pretrained(OWL_WEIGHTS); AutoImageProcessor.from_pretrained(DINO_WEIGHTS); AutoModel.from_pretrained(DINO_WEIGHTS)'
```

Prop QA then loads those weights from the local cache only. Download all required models before going offline: the first keyframe run and the first InfiniteTalk run fetch their own weights. Claudia is bundled and works offline. For a new storyboard, create one with `opsis storyboard --audio track.mp3 --lyrics lyrics.txt --out shots.json`.

Run one heavy GPU job at a time. Both `opsis keyframes` and `opsis produce` automatically unload every model loaded in Ollama (`keep_alive: 0`) before WanGP starts, and restore those models afterward. Use `--ollama-url http://<gpu-host>:11434` when the Ollama server is not the local default (`OLLAMA_HOST`, else `127.0.0.1:11434`). If Ollama is unreachable, Opsis records that the handoff was skipped; on the 16 GB BC-250 profile a failed handoff stops the render. Leave `--no-unload-ollama` off for normal renders. `--no-restore-ollama` leaves the GPU free afterward; Ollama then reloads on the next request.

Pause other local LLM jobs, cron jobs, and games during rendering: a new Ollama request can reload a model in the middle of a render. Close other GPU applications if memory is tight. After an unexpected stop, check `ollama ps` and `nvidia-smi` (or `rocm-smi`) before starting another job.

For long SSH sessions, start `tmux` first so a disconnected terminal does not stop the render.

## Step 1 — Generate and inspect keyframes

Check that every `prop_images` path exists relative to the directory that contains `shots.json`, and that lip-sync shots have audio. Continuity does not inject a default knife reference path: list the prop files on the shot, or set `knife_reference` to a storyboard-relative path. `opsis lint` fails if a knife shot is missing those files; keyframe render uses the listed `prop_images` as written. Relative prop paths resolve from the storyboard directory even when the TUI, a detached worker, or `opsis keyframes` is started from another folder or writes to a separate `--out-dir`. Optionally try three shots first:

```fish
opsis keyframes shots.json --backend wangp-cli --test 3
```

A storyboard can opt into a named persona direction:

```json
"persona_direction": "claudia/composed-play"
```

The preset lives in `src/opsis/data/personas/claudia/directions/composed-play.json`. It keeps her still and easy, puts the play in small face beats, and includes a `closer` sequence. Assign that closer on the final face shot with `"beat": "closer"`. An inline `persona_direction` object with `baseline` and `beats` still works.

Opsis appends the baseline, the guardrails, and one beat to the keyframe prompt and the video prompt of each persona shot that shows a face or body. The same beat is not reused inside a scene. Hands-only shots stay unchanged. Write beats as actions. Do not stack mood adjectives such as sultry, seductive, sexy, dry, knowing, deadpan, or mock innocence; `opsis lint` warns when a prompt does. After changing the direction, regenerate the affected keyframes with `--shots` and `--overwrite`. Existing stills are otherwise kept.

Generate all missing keyframes:

```fish
opsis keyframes shots.json --backend wangp-cli
```

Output: `keyframes/shot-NNN.png`, `keyframes/manifest.json`, and the shot-numbered `keyframes/contact-sheet.jpg`. Existing valid keyframes are skipped, so rerunning the same command continues an interrupted keyframe run. Editing a prompt does **not** regenerate an existing still.

Open the contact sheet, then open individual full-size images wherever a detail is unclear. Check every shot for:

- Correct face, age, freckles, hair, accessories, and wardrobe.
- The right number of people and accessories, with no features copied onto secondary characters.
- Props present, correctly shaped, realistically scaled, and touching a hand or surface.
- A visible mouth in lip-sync shots.
- No collages, text, extra limbs, or awkward poses. Report flaws plainly; do not mark a flawed image as passing.

To fix selected stills, edit only those shots in `shots.json` and run:

```fish
python3 -m json.tool shots.json > /dev/null; and opsis keyframes shots.json --backend wangp-cli --shots 017,041 --overwrite
```

`017` and `shot-017` select the same shot. Always combine `--overwrite` with `--shots` for a surgical fix: `--overwrite` alone regenerates every keyframe. `--shots` without `--overwrite` keeps existing valid images. To get a different variation without changing the description, also change that shot's integer `seed`.

Use the default keyframes directory unless there is a reason not to. If the contact sheet needs rebuilding, run `opsis contact-sheet keyframes` (CPU only).

## Step 1b — Merge two slots into one ~15 s scene (optional pilot)

Storyboard shots are about 7 seconds and each starts from its own keyframe. To keep one continuous idea for about 15 seconds:

1. Pick two adjacent non-lip-sync shots, for example `012` and `013`.
2. Dry-run the merge: `opsis scene merge shots.json --shots 012,013 --dry-run`
3. Write the merge: `opsis scene merge shots.json --shots 012,013`
4. Confirm: `opsis scene list shots.json`
5. Pilot the first chained scene at draft: `opsis produce shots.json --backend wangp-cli --quality draft --pilot --out-dir renders-scene-pilot --no-audio`
6. Read the printed QA, wall time, and projected full-run time. Continue only after that pilot looks right. `--yes` continues without the prompt.
7. Inspect `renders-scene-pilot/shots/shot-012-a1.mp4` and the seam/drift warnings in `manifest.json`.

`--shots 012` expands to the whole chained scene. `--pilot` renders the first chained scene only. If the run stops mid-scene, `opsis produce shots.json --out-dir renders-scene-pilot --resume` continues at the next unfinished segment, retries failed segments, and does not reuse a failed continuation clip. Passed non-chained shots stay reused.

A chained scene is one joined clip covering the combined slot (`end_s` of the last shot minus `start_s` of the first). Draft still renders that scene as overlapping 81-frame windows at 16 fps; the join must land within one frame of the planned scene length. The TUI clip column for the scene head shows that joined duration, not the first window. If the joined clip is short, produce fails QA and assemble refuses to stretch it against the soundtrack. Re-roll the scene head after updating.

## Step 2 — Choose quality and produce video

Generate keyframes before produce. `opsis produce` stops when an i2v shot has no start still and prints the `opsis keyframes` command to run. `--allow-t2v-fallback` renders those shots as text-to-video anyway.

Always pass `--quality` and `--backend wangp-cli`. **Omitting `--quality` selects `final`. Omitting `--backend` on a plain storyboard selects the mock backend**, which is only for testing.

Observed on a 24 GB RTX 3090 with Wan 2.2 14B image-to-video:

| Preset | Resolution | Steps | Maximum frames | Time per shot | 46 shots |
| --- | --- | --- | --- | --- | --- |
| `draft` | 832×480 | 12 | 81 (~5.06 s at 16 fps) | ~8m 15s | ~6–6.5 h |
| `fast` | 832×480 | 20 | 129 (~8.06 s at 16 fps) | ~23m 35s | ~17–18 h |
| `final` (default) | storyboard size, e.g. 1280×704 | 25 | 129 (~8.06 s at 16 fps) | ~2h 38m | ~5 days |

The per-shot figures come from observed denoising estimates (about 32k, 45k, and 113k tokens respectively); batch totals are extrapolations. Loading, retries, and lip-sync shots change the actual time.

- **`draft`**: first full cut. It keeps real InfiniteTalk lip-sync on `s2v` shots. InfiniteTalk draft clips are capped at one 81-frame window at 25 fps (~3.24 s). Assembly slows short clips and holds the last frame if needed to fit the soundtrack.
- **`fast`**: full-length 5–8 second clips with cleaner motion.
- **`final`**: use selectively for hero shots, or plan a multi-day batch.

The per-attempt timeout defaults to **3600 seconds** for `draft` and `fast`, and **14400 seconds** for `final`. Set `OPSIS_SHOT_TIMEOUT_S` to a positive number to override the default for every quality.

Draft cut:

```fish
opsis produce shots.json --backend wangp-cli --audio track.mp3 --quality draft --out-dir renders-draft --resume
```

Full-length fast cut:

```fish
opsis produce shots.json --backend wangp-cli --audio track.mp3 --quality fast --out-dir renders-fast --resume
```

Selected hero shots at final quality:

```fish
env OPSIS_SHOT_TIMEOUT_S=14400 opsis produce shots.json --backend wangp-cli --audio track.mp3 --quality final --shots 010,032 --out-dir renders-final-hero --resume
```

Use a separate output directory for each quality preset. `--resume` is safe on a new directory. To preview timing before committing to a full batch, render one shot with `--test 1` into its own preview directory; a preview directory remembers its selected shots, so use a different directory for the full run.

If the log says `no scene keyframe on disk; falling back ... -> t2v_2_2`, cancel and generate the missing keyframe. That fallback loses the planned composition and, for a lip-sync shot, the audio-driven lip-sync.

### Reading progress

WanGP prints per-step denoising progress for the current shot. Opsis writes batch progress to **stderr**:

```text
[opsis] [1/46 · 2%] ...
```

Each line names the shot and, when the shot finishes, its status, elapsed time, and an estimated time left. The estimate starts after the first newly rendered shot finishes and uses the average duration of shots rendered in this run; reused shots do not affect it. With `--json`, stdout remains a single JSON result. To save both streams:

```fish
opsis produce shots.json --backend wangp-cli --audio track.mp3 --quality draft --out-dir renders-draft --resume 2>&1 | tee render-draft.log
```

## Step 3 — Review and surgically re-roll

```fish
opsis contact-sheet renders-draft
```

Open `renders-draft/manifest.json` and check `status`, `shipped`, `attempts`, `selected_clips`, `attachments`, and `next_actions`. Open `renders-draft/contact-sheet.jpg` and watch `renders-draft/final.mp4` with sound. Check motion, identity across the clip, props, and lip-sync; a good first frame does not guarantee a good clip.

- **Exit 0**: the run completed. Still review the visuals.
- **Exit 2**: invalid input or selection. Fix the reported argument or JSON.
- **Exit 3**: one or more shots failed every attempt. Read `next_actions` and the failed entries in `attempts`.

If only the motion is wrong, edit that shot's `motion_prompt` or `seed`. If the composition, face, or prop is wrong, fix `keyframe_prompt` and regenerate the keyframe first:

```fish
opsis keyframes shots.json --backend wangp-cli --shots 017,041 --overwrite; and opsis contact-sheet keyframes
```

Review the new stills, then re-render only those video shots:

```fish
opsis produce shots.json --out-dir renders-draft --rerender 017,041
```

`--rerender` keeps all other clips, remembers the previous backend, quality, and audio, rebuilds `final.mp4`, and refreshes the contact sheet. `--resume` does **not** detect edited prompts or replaced keyframes; use `--rerender` for changed shots. Do not combine `--rerender` with `--test` or `--shots`.

`--allow-best-effort` assembles the best available takes even when some fail QA. Use it only for a review cut, and fix those shots before delivering.

Shot QA uses two motion tiers. `FROZEN_CLIP` fails a genuinely static clip (motion at most `0.30` on a normal shot, `0.15` for lip-sync, `0.20` for intentionally slow shots). `LOW_MOTION` is a warning when motion is above that frozen bar and at most `0.80`. A warning still passes, does not retry, and does not append prompt hints. Override the bars with `--frozen-motion`, `--low-motion`, the matching `-lipsync` / `-slow` flags, or a `qa` object in the Opsis config file.

If a previous run failed shots as `FROZEN_CLIP` under the old `0.80` cutoff, requalify the clips already on disk:

1. Confirm the render worker for that output directory has stopped. `opsis requalify` refuses to run while a worker is alive.
2. Optional preview: `opsis requalify shots.json --out-dir renders-draft --dry-run`
3. Re-check every failed shot: `opsis requalify shots.json --out-dir renders-draft`
4. Limit the check to selected ids by repeating `--shot`, for example `--shot shot-009 --shot 012`
5. Read the updated `manifest.json`. A shot that now passes is marked `passed`, with `LOW_MOTION` stored as a warning when motion is still low.
6. Assemble the cut from the requalified clips: `opsis assemble --storyboard shots.json --clips-dir renders-draft/shots --out renders-draft/final.mp4`

Passed shots are left untouched. Requalify never re-renders and never rewrites a passing clip.

## Canceling and recovering

1. Press **Ctrl+C** once in the terminal running Opsis and wait for the shell prompt. Opsis stops the WanGP process group. Completed shots are checkpointed in `manifest.json`; the unfinished shot is lost.
2. Check that the GPU is free with `nvidia-smi` and `ollama ps`.
3. Inspect the output directory:

```fish
ls -la renders-draft renders-draft/shots
```

4. To continue the same preset, resume:

```fish
opsis produce shots.json --backend wangp-cli --audio track.mp3 --quality draft --out-dir renders-draft --resume
```

`--resume` reuses passing clips and renders missing, interrupted, or failed shots. It remembers the previous backend, quality, and audio from the manifest. Passing them explicitly is still safe and protects against a run canceled before its first checkpoint. If the run was canceled before any manifest was written, repeat the original command in full.

5. To switch presets, start the new preset in a **new** output directory. Changing `--quality` on an existing directory does not reliably replace clips that already passed.

6. Delete an abandoned output directory only after the process has stopped and you have confirmed it contains nothing worth keeping. Delete only that exact render directory. Keep `shots.json`, `keyframes/`, props, and audio.

```fish
rm -rf -- renders-final-abandoned
```

Nothing else needs cleaning after a normal cancellation. Interrupted keyframe generation needs no deletion: rerun Step 1 to keep completed stills and generate the rest. Text typed into a terminal while a render is running is not executed by Opsis; check the shell prompt before pressing Enter after the render ends.

## Qwen Image Edit prompting and persona lessons

- **Use a dedicated single-face portrait.** Store it as `reference_images.portrait` in `persona.json`. Claudia's `claudia-portrait.png` preserves face likeness and freckles better than a multi-panel turnaround sheet. Opsis uses the portrait first and adds the face-and-body sheet only for full-length or wide shots.
- **Do not stack aging phrases.** Never add Midjourney-era wording such as "grown-up angular face, defined cheekbones, strong jawline" to Qwen Image Edit prompts, especially under dramatic lighting. It carves hollow, middle-aged cheeks over the portrait. Rely on the persona's natural identity.
- **Do not repeat persona constants.** Opsis already inserts identity and wardrobe. Repeating an accessory such as the headset microphone in `keyframe_prompt` or `motion_prompt` can make Qwen draw two microphones. Write only the shot's action, setting, framing, and lighting. Check both prompts, because keyframe generation also reads the motion prompt.
- **Separate secondary characters.** Give each secondary character distinct headwear, hair, clothing, or viewing angle, and state where each person stands. Add explicit shot-level `negative_prompt` terms, for example `matching hair on secondary characters, orange streak on secondary characters, star hair clip on secondary characters, duplicate faces`. Shot negatives are merged with the storyboard and persona negatives.
- **Simplify complex handheld props.** Show a complex prop either in a tight hands-only close-up or lying flat on a surface, with an explicit orientation, realistic size, and contact shadow. Avoid attaching a complex prop to a full-body persona. Use `"persona": null` for hands-only or prop-only shots, and attach the prop through `prop_images`.
- **Fix recurring drift in the tooling.** If a canonical character or prop repeatedly drifts, correct the persona bundle, prop definition, or prompt composition rather than patching every shot.

## Offline tests

From the Opsis checkout:

```fish
env PYTHONPATH=src python3 -m pytest -q
```

The same production steps can be driven from the terminal dashboard. See the [TUI user guide](TUI-GUIDE.md) for keys, health counts, and detach-safe jobs. The engineering contract is in [tui-spec.md](tui-spec.md).
