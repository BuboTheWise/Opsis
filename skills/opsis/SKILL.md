---
name: opsis
min_cli_version: 0.1.2
description: Drive the Opsis local video CLI (where, projects, doctor, status, clean, profiles, storyboard, keyframes, contact-sheet, qa, produce, assemble). Bootstrap autodetects NVIDIA, discrete AMD ROCm, and BC-250 GPUs, with --profile and --gpu overrides.
---

# Opsis Skill

Use the high-level `opsis` verbs with `--json`. Do not invent ffmpeg filter graphs when a verb exists. Opsis does not replace WanGP; WanGP renders, Opsis plans, checks, retries, and assembles.

For the keyframe-first production workflow, measured render times, prompting lessons, and cancellation recovery, see the repository's `docs/RUNBOOK.md`. Always pass `--quality`; the default is the much slower `final` preset.

## Default workflow

Do not assume where Opsis, Melos, WanGP, or a project live. Step 1 is always path discovery.

1. **Discover:** `opsis where --json`. Read `opsis_home`, `venv_bin`, `skills_dir`, `wangp_dir`, `render_backend`, `engine_dir`, `melos_home`, `cli_version`, and `project_roots`. If `ok` is false or `missing` is non-empty, stop and follow `next_actions`. Do not stop only because `wangp_dir` is absent; use `render_backend` and `engine_dir` for the installed engine. If the CLI is older than `min_cli_version` or the install is stale, run the `update_command` fish line. Do not guess a home path.
2. **Preflight:** before a long job run `opsis doctor --json`. Fix any FAIL using the hint. If Ollama models are still loaded, start produce so Opsis can unload them.
3. **Find work:** `opsis projects --json` lists `shots.json` files under those project roots. If the list is empty, build one with `opsis storyboard`.
4. **Plan:** `opsis storyboard --melos-manifest manifest.json --out shots.json --json` (or `--audio track.mp3`). For a recurring character: `opsis persona pull claudia` (Claudia is also bundled, so this works offline).
5. **Keyframes + contact sheet:** `opsis keyframes shots.json --backend auto --json`. Hero-prop shots run prop QA by default. Use `--no-prop-qa` to skip it, or `--prop-qa` to check every shot that declares props. Review `keyframes/contact-sheet.jpg` and `keyframes/prop-review.png`. Existing stills are skipped. Regenerate selected stills with `opsis keyframes shots.json --shots 017,041 --overwrite --json`. Use `--test 3` for a short trial. `opsis produce` refuses to start when an i2v shot has no keyframe. `opsis lint shots.json` and `opsis doctor --storyboard shots.json` report the missing stills.
6. **Draft + contact sheet:** `opsis produce shots.json --out-dir runs/draft --backend auto --audio track.mp3 --quality draft --allow-best-effort --json`. Review `runs/draft/contact-sheet.jpg`. Pass `--allow-t2v-fallback` only when a text-to-video render without identity anchors is intentional.
7. **Surgical rerender or full production cut:**
   - Fix selected shots in place: `opsis produce shots.json --out-dir runs/draft --rerender 017,041 --json`.
   - Full production cut: `opsis produce shots.json --out-dir runs/final --backend auto --audio track.mp3 --quality final --json`. Keyframes are picked up automatically.
   - Interrupted or failed run: `opsis produce shots.json --out-dir runs/final --resume --json`. This renders only missing or failed shots.
- Chained scenes: before the first full run, `opsis produce shots.json --backend auto --quality draft --pilot`. It renders the first chained scene, prints QA, wall time, and a projected full-run time, then asks before continuing. `--yes` skips the prompt. Draft chained windows stay on the draft model (`wan2.2-ti2v-5b` unless a shot names another `draft_model`). A continuation that fails `BLACK_FRAMES` or `INVALID_VIDEO` retries as last-frame image-to-video on that same model.

Every later command uses the paths from `opsis where --json`. Answer progress questions with `opsis status --json`. Show the user the `contact-sheet.jpg` after draft, keyframes, and the final cut. Use `opsis clean --dry-run` before deleting leftover failed attempts.

If a song is required, run `melos where --json` first and use the Melos paths it prints.

`--rerender` and `--resume` reuse the previous run's backend, quality, and audio, rebuild the full timeline-locked `final.mp4`, and refresh the contact sheet.

Rebuild a review image with `opsis contact-sheet <renders-dir-or-keyframes-dir-or-video> --json`. If produce exits 3, read `next_actions` and `attempts`, fix only the failed shots, and rerun with `--resume`. Never ship a failed manifest.

If you assembled separately: `opsis assemble --storyboard shots.json --clips-dir runs/job --audio track.mp3 --out final.mp4 --json`.

## Hardware profiles

`./bootstrap.sh` autodetects GPUs and selects the highest-VRAM supported profile. Use `./bootstrap.sh --list-profiles` to see the choice without installing.

| Profile | Use |
|---|---|
| `nvidia-24g` | NVIDIA 22 GB or more |
| `nvidia-16g` | NVIDIA 14-21 GB |
| `nvidia-12g` | NVIDIA 8-13 GB |
| `amd-rocm-24g` | Discrete AMD ROCm 20 GB or more |
| `amd-rocm-16g` | Discrete AMD ROCm 12-19 GB |
| `bc250-16g` | AMD BC-250 / Cyan Skillfish gfx1013, 16 GB unified memory |
| `cpu-orchestrator` | No CUDA/ROCm GPU; plan, QA, assemble, or dispatch remotely |

Override with `--profile <name>` and `--gpu <index>`, or `OPSIS_PROFILE` and `OPSIS_GPU`. The same flags work on `opsis doctor`, `opsis profiles`, and `opsis produce`.

On `bc250-16g`, prefer Wan 2.2 TI2V-5B at 480p-704p. `opsis produce` unloads Ollama with `keep_alive: 0` before every render on that profile.

## 16 GB orchestrator to remote 24 GB GPU

On a `cpu-orchestrator` host, build and check the storyboard locally. Send `shots.json` to the 24 GB GPU node and run `opsis produce` there with `--backend auto`. Pass `--ollama-url` for the Ollama server on that GPU node so VRAM is freed before WanGP loads. Copy back `final.mp4` and `manifest.json` only after `status` is `passed`.

## Distributed rendering

Check the machine with `opsis capabilities --json`. Prefer the shared-folder queue on a mounted NFS, SMB, or SSHFS folder.

1. **Create:** `opsis queue init shots.json --dir /mnt/shared/job --audio track.mp3 --quality final --json` (add `--stage keyframes` for stills).
2. **Render:** run one worker on each machine:
   - Pure Pithos swarm (for example three 16 GB BC-250 boxes): `opsis worker /mnt/shared/job --backend auto --profile bc250-16g --capable-only --allow-5b-fallback --json`.
   - Hybrid swarm: BC-250 boxes run `opsis worker /mnt/shared/job --backend auto --profile bc250-16g --capable-only --json`; the 24 GB desktop runs `opsis worker /mnt/shared/job --backend auto --capable-only --json`.
   - Fixed split without a shared folder: run `opsis produce shots.json --backend auto --profile bc250-16g --allow-5b-fallback --shard 1/3` (then `2/3`, `3/3`) with separate output directories. The same `--shard` works for `opsis keyframes`. Combine the `shots/` folders and `shard-*.json` receipts, then run `opsis assemble`.
   - Dual-GPU machine: `opsis produce shots.json --backend auto --gpus 0,1 --json` or `opsis keyframes shots.json --backend auto --gpus 0,1 --json`.
3. **Check:** `opsis queue status /mnt/shared/job --json`. Rerun a worker to retry failed shots.
4. **Finish:** `opsis queue finish /mnt/shared/job --json`. Review `renders/contact-sheet.jpg` (or `keyframes/contact-sheet.jpg`).

## Shot preview

Before a full-song render, check a few shots:

- `opsis produce shots.json --out-dir runs/preview --backend auto --test --json` renders the first 3 shots.
- `opsis produce shots.json --out-dir runs/preview --backend auto --test 1 --json` renders the first shot.
- `opsis produce shots.json --out-dir runs/preview --backend auto --shots 001,010,032 --json` renders those shot IDs.

Render quality (`--quality`, default `final`):

- `--quality draft`: 832x480, 12 steps, 16 fps, max 81 frames (~5 s). Use for smoke tests, e.g. `opsis produce shots.json --backend auto --quality draft --test 1`.
- `--quality fast`: 832x480, 20 steps, 16 fps, max 129 frames.
- `--quality final`: storyboard resolution, 25 steps, 16 fps, max 129 frames.

Wan 2.2 frames are counted at 16 fps so a 5–8 s shot fits one 129-frame window; `opsis assemble` converts to the storyboard fps. `manifest.json` records `"quality"`. WanGP gets `--profile` from `OPSIS_WANGP_MMGP` (3 on 24 GB profiles), and timeouts (`OPSIS_SHOT_TIMEOUT_S`, default 3600) or Ctrl-C kill the whole WanGP process group.

`--test` and `--shots` are mutually exclusive. An unknown shot ID is an error. If audio is assembled, it is trimmed to the selected shots: one span for contiguous shots, and concatenated per-shot slices when `--shots` skips shots. The preview MP4 should be playable and in sync.

## Personas, looks, and acting beats

1. Claudia is bundled with Opsis and works offline: `opsis persona list` shows `claudia (bundled)` right after install. `opsis persona pull claudia` refreshes her from claudia.gallery, and if the site is unreachable it installs the bundled copy instead. Check her with `opsis persona show claudia --json`. The bundle lives in `src/opsis/data/personas/claudia/` (persona, canon, attribution, face sheet, and face-and-body sheet). Claudia is an open character by anabology (https://claudia.gallery).
2. Render with the persona: `opsis produce shots.json --backend auto --persona claudia --out-dir runs/preview --test --json`.
3. Change the default wardrobe with `--look <name>`. A shot's own `look` or `wardrobe` still wins, so a hero sequence keeps its outfit.
4. `"persona": null` on a shot means the persona is not in that shot.
5. `acting_beats` on a shot is a short list of micro-acting directions (gaze, eyebrow, head tilt, pause). Opsis appends them to the prompt.
6. Optional storyboard `persona_direction` opts into a named preset such as `claudia/composed-play`, or holds a short `baseline` and a list of action `beats`. On each persona shot that shows a face or body, Opsis appends the baseline and one beat to the keyframe prompt and the video prompt, without repeating a beat inside a scene. Set `"beat": "closer"` on the final face shot to use the preset closer. Write actions, not mood adjectives. `opsis lint` warns when a prompt uses sultry, seductive, sexy, dry, knowing, deadpan, or mock innocence.
7. Read `manifest.json`: `personas` shows whether the persona was found, and `attachments` shows which `image_start` and `audio_guide` each shot got. If `personas` says not found, run `opsis persona pull <name>` and rerun.
8. Lip-sync shots need the vocal stem at the storyboard `vocal_stem` path, or `--audio <master>`. Opsis slices it per shot.
9. Burn lyric subtitles only when asked: add `--burn-lyrics` to `opsis produce` or `opsis assemble`.

## VRAM

`opsis produce` unloads loaded Ollama models before rendering and restores them afterward. Do not start a heavy render while a large language model is still resident on the same GPU.

## QA codes

| Code | What to do |
|---|---|
| `BLACK_FRAMES` | Re-seed and add visible lighting to the keyframe prompt |
| `FROZEN_CLIP` | Re-seed and add subject or camera motion |
| `FLICKER_SPIKE` | Re-seed and lower guidance slightly |
| `INVALID_VIDEO` | Render the shot again |
| `DURATION_MISMATCH` / `RESOLUTION_MISMATCH` / `FPS_MISMATCH` | Read the got/expected numbers in the failure detail. I2V may legally snap to the keyframe aspect (for example 832x464 from a 832x480 draft request). Otherwise render again at the requested duration, size, and fps |

## Rules

- Whenever you run or propose an `opsis` command, also show the human the exact resolved command in one fish-syntax copy block. Use absolute paths from `opsis where --json`. Do not leave placeholders. Do this again when the human asks "give me the command".
- For a long job, give the detached launch and the reattach command. `--json` output includes `human_command`, and for produce/keyframes also `detach_command` and `reattach_command`. Copy those fields; do not invent a different command.
- Prefer `opsis produce` over one-shot renders.
- Keep clips original. Do not use copyrighted footage, voices, or audio as generation inputs.
- Use only the Apache 2.0 models in `pins.json`.
- Do not write personal names, usernames, home paths, or private hostnames into storyboards or manifests.

## Hardware metrics

- Every `opsis produce` writes `metrics.json` in the renders folder (GPU label such as RTX 3090 or BC-250, quality, resolution, frames, steps, windows, `s/it`, wall time, peak VRAM).
- `opsis score show <renders-dir>` prints it.
- `opsis score record <renders-dir> --shot 001` writes scrubbed `results/<record_id>.json` (schema `opsis-scorecard/1`). For older renders add `--log <saved console output>`.
- `opsis score leaderboard --write` rebuilds `SCORECARD.md`, which compares hardware side by side.
- Never add hostnames, usernames, home paths, prompts, or project names to records.
