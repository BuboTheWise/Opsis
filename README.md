# Opsis

> τῶν δὲ λοιπῶν ἡ μελοποιία μέγιστον τῶν ἡδυσμάτων, ἡ δὲ ὄψις ψυχαγωγικὸν μέν, ἀτεχνότατον δὲ καὶ ἥκιστα οἰκεῖον τῆς ποιητικῆς.
>
> "Of the remaining parts, song-making is the greatest of the ornaments; and spectacle, though it stirs the soul, is the least artistic and least proper to the poet's art."
>
> Aristotle, *Poetics* 6, 1450b16–20

*Opsis* (Greek ὄψις) means "sight" or "spectacle". In Chapter 6 of the *Poetics*, Aristotle lists the six parts of tragedy and names song-making (μελοποιία, the art of *melos*) together with spectacle (*opsis*). This repository is the visual sister of [Melos](https://github.com/BuboTheWise/Melos): Melos makes the song, and Opsis plans, checks, and assembles the pictures that go with it.

Opsis is a thin, local-first orchestrator. It does **not** reimplement a video engine. Rendering stays in [WanGP](https://github.com/deepbeepmeep/Wan2GP), which loads Apache 2.0 **Wan 2.2** weights. Opsis adds the deterministic pieces a small model can drive: a beat-locked storyboard, automatic Ollama VRAM handoff, a shot QA retry loop, and an ffmpeg assembler that strips metadata.

It is meant to sit beside [Pithos](https://github.com/BuboTheWise/Pithos), [Kryptos](https://github.com/BuboTheWise/Kryptos), [Pinax](https://github.com/BuboTheWise/Pinax), [Polygraph](https://github.com/BuboTheWise/Polygraph), and [Aedifico](https://github.com/BuboTheWise/Aedifico). A small orchestrator can plan the shots; a 24 GB GPU host renders them.

## Verify your install with a Hermes agent

Copy this prompt to a Hermes agent. It does not assume any install path. The same text is the canonical copy in [docs/AGENT-TESTS.md](docs/AGENT-TESTS.md).

```text
Load the opsis and melos skills. Run opsis where and melos where. If a repo is missing, clone it from github.com/BuboTheWise and pip install -e it. Run doctor on this machine. Run the mock battery: opsis agent-test --all --with-melos --backend mock. If doctor reports no usable GPU here, run the real battery on a GPU host the user names over SSH; otherwise run it locally with --backend real --model <your ollama model>. Report the combined PASS/FAIL table, the path to the final muxed video, and the human_command for each step.
```

## Run it yourself

```fish
python -m pip install -e .
opsis where
opsis doctor
opsis projects
opsis status
opsis clean --dry-run
opsis agent-test --all --with-melos --backend mock --agent stub --model stub
```

Details: [docs/AGENT-TESTS.md](docs/AGENT-TESTS.md).

**Running a production?** Follow the [operator runbook](docs/RUNBOOK.md): keyframes, video production, review, and recovery.

**New here? Start with [How Opsis Works](docs/HOW-IT-WORKS.md)**, a plain-English tour of the seven pipeline stages, with a diagram.

**Using the terminal dashboard?** Read the [TUI user guide](docs/TUI-GUIDE.md): install, first keys to press, health counts, and how to detach without stopping a render.

**Checking that a Hermes agent can drive the pipeline?** Read [agent-in-the-loop tests](docs/AGENT-TESTS.md).

**Writing shots that include props?** Read the [prop capability limits](docs/PROP-LIMITS.md) before asking a local model to move, cover, or hand off a prop. The [prop pilot](docs/PROP-PILOT.md) is the GPU measurement for the new prop pipeline.

**Planning a performance cut?** Read the [Working as Intended craft study](docs/studies/working-as-intended.md) and run `opsis craft-stats shots.json` before rendering.

## Quickstart

```bash
./bootstrap.sh
opsis doctor --json
opsis profiles --json
opsis storyboard --melos-manifest manifest.json --lyrics lyrics.txt --out shots.json --json
opsis produce shots.json --out-dir runs/demo --backend wangp-cli --json
opsis assemble --storyboard shots.json --clips-dir runs/demo --audio track.mp3 --out final.mp4 --json
```

Offline check, with no downloads:

```bash
./bootstrap.sh --dry-run --skip-models
./bootstrap.sh --list-profiles
opsis produce shots.json --out-dir runs/demo --backend mock --json
```

`opsis produce` is the closed-loop default. It unloads Ollama, renders each shot, runs shot QA, re-seeds only the failed shots, records every attempt in `manifest.json`, and refuses to ship if any shot fails every attempt (exit code 3).

## Four-step workflow

For production, generate and review keyframes before the first video render, as described in the [operator runbook](docs/RUNBOOK.md). Every render, assembly, and keyframe run automatically writes a labeled `contact-sheet.jpg`, so you can review all shots in one image.

### Step 1 — Plan

```fish
opsis storyboard --audio track.mp3 --lyrics lyrics.txt --out shots.json
opsis persona pull claudia
```

This creates `shots.json`. The persona download is only needed for a recurring character.

### Step 2 — Draft + contact sheet

```fish
opsis produce shots.json --backend wangp-cli --audio track.mp3 --quality draft --out-dir runs/draft --allow-best-effort
```

Open `runs/draft/contact-sheet.jpg`. Each tile is labeled with its shot number; `FAIL` marks a shot that did not pass QA. Edit the prompts in `shots.json` for any shot that needs changing.

### Step 3 — Keyframes + contact sheet

```fish
opsis keyframes shots.json --backend wangp-cli
```

This creates one scene still per shot in `keyframes/`, next to `shots.json`, plus `keyframes/contact-sheet.jpg`. Shots with a persona use that persona's reference image to keep the character consistent. Existing keyframes are skipped, so rerunning the command continues where it stopped. To regenerate specific stills:

```fish
opsis keyframes shots.json --shots 017,041 --overwrite
```

Add `prop_images` to a shot to keep an object consistent across keyframes:

```json
{"id": "shot-002", "prop_images": ["props/tool.png"]}
```

Paths are relative to the directory containing `shots.json`. Absolute paths are accepted. The current working directory is not used, so the same storyboard resolves from a TUI job, a detached worker, or another folder. A single path string is also accepted. The persona's single portrait (or its face sheet as a fallback) is the first reference image, followed by the prop images in order. Any shot with reference images uses the image-editing model. If a requested prop image is missing, that shot fails and the manifest records the missing filename.

A shot may also declare bible props:

```json
{"id": "shot-002", "props": [{"id": "lantern", "state": "resting", "role": "supporting"}]}
```

`opsis lint` checks that each declared prop id and state exist in the props bible and that the active reference file exists beside that bible. Legacy `prop_images` still work.

Use `opsis keyframes shots.json --test 3` to try the first three shots first.

### Step 4 — Surgical rerender or full production cut

To fix only some shots in an existing cut:

```fish
opsis produce shots.json --out-dir runs/draft --rerender 017,041
```

To render the full production cut into a new directory:

```fish
opsis produce shots.json --backend wangp-cli --audio track.mp3 --quality final --out-dir runs/final
```

`opsis produce` automatically uses the keyframes from Step 3: image-to-video for regular shots and InfiniteTalk for lip-sync shots.

If a run stops or some shots fail, resume it:

```fish
opsis produce shots.json --out-dir runs/final --resume
```

`--resume` reuses passing clips and renders only missing or failed shots. `--rerender` renders only the listed shots and keeps all other clips. Both rebuild `final.mp4` on the storyboard timeline and refresh `contact-sheet.jpg`. Both remember the previous run's backend, quality, and audio unless you pass new values. If the previous run was a preview (`--test` or `--shots`), they keep that preview's set of shots.

To rebuild a contact sheet at any time (CPU only):

```fish
opsis contact-sheet runs/draft
```

The target can be a renders directory, its `shots/` directory, a keyframes directory, or a single `.mp4` file. Options: `--out`, `--cols 4`, and `--tile-width 416`.

## Terminal UI

**Start with the [TUI user guide](docs/TUI-GUIDE.md)** if you are sitting at a terminal for the first time. It covers install, the four numbered steps, every key, how to read the health line, and how to leave a render running.

Install the optional extra, then open the health monitor:

```bash
pip install -e ".[tui]"
opsis tui shots.json --out-dir renders --backend wangp-cli
opsis tui shots.json --snapshot
```

`opsis tui` shows passed/failed/retrying/active/pending/stale counts, QA failure details, live WanGP denoise progress, and a warning when consecutive shots fail with the same code. It opens on Keyframes when a still is missing or stale. `s` runs only the current step. Press `?` for the on-screen help. `q` detaches and leaves the render running; `x` stops it after confirmation. Reopening the TUI reattaches to a live `.tui-job.json` worker. The engineering contract is in the [terminal UI specification](docs/tui-spec.md).

## Hardware profiles

On GPU profiles the `.venv` is built with Python 3.11 (preferred) or 3.12, never 3.13 or newer, because PyTorch CUDA/ROCm wheels and WanGP's `taichi` dependency have no wheels for those versions. The installer looks for `python3.11`, then `python3.12`, then `uv` (which can download a standalone CPython 3.11), and installs `uv` itself if none of those exist. A `.venv` left over from Python 3.13+ is removed and recreated automatically. Set `OPSIS_PYTHON` to force a specific interpreter. If PyTorch or the WanGP requirements fail to install, `bootstrap.sh` exits non-zero and does not print `Ready.`

`bootstrap.sh` records `install_dir` and `wangp_dir` in the Opsis config, so `opsis produce --backend wangp-cli` finds WanGP when run from another project directory.

`./bootstrap.sh` detects GPUs and picks a profile automatically. It chooses the supported GPU with the most memory. If more than one GPU is present, it prints every detected GPU, the selected profile, and the override flags.

Detection does not fail when a probe is missing:

- NVIDIA: `nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader,nounits`
- AMD BC-250 / Cyan Skillfish (`gfx1013`): `rocminfo`, `lspci`, `rocm-smi`, and `/sys/class/drm/card*/device/` (AMD vendor `0x1002`, device IDs `0x13fe`, `0x13f9`, `0x13fa`, or a `bc-250` / `cyan skillfish` name). Usable memory comes from `/proc/meminfo` because the BIOS VRAM carve-out is small.
- Discrete AMD ROCm: `rocm-smi`, `rocminfo`, and `mem_info_vram_total`
- No supported CUDA or ROCm GPU, including an Intel iGPU only: `cpu-orchestrator`

| Profile | Hardware | Install and render |
|---|---|---|
| `nvidia-24g` | NVIDIA with at least 22 GB VRAM, such as RTX 3090 / 4090 | CUDA PyTorch. Wan 2.2 14B FP8, image-to-video, and S2V. WanGP MMGP profile 3/4 |
| `nvidia-16g` | NVIDIA with 14–21 GB VRAM | CUDA PyTorch. Wan 2.2 14B quantized or 5B, heavier MMGP offload |
| `nvidia-12g` | NVIDIA with 8–13 GB VRAM | CUDA PyTorch. Wan 2.2 TI2V-5B, aggressive offload |
| `amd-rocm-24g` | Discrete AMD ROCm with at least 20 GB VRAM | ROCm PyTorch. Wan 2.2 14B / 5B |
| `amd-rocm-16g` | Discrete AMD ROCm with 12–19 GB VRAM | ROCm PyTorch. Wan 2.2 TI2V-5B or offloaded 14B |
| `bc250-16g` | AMD BC-250 / Cyan Skillfish `gfx1013`, 16 GB unified memory | ROCm PyTorch, `gfx1013` environment hints, conservative memory budget, Wan 2.2 TI2V-5B at 480p–704p. Ollama is unloaded with `keep_alive: 0` before every render so a standalone 16 GB Pithos box can run end to end |
| `cpu-orchestrator` | No CUDA/ROCm GPU | Installs `opsis` and `ffmpeg` only. No CUDA or ROCm PyTorch wheels. Use `storyboard`, `qa`, `assemble`, and SSH/remote handoff |

Legacy aliases: `24gb-3090` means `nvidia-24g`, and `16gb` means `nvidia-16g`. `plan-only` still prints the install plan and exits.

The resolved `profile`, `gpu_index`, `backend`, and `device_env` are written to `~/.config/opsis/config.json`. `OPSIS_CONFIG` overrides that file path. Otherwise `XDG_CONFIG_HOME` is honored. Dry runs and `--list-profiles` do not write the file.

Overrides, on both `bootstrap.sh` and the `opsis` CLI:

```bash
./bootstrap.sh --list-profiles
./bootstrap.sh --profile nvidia-24g --gpu 1
./bootstrap.sh --gpu 0
OPSIS_PROFILE=bc250-16g OPSIS_GPU=0 ./bootstrap.sh
opsis profiles --json
opsis doctor --json --profile nvidia-12g --gpu 0
opsis produce shots.json --out-dir runs/demo --backend wangp-cli --profile nvidia-24g --gpu 1 --json
```

Precedence is the command flag, then `OPSIS_PROFILE` / `OPSIS_GPU`, then the saved config for `opsis` commands, then autodetection. `bootstrap.sh` redetects by default and does not reuse a saved config.

When a GPU index is selected, WanGP is started with `CUDA_VISIBLE_DEVICES=<index>` on NVIDIA, or `HIP_VISIBLE_DEVICES=<index>` and `ROCR_VISIBLE_DEVICES=<index>` on AMD and BC-250, plus the profile environment hints.

A BC-250 is a render host, not only a planner. `cpu-orchestrator` is the laptop or orchestrator profile.

## Hardware tiers

| Tier | Role | Models |
|---|---|---|
| 24 GB RTX 3090 / 4090 | Primary render host | Wan 2.2 TI2V-5B for drafts; A14B FP8 plus the LightX2V 4-step LoRA for image-to-video; S2V-14B for vocal close-ups |
| 16 GB GPU | Drafts with offload | Wan 2.2 TI2V-5B, CPU offload enabled in WanGP |
| 16 GB orchestrator | Plan only | Runs `opsis storyboard`, `opsis qa`, and `opsis assemble`, and dispatches `opsis produce` to the 24 GB host |

Keyframe stills come from `opsis keyframes`, using the image models built into the pinned WanGP: `qwen_image_edit_plus2_20B` (Qwen Image Edit Plus 2511) for shots with a persona reference, and `qwen_image_2512_20B` (Qwen Image 2512) for shots without a persona. WanGP downloads these weights the first time they are used. No extra engine is needed.

Clips are short on purpose: about 5–8 seconds at 24 fps, typically 832x480, then stitched on the beat grid.

## Shot preview

Use a subset of shots to check look and timing before rendering a whole song.

```bash
opsis produce shots.json --out-dir runs/preview --backend wangp-cli --test --json
opsis produce shots.json --out-dir runs/preview --backend wangp-cli --test 1 --json
opsis produce shots.json --out-dir runs/preview --backend wangp-cli --shots 001,010,032 --json
```

### Render quality: `--quality draft|fast|final`

Wan 2.2 is trained at 16 fps with a 129-frame window. Opsis counts Wan 2.2 frames at 16 fps (aligned to `4n+1`, clamped to 17–129), so a 5–8 s shot renders in one window instead of two sliding windows. `opsis assemble` then scales and converts the clips to the storyboard resolution and fps (for example 24 fps).

| `--quality` | Resolution | Steps | fps | Max length | Observed time per shot on an RTX 3090 |
| --- | --- | --- | --- | --- | --- |
| `draft` | 832x480 | 12 | 16 | 81 frames (~5 s) | ~8m 15s |
| `fast` | 832x480 | 20 | 16 | 129 frames (~8 s) | ~23m 35s |
| `final` (default) | storyboard size, e.g. 1280x704 | 25 | 16 | 129 frames (~8 s) | ~2h 38m |

These are Wan 2.2 14B image-to-video observations. Always pass `--quality`; see the [operator runbook](docs/RUNBOOK.md#step-2--choose-quality-and-produce-video) for batch estimates and the timeout needed for `final`.

For a quick one-shot smoke test:

```bash
opsis produce video/v18a2/shots.json --backend wangp-cli --audio master.mp3 --quality draft --test 1
```

Lip-sync shots rendered with InfiniteTalk are capped at one sliding window in `--quality draft` (81 frames, about 3.24 s at 25 fps) so a preview stays near one window instead of two.

The chosen preset is recorded as `"quality"` in `manifest.json`. Shot QA compares each WanGP clip with the preset it was rendered at (draft clips are about 5 s at 832x480 and 16 fps), not with the assembled output. Image-to-video clips may follow the keyframe aspect ratio, so a 16:9 start image can legally produce 832x464 or 848x480 from a 832x480 draft request. Draft TI2V-5B aligns to 32 pixels, so a 1280x704 keyframe can legally produce 864x480. A resolution mismatch is not retried.

Opsis passes the hardware profile's WanGP memory profile to `wgp.py` as `--profile` (from `OPSIS_WANGP_MMGP`; `3` = HighRAM_LowVRAM on `nvidia-24g` and `amd-rocm-24g`). Each WanGP run starts in its own process group, and a timeout (`OPSIS_SHOT_TIMEOUT_S`, default 3600) or Ctrl-C kills that whole group, so no GPU worker is left running for the next attempt.

- `--test` with no number renders only the first 3 shots.
- `--test N` renders only the first `N` shots. `N` must be greater than 0.
- `--shots` takes comma-separated shot IDs. `001` matches `shot-001`. An unknown ID exits 2.
- `--test` and `--shots` cannot be used together.

When audio assembly runs for a preview, the soundtrack is cut to the selected shots. Contiguous shots, including `--test`, use one span from the first selected start to the last selected end. Non-contiguous `--shots` are sliced per shot and concatenated. The result is a playable mini-preview MP4 with synced audio.

## Personas and looks

A persona is an offline bundle: `persona.json` (schema `opsis-persona/1`) plus reference images. It holds the immutable identity text, a shorter identity for wide shots, a never-list, reference images, and named wardrobe looks. Opsis is persona-agnostic; any persona uses the same format.

```bash
opsis persona pull claudia          # fetch the public Claudia canon and face sheet once, into the offline cache
opsis persona pull claudia --force  # re-download
opsis persona import ./my-persona --id nova
opsis persona list
opsis persona show claudia --json
```

The cache lives in `$OPSIS_CACHE_DIR/personas/`, else `$XDG_CACHE_HOME/opsis/personas/`, else `~/.cache/opsis/personas/`. A persona is found in this order: an explicit path passed to `--persona`, then `personas/<id>/persona.json` beside the storyboard or the project, then the cache, then the personas bundled inside the Opsis package.

**Claudia is bundled and works offline.** Opsis ships her canonical bundle in `src/opsis/data/personas/claudia/`: `persona.json` (identity text, constants, never-list, and the looks catalog), the verbatim `canon.json`, `CANON.md`, `ATTRIBUTION.md`, her official face sheet `claudia-face-sheet.png`, and her face-and-body sheet `claudia-reference-sheet.png`. Right after install, `opsis persona list` shows `claudia (bundled)` and keyframes and renders can use her with no network. `opsis persona pull claudia` refreshes the cache from claudia.gallery when it is reachable; if the site is unreachable, it copies the bundled persona into the cache instead of failing. Keyframes use the single portrait `claudia-portrait.png` as the identity reference (falling back to the face sheet), and full-length or wide shots also attach the face-and-body sheet.

Claudia is an open character by anabology (https://claudia.gallery). Her creator allows anyone to use her and the images on that site as references, and a credit ("Claudia by anabology") is appreciated. She is fan work and not affiliated with Anthropic. Only her official reference sheets and canon text are bundled; film stills, songs, and stems are not. See `src/opsis/data/personas/claudia/ATTRIBUTION.md`.

Storyboards can set defaults and per-shot overrides (all optional, so older `opsis-storyboard/1` files still validate):

```json
{
  "persona": "claudia",
  "look": "obsidian-trench",
  "vocal_stem": "audio-slices/vocals.wav",
  "custom_looks": {
    "obsidian-trench": "a floor-length matte-black trench coat over a charcoal mock-neck knit",
    "noir-vinyl": "a glossy black high-collar vinyl bodysuit and cropped moto-trench"
  },
  "shots": [
    {"id": "shot-001", "persona": null},
    {"id": "shot-010", "look": "noir-vinyl", "acting_beats": ["locked gaze into the lens", "slight head tilt"]},
    {"id": "shot-011", "wardrobe": "the same coat with the collar turned up"}
  ]
}
```

- `"persona": null` on a shot leaves the persona, its look, and its face sheet off that shot (use it for B-roll).
- Look priority: shot `wardrobe` text, then shot `look`, then `--look`, then the storyboard `look`, then the persona `default_look`. `custom_looks` in the storyboard override persona looks with the same name.
- The render prompt is built as identity + look + shot prompt + acting beats, without repeating text the shot already contains. Close-ups and lip-sync shots use the full identity; wide shots use the short one.
- Optional `persona_direction` sets the project's demeanor as actions. A storyboard can opt into a named preset, for example `"persona_direction": "claudia/composed-play"`, or supply its own `baseline` and `beats`. On each persona shot that shows a face or body, Opsis appends the baseline, the guardrails, and one beat to both the keyframe prompt and the video prompt. Beats are distributed so the same beat is not repeated inside a scene. A shot can set `"beat": "closer"` to use the preset's closing sequence, or set `beat` to an index or an action phrase. Hands-only shots and shots with `"persona": null` are left alone. Describe what she does. Mood adjectives such as sultry, seductive, sexy, dry, knowing, deadpan, and mock innocence are obeyed literally and stack; `opsis lint` warns when a prompt uses them.
- The negative prompt merges the storyboard negative prompt, the shot negative prompt, and the persona never-list.

```bash
opsis produce shots.json --backend wangp-cli --persona claudia --look obsidian-trench --test --out-dir runs/preview --json
```

### WanGP pass-through

Each exported `shot-NNN-aK.wangp.json` queue item now carries:

- `prompt`: the composed prompt (identity, look, motion, acting beats).
- `negative_prompt`: the merged negative prompt.
- `image_start` (with `image_prompt_type: "S"`): the shot `keyframe` or `keyframe_image` if that file exists; otherwise Opsis automatically looks for `<storyboard-dir>/keyframes/shot-NNN.png` and then `<storyboard-dir>/shot-NNN.png`. A persona `face_sheet` is a multi-panel character reference sheet, so it is never used as a video start frame; when a shot has no per-shot keyframe, the attachments record `persona face_sheet is a multi-panel reference sheet; skipping as direct video image_start (generate per-shot keyframe first)`. If an image-to-video model (`i2v_2_2`) or a lip-sync shot (`infinitetalk`) ends up with no `image_start`, Opsis switches that shot to text-to-video (`t2v_2_2`) with the full composed prompt (persona identity, wardrobe, scene, motion and acting beats) instead of animating a black frame or a reference grid, logs `[opsis] <shot>: no scene keyframe on disk; falling back from <model> -> t2v_2_2`, and records `model_fallback` in the shot attachments. The fallback uses standard Wan 2.2 16 fps framing and carries no `image_refs`, `audio_guide`, `audio_prompt_type` or `video_prompt_type`. Hybrid `ti2v_2_2` already does text-to-video without a start image. Paths are absolute, because WanGP resolves relative media paths against its own folder.
- `audio_guide` (with `audio_prompt_type: "A"`) for `s2v` lip-sync shots: the vocal stem (storyboard `vocal_stem`, or the `--audio` master if the stem is missing) sliced from `start_s` to `end_s` into `<out-dir>/audio-slices/shot-NNN.wav`.

WanGP model types: `wan2.2-i2v-a14b` -> `i2v_2_2`, `wan2.2-t2v-a14b` -> `t2v_2_2`, `wan2.2-ti2v-5b` -> `ti2v_2_2`. The pinned WanGP does not include Wan 2.2 S2V, so existing storyboards that request `wan2.2-s2v-14b` render with InfiniteTalk single speaker (`infinitetalk`). For these shots the per-shot keyframe is sent as `image_refs` (a list) with `video_prompt_type: "KI"` and `image_prompt_type: ""`; the audio stays in `audio_guide` with `audio_prompt_type: "A"`. Both a portrait and audio are required. InfiniteTalk renders at 25 fps in 81-frame sliding windows with 9-frame overlap, at the usual draft resolution of 832x480. Its first run downloads the Wan 2.1 I2V 480p 14B base, the InfiniteTalk module, and the `chinese-wav2vec2-base` audio encoder.

If WanGP reports `Unknown model type`, Opsis stops that shot after the first attempt and records `UNKNOWN_MODEL_TYPE`.

A sidecar `shot-NNN-aK.opsis-attachments.json` records which image and audio were attached and why. The produce `manifest.json` records the same under `attachments`, plus persona resolution under `personas`.

## Lyric subtitles

Subtitles are off by default, and exports stay metadata-stripped.

```bash
opsis produce shots.json --backend wangp-cli --audio master.mp3 --burn-lyrics --out-dir runs/final --json
opsis assemble --storyboard shots.json --clips-dir runs/final/shots --audio master.mp3 --out final.mp4 --burn-lyrics
```

`--burn-lyrics` writes `lyrics.srt` from each shot's `lyric` (or `lyric_cue`) on the assembled timeline and burns it in with the ffmpeg `subtitles` filter. Parenthetical cues such as `(instrumental break)` are skipped. If ffmpeg lacks libass, the video is exported without subtitles and the manifest `lyrics.reason` says why.

## Distributed rendering

Any machine with Opsis installed can share rendering work: a few 16 GB BC-250 Pithos boxes, a standalone GPU desktop, or a CPU machine that only coordinates and assembles. No server, broker, or daemon is needed. Check a machine first with `opsis capabilities` (or `opsis capabilities --profile bc250-16g --json`).

### Three 16 GB Pithos boxes: shared folder

Use a mounted shared folder (NFS, SMB, or SSHFS) that all machines can write to.

1. On any machine, create the queue. It copies the storyboard, audio, keyframes, and personas into the folder:
   ```fish
   opsis queue init shots.json --dir /mnt/shared/job --audio track.mp3 --quality final
   ```
2. On each of the three Pithos boxes, start a worker. `--allow-5b-fallback` renders every shot with Wan 2.2 TI2V-5B, so no 24 GB GPU is required. Lip-sync shots rendered this way are ordinary animated shots without audio-driven lip-sync.
   ```fish
   opsis worker /mnt/shared/job --backend wangp-cli --profile bc250-16g --capable-only --allow-5b-fallback
   ```
3. Check progress, then assemble on any machine:
   ```fish
   opsis queue status /mnt/shared/job
   opsis queue finish /mnt/shared/job
   ```
   The result is `/mnt/shared/job/renders/final.mp4` and `/mnt/shared/job/renders/contact-sheet.jpg`.

For still images, create a separate queue with `--stage keyframes`; finishing it writes `/mnt/shared/job/keyframes/contact-sheet.jpg`.

Workers claim shots with exclusive lock files and refresh their claims while rendering. If a machine stops, another worker reclaims its shot after 45 minutes without a heartbeat (`--stale-minutes` changes this). Use `--once` or `--max-shots N` to limit a worker. Run a worker again to retry failed shots. `opsis queue finish` also accepts `--audio`, `--allow-best-effort`, and `--burn-lyrics`. File-sync tools such as Syncthing do not provide immediate atomic locking; prefer a mounted share, or use fixed shards when moving files by USB.

### Three 16 GB Pithos boxes: fixed shards

Copy the same storyboard and its media to each box, and run one command per box:

```fish
# Box 1
opsis produce shots.json --out-dir runs/shard1 --backend wangp-cli --profile bc250-16g --allow-5b-fallback --shard 1/3
```

```fish
# Box 2
opsis produce shots.json --out-dir runs/shard2 --backend wangp-cli --profile bc250-16g --allow-5b-fallback --shard 2/3
```

```fish
# Box 3
opsis produce shots.json --out-dir runs/shard3 --backend wangp-cli --profile bc250-16g --allow-5b-fallback --shard 3/3
```

`opsis keyframes` accepts the same `--shard K/N` flag. Shards do not assemble the full song. Bring the results together and assemble:

```fish
mkdir -p runs/combined/shots
cp runs/shard1/shots/*.mp4 runs/shard2/shots/*.mp4 runs/shard3/shots/*.mp4 runs/combined/shots/
cp runs/shard1/shard-1-of-3.json runs/shard2/shard-2-of-3.json runs/shard3/shard-3-of-3.json runs/combined/
opsis assemble --storyboard shots.json --clips-dir runs/combined/shots --audio track.mp3 --out runs/combined/final.mp4
```

### Hybrid swarm: Pithos boxes and a 24 GB desktop

Create the queue as above. Leave out `--allow-5b-fallback` on the smaller boxes so that 14B and lip-sync shots wait for the larger GPU. The 24 GB worker takes those shots first and then helps with the rest.

```fish
# Each 16 GB Pithos box
opsis worker /mnt/shared/job --backend wangp-cli --profile bc250-16g --capable-only
```

```fish
# Standalone 24 GB desktop, or any other machine with Opsis
opsis capabilities --json
opsis worker /mnt/shared/job --backend wangp-cli --capable-only
```

Omit `--profile` to autodetect the hardware. A CPU-only machine can create, monitor, and finish the queue but does not claim render jobs.

### Two GPUs in one machine

```fish
opsis keyframes shots.json --backend wangp-cli --gpus 0,1
opsis produce shots.json --out-dir runs/final --backend wangp-cli --audio track.mp3 --gpus 0,1
```

This starts one worker per GPU on the same kind of queue, assembles the result automatically, and stops all workers on Ctrl-C.

Queue records use anonymous worker IDs and relative paths; they do not store hostnames, usernames, or IP addresses.

## CLI

| Verb | What it does |
|---|---|
| `opsis doctor` | Checks GPUs, the selected hardware profile, ffmpeg/ffprobe, WanGP, Ollama, and free disk. Accepts `--profile` and `--gpu` |
| `opsis profiles` | Lists hardware profiles, detected GPUs, and the selected profile. Accepts `--profile`, `--gpu`, and `--json` |
| `opsis bootstrap` | Calls `bootstrap.sh` |
| `opsis storyboard` | Builds `opsis-storyboard/1` `shots.json` from a Melos manifest and/or audio |
| `opsis qa` | Checks one clip for black frames, frozen motion, flicker, duration, size, and fps |
| `opsis qa-stats` | Recomputes QA stats for clips already on disk |
| `opsis requalify` | Re-runs QA on failed shots already on disk and updates `manifest.json` when they now pass |
| `opsis lint` | Check a storyboard for continuity errors before rendering. Legacy prop flags are warnings. |
| `opsis craft-stats` | Report framing mix, camera-motion mix, hands-as-subject share, median shot length, cuts off the beat grid, and anchor-set returns |
| `opsis scene merge` | Join consecutive shots into one chained scene (`--shots 012,013`, optional `--dry-run`). `opsis scene list` prints chained scenes |
| `opsis produce` | Closed-loop render, QA, retry, and assemble. Accepts `--profile`, `--gpu`, `--test [N]`, `--shots`, `--persona`, `--look`, `--burn-lyrics`, and `--quality draft\|fast\|final` |
| `opsis tui` | Terminal health monitor for the pipeline. `--snapshot` prints `ui-state/1` JSON. Requires the optional `tui` extra |
| `opsis persona` | `pull`, `import`, `list`, and `show` offline persona bundles |
| `opsis score` | Hardware metrics scorecard: `show`, `record`, `validate`, and `leaderboard` (Polygraph-style `results/` + `SCORECARD.md`) |
| `opsis capabilities` | Shows which video models, keyframes, and lip-sync jobs this machine can render |
| `opsis queue` | `init`, `status`, and `finish` a shared-folder render queue |
| `opsis worker` | Claims and renders shots from a shared-folder queue |
| `opsis assemble` | Trims to the shot windows, concatenates, muxes audio, strips metadata. `--burn-lyrics` burns lyric subtitles |
| `opsis where` | Discovers Opsis, Melos, WanGP, and project roots. `--json` for agents |
| `opsis projects` | Lists `shots.json` files under discovered project roots |
| `opsis status` | Running or detached job progress, worker PID, ETA, reattach and stop commands |
| `opsis clean` | Dry-run by default: lists failed or superseded attempts and temps without touching finished clips |
| `opsis agent-test` | Agent-in-the-loop functional tests graded against expected samples. See `docs/AGENT-TESTS.md` |

Every verb accepts `--json`.

Shot QA failure codes: `BLACK_FRAMES`, `FROZEN_CLIP`, `INVALID_VIDEO`, `FLICKER_SPIKE`, `DURATION_MISMATCH`, `RESOLUTION_MISMATCH`, `FPS_MISMATCH`. Each failure includes a short remediation hint. `LOW_MOTION` is a warning: the shot passes and is not retried.

## Hardware metrics and scorecard

Opsis records render speed the same way Polygraph records model scorecards: one scrubbed JSON result per measurement in `results/<record_id>.json` (schema `opsis-scorecard/1`), and a generated Markdown comparison in [`SCORECARD.md`](SCORECARD.md).

Every `opsis produce` run writes `metrics.json` into its renders folder, with the GPU product label (for example `NVIDIA GeForce RTX 3090 (24 GB)` or `AMD Radeon BC-250 (16 GB UMA)`), the Polygraph hardware profile (`gpu-24gb`, `apu-16gb-unified`, ...), RAM, CPU cores, OS and architecture, software versions, and per shot the model, quality preset, MMGP profile, resolution, frames, fps, steps, sliding windows, load time, denoise time, `s/it` parsed from the WanGP progress bar, wall time, and peak VRAM when it can be read. The WanGP console output is kept beside each shot as `shots/<shot>-a<N>.wangp.log`. Set `OPSIS_METRICS=0` to turn this off.

```bash
opsis score show <renders-dir>                 # print the local metrics
opsis score record <renders-dir> --shot 001    # copy scrubbed records into results/
opsis score validate results/<record_id>.json
opsis score leaderboard --write               # rebuild SCORECARD.md
```

Renders made before `metrics.json` existed can still be recorded: `opsis score record <renders-dir>` reads the WanGP settings and file times, and `--log <file>` adds `s/it`, windows, and load time from saved console output.

Records never contain hostnames, usernames, home paths, email addresses, IP addresses, prompts, shot ids, or project names. `opsis score validate` rejects records that do. To share numbers from your hardware, open a pull request with your `results/*.json` file and the regenerated `SCORECARD.md`.

## Privacy and provenance

- Exports are original generations. Do not sample or clone copyrighted footage, voices, or audio.
- Finished videos are unwatermarked. Assembly passes `-map_metadata -1`, `-map_chapters -1`, and `-fflags +bitexact` so container and encoder tags are stripped.
- The sidecar `manifest.json` (`opsis-manifest/1`) stores SHA-256 hashes, the attempt log, and relative or redacted paths. It does not store hostnames, usernames, or home directories.
- Use only the Apache 2.0 models listed in [`pins.json`](pins.json).

## Hermes

See [`skills/opsis/SKILL.md`](skills/opsis/SKILL.md) for the small-model playbook, including the path where a 16 GB orchestrator dispatches renders to a remote 24 GB GPU node.

## License

MIT. See [LICENSE](LICENSE). WanGP and the Wan 2.2 weights keep their own licenses; the pinned Wan 2.2 checkpoints used here are Apache 2.0.
