# Opsis specification

Opsis orchestrates local video generation. WanGP is the render engine on NVIDIA and discrete AMD. Planned ComfyUI (Intel) and Vulkan (BC-250) engines are specified in [specs/amd-intel-support.md](specs/amd-intel-support.md). Opsis owns planning, VRAM handoff, QA, retries, assembly, and provenance.

## Schemas

### opsis-storyboard/1

`shots.json`:

- `schema`: `opsis-storyboard/1`
- `duration_s`, `bpm`, `fps`, `width`, `height`, `aspect`, `profile`
- `source.kind`: `melos-manifest`, `audio`, or `manual`
- `shots[]`: `id`, `start_s`, `end_s`, `duration_s`, `seed`, `keyframe_prompt`, `motion_prompt`, `mode` (`t2v`, `i2v`, `s2v`), `lip_sync`, `model`
- optional `continue_from`: previous consecutive shot id. Those shots form one chained scene.
- optional `scenes[]`: `{id, shot_ids, start_s, end_s, duration_s}` written by `opsis scene merge`
- optional `persona_direction`: a preset name such as `claudia/composed-play`, or `{baseline, beats, closer}`. A shot may set `beat` to `closer`, an integer index, or an action phrase. Prompt assembly appends the baseline, guardrails, and one beat to the keyframe prompt and the video prompt of each persona shot that shows a face or body, without repeating a beat inside a scene.

Shot windows target 6.5 seconds and stay between 5 and 8 seconds when the song is long enough. Boundaries snap to a beat grid when one is present and the snap stays inside that range.

`opsis scene merge shots.json --shots 012,013` joins consecutive slots into one continuous scene of about 15 seconds. Unchained storyboards stay valid. Draft still caps an unchained shot at 81 frames; a chained scene may continue past 81 frames by rendering overlapping windows. The joined clip must match the combined scene slot within one frame, or produce and assemble fail instead of stretching a short window against the audio.

A lyric line marked `[close-up]` sets `lip_sync` and selects `wan2.2-s2v-14b`. `--lip-sync-vocals` marks every shot that overlaps a lyric.

### Props bible (opsis-props/2)

A props bible is a JSON object with `"schema": "opsis-props/2"` and a `props` object keyed by prop id. Each id matches `^[a-z0-9][a-z0-9-]*$`. Each prop requires `name`, `tier` (`hero`, `supporting`, or `background`), and a non-empty `canonical_refs` list. A reference is `{"path": "...", "angle": "..."}`; a bare path string is accepted. Optional `states` may set `prompt`, `grip`, `ref_key`, and `negative_prompt`. `ref_key` must match a reference `angle` or `path`. Optional `scale_anchor` is `{"ref": "adult_hand_width", "ratio": <positive number>}`. Optional `detect_labels` is a list of strings. Unknown keys are ignored. A legacy bible without that schema still loads, with a warning to convert it to `opsis-props/2`. Shot design should follow the capability matrix in [PROP-LIMITS.md](PROP-LIMITS.md).

```json
{
  "schema": "opsis-props/2",
  "props": {
    "fixed-blade-knife": {
      "name": "fixed-blade knife",
      "tier": "hero",
      "canonical_refs": [
        {"path": "props/references/knife-side.png", "angle": "side"},
        {"path": "props/references/knife-worn.png", "angle": "worn"}
      ],
      "states": {
        "held": {"prompt": "a single fixed-blade knife held in the right hand", "grip": "grips the knife by the handle", "ref_key": "side"},
        "worn": {"prompt": "a single sheathed knife worn horizontally on the belt", "ref_key": "worn"}
      }
    },
    "lantern": {
      "name": "lantern",
      "tier": "supporting",
      "canonical_refs": ["props/references/lantern.png"],
      "states": {"resting": {"prompt": "a lantern resting on the table"}}
    }
  }
}
```

### opsis-job/1

- `schema`: `opsis-job/1`
- `storyboard`: path to shots.json
- `backend`: `mock`, `wangp-cli`, `wangp-mcp`, or `comfyui`. Planned: `sdcpp`.
- `profile`: `24gb-3090`, `16gb`, `plan-only`, `nvidia-24g`, `nvidia-16g`, `nvidia-12g`, `amd-rocm-24g`, `amd-rocm-16g`, `bc250-16g`, or `cpu-orchestrator`. Planned: `intel-xpu`.
- `max_attempts`: integer, default 3
- `audio`: optional soundtrack

### opsis-manifest/1

- `schema`: `opsis-manifest/1`
- `watermark`: `none`
- `status`: `passed`, `failed`, or `best_effort`
- `shipped`: boolean
- `attempts[]`: shot id, attempt number, seed, status, failure codes, relative output, SHA-256
- `outputs`: relative path to `{sha256, bytes}`
- `next_actions[]`

## Backends

- `WanGPCliBackend` writes a WanGP settings JSON and runs `python wgp.py --process <queue> --output-dir <dir>`.
- `WanGPMcpBackend` posts a JSON-RPC `tools/call` to a WanGP MCP endpoint.
- `ComfyUIApiBackend` posts a workflow to ComfyUI `/prompt`. It is a placeholder today. The planned real backend renders Wan 2.2 TI2V-5B and Qwen-Image keyframes on Intel XPU.
- Planned: `SdCppBackend` (`sdcpp`) runs stable-diffusion.cpp on Vulkan, with FastWan 2.2 TI2V-5B for video and FLUX.2 Klein 4B for keyframes. It ships only if the BC-250 trial passes.
- `MockVideoBackend` writes deterministic MP4 clips with ffmpeg for tests.

## Craft stats

`opsis craft-stats shots.json` reads a storyboard and prints framing mix, camera-motion mix, the share of shots whose main subject is hands, median shot length, cuts that miss the beat grid, and anchor-set returns. Declared `framing`, `camera_motion`, `setting`, and `anchor_set` fields win; otherwise the command classifies prompt text. `--anchor-set` overrides the anchor label. `--json` emits the full report. The command does not render clips.

## QA

`opsis qa` uses ffprobe for stream, duration, resolution, and fps, and decodes small grayscale frames for:

- `BLACK_FRAMES`: black-frame ratio at least 0.85
- `FROZEN_CLIP`: mean frame-to-frame difference at most 0.30, and the clip is not black. Lip-sync shots (`s2v` / InfiniteTalk) use 0.15, and shots whose motion prompt asks for almost static, very slow, still quiet, or minimal movement use 0.20. Those lower bars never exceed the default. A 46-shot Wan 2.2 i2v draft run showed that clips with motion 0.54-0.63 were lighting fades, not frozen stills, so 0.30 is the hard-fail bar.
- `LOW_MOTION`: warning, not a failure. Motion is above the frozen bar and at most 0.80 (the previous hard cutoff). The shot passes, does not retry, and does not get prompt hints. The warning is stored on the attempt and shown in the TUI, contact sheet, and `opsis qa-stats`.
- `RESOLUTION_MISMATCH`: the clip size differs from the requested render size. WanGP first aligns the requested canvas down to the model block size: 16 for Wan 2.2 14B, and 32 for Wan 2.2 TI2V-5B. Image-to-video then snaps that canvas to the start-image aspect ratio, so a draft 832x480 request with a 16:9 keyframe may legally emit 832x464 or 848x480, and a 1280x704 keyframe on TI2V-5B may emit 864x480. A remaining resolution mismatch is not retried, because the same request snaps to the same size. Lip-sync shots may use InfiniteTalk's 480p aspect bucket, so any valid clip whose shorter side is at least 360 and whose longer side is at most 1920 is accepted. Failures report the probed size and the expected size. Assembly fits mixed aspect ratios inside the storyboard frame and pads the rest.
- `FLICKER_SPIKE`: a consecutive-frame brightness jump of at least 70
- `INVALID_VIDEO`: missing file, corrupt file, or no video stream

## Produce loop

Default `--max-attempts 3`. Default is not to ship on failure.

For each shot, render, then QA. On failure, add `9973 * attempt` to the seed and adjust the motion prompt or guidance for that shot only. If any shot never passes and `--allow-best-effort` is not set, do not assemble, set `shipped` false, and exit 3.

Before rendering, unload loaded Ollama models (`GET /api/ps`, then `POST /api/generate` with `keep_alive: 0`). Afterward, warm those models again unless restore is disabled. `--ollama-url` targets a remote GPU host.

## Assembly

Trim each chosen clip to its storyboard duration, scale to the storyboard size, concatenate, optionally mux audio, and strip metadata. Write the sidecar manifest next to the export.

## Hardware selection

`src/opsis/hardware.py` is the source of truth for GPU detection and named profiles. `bootstrap.sh` calls `python -m opsis.hardware`.

Autodetection picks the supported GPU with the most memory. `--profile`, `--gpu`, `OPSIS_PROFILE`, and `OPSIS_GPU` override that choice. The resolved selection is stored as `profile`, `gpu_index`, `backend`, and `device_env`.

`bc250-16g` unloads Ollama before every render attempt.

Planned hardware support, all [UNVERIFIED] and detailed in [specs/amd-intel-support.md](specs/amd-intel-support.md):

- Discrete AMD installs per-gfx ROCm 10 PyTorch wheels and keeps WanGP.
- Intel Arc and Xe GPUs get an `intel-xpu` profile using PyTorch XPU and ComfyUI.
- `bc250-16g` moves from ROCm to Vulkan if a hardware trial passes. ROCm on a BC-250 becomes opt-in through `OPSIS_BC250_TORCH_INDEX`. Without either, the board installs as `cpu-orchestrator`.
- Every install ends with a GPU check, and the config records `render_backend` as the default for `produce`, `keyframes`, the TUI and workers. `--backend auto` selects it explicitly.
- Shared TUI hardware status comes from Mitos.

## Terminal UI

The planned `opsis tui` is specified in [tui-spec.md](tui-spec.md). It uses the shared `ui-state/1` and `ui-event/1` contracts, also used by Melos, on top of the existing CLI verbs and manifests. Textual is an optional `tui` extra. Future web or desktop UIs use the same read/write boundary.
