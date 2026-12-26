# Opsis Hardware Scorecard

Generated from `results/*.json` (schema `opsis-scorecard/1`). Do not edit by hand.

Render speed of Opsis shots per hardware, model, and quality preset, so an RTX 3090, a BC-250, and other GPUs can be compared side by side. Compare rows that share the same model, quality, resolution, frames, and steps.

No scored renders yet.

## How to contribute your hardware numbers

1. Render one shot with a quality preset, for example `opsis produce shots.json --backend wangp-cli --quality draft --test 1`. Every run writes `metrics.json` into the renders folder.
2. From your Opsis checkout, record it: `opsis score record <renders-dir>`. Add `--shot 001` to record one shot, or `--log <file>` if you only saved the WanGP console output.
3. Check it: `opsis score validate results/<record_id>.json`, then rebuild this page with `opsis score leaderboard --write`.
4. Open a pull request that adds your `results/*.json` file and the regenerated `SCORECARD.md`.

Records are scrubbed before they are written: they hold only the GPU product name, memory sizes, software versions, render settings, and timings. Never add hostnames, usernames, home paths, email addresses, IP addresses, prompts, or project names. `opsis score validate` rejects records that contain them.
