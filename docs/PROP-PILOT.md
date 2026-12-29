# Prop pilot on a 24 GB GPU

This run measures three prop shots. It does not invent scores. Run it on the GPU host after the prop pipeline is installed.

Use a storyboard with three shots: an in-hand tool, a static resting prop, and a two-prop scene. Declare those props in an `opsis-props/2` bible and in `shot.props`. Keep the storyboard, reference images, and report with the project under test. Do not commit them to this repository.

## Install

```fish
git pull
.venv/bin/pip install -e '.[prop-qa]'
.venv/bin/python -c 'from opsis.prop_qa import DINO_WEIGHTS, OWL_WEIGHTS; from transformers import AutoImageProcessor, AutoModel, Owlv2ForObjectDetection, Owlv2Processor; Owlv2Processor.from_pretrained(OWL_WEIGHTS); Owlv2ForObjectDetection.from_pretrained(OWL_WEIGHTS); AutoImageProcessor.from_pretrained(DINO_WEIGHTS); AutoModel.from_pretrained(DINO_WEIGHTS)'
.venv/bin/opsis doctor
```

`opsis doctor` must show `prop_qa` as `PASS` before the measurement.

## CLI

From the directory that contains `shots.json`:

```fish
.venv/bin/opsis lint shots.json
.venv/bin/python scripts/prop_pilot.py shots.json --shots 001,002,003 --seeds 11,22,33 --out-dir prop-pilot --backend wangp-cli
```

The runner writes `prop-pilot/prop-pilot-report.json`. A missing render or missing prop QA result leaves the verdict `incomplete`. It does not fill in a pass.

Baseline arm: `opsis keyframes` with `--no-prop-qa`. New arm: declared props and `--prop-qa`. Both arms use the same three seeds.

## TUI

```fish
.venv/bin/opsis tui shots.json --backend wangp-cli
```

Mark the three prop shots with `Space`, then press `P`. The pilot uses seeds `11,22,33`, runs detached, and resumes from `prop-pilot/checkpoint.json`. Press `q` to detach without stopping it. Reopen the TUI to reattach. When the job finishes, the status line shows the verdict table and the path of `prop-pilot/prop-pilot-report.json`.

Press `p` to show `keyframes/prop-review.png`. Review that sheet for missing props and impossible grips. The runner does not score the human review.

The agent and CLI path remains:

```fish
.venv/bin/python scripts/prop_pilot.py shots.json --shots 001,002,003 --seeds 11,22,33 --out-dir prop-pilot --backend wangp-cli
```

## Pass criteria

The new arm passes only if all of these hold:

- Each hero prop is detected in 3 of 3 keyframes.
- Median DINOv2 similarity is at least 0.60 and at least 0.10 above the baseline median.
- Scale is within ±35% of the anchor ratio where a hand or person is measurable.
- Human review of `prop-review.png` finds no missing props and no impossible grips.

If the new arm does not pass, record which criterion failed and on which shot. Do not start deferred prop options.
