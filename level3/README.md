# Level 3, stages 0–2: bounce-event baseline (Shihua)

This module adds input/reference preparation, an image-space velocity-change baseline,
and event evaluation. It reuses Level 2 CSVs and existing camera/ball physics without
changing Level 1 or Level 2. It does **not** implement sub-frame trajectory fitting,
ground-contact correction, homography-based bounce placement, or in/out calls.

Run commands from the repository root on `shihua/level3-bounce` in the personal fork.

## Environment

Python 3.12 is recommended for the existing NumPy constraint. In a fresh clone:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r level3/requirements.txt
```

The Level 3 requirements include the original requirements and add `pandas`, which
Level 2 imports but its original root requirements do not declare. The root dependency
file and teammates' algorithms are unchanged. In an already prepared environment,
activate `.venv` instead of recreating it.

## Reproducible data without a download

```bash
python -m level3.prepare --demo --output outputs/level3/demo-data
python -m level3.run --manifest outputs/level3/demo-data/manifest.json \
  --split dev --evaluate --output outputs/level3/demo-dev
```

The examples project the existing 3D ball model through the existing camera model.
They contain bounce trajectories and pre-bounce negatives. Each camera/scene and all
of its crops belong to **one** split; independent scene seeds are reserved for eval.
Tracks and reference events are separate files. `metadata.json` records physical
parameters, camera, seeds, and crop offsets. Exact fractional model bounce times come
from simulation, not the detector. There are no rendered frames, image detections,
occlusions, or camera-estimation errors: these examples do not establish real-video
performance. CSV precision follows the existing Level 2 three-decimal serialization.

After choosing thresholds on dev, use the held-out split without further tuning:

```bash
python -m level3.run --manifest outputs/level3/demo-data/manifest.json \
  --split eval --evaluate --output outputs/level3/demo-eval
```

Both preparation and prediction require a fresh or empty output directory. They will
not replace existing results. Choose another output directory for a repeat run.
Generated data/results stay under the already ignored `outputs/` directory.

## Public TrackNet annotations

Download the public dataset separately. No dataset is downloaded by these commands.
Pass its location explicitly; no teammate-specific absolute data path is used:

```bash
python -m level3.prepare --tracknet-root /path/to/TrackNet --split dev \
  --output outputs/level3/tracknet-dev-data
python -m level3.run --manifest outputs/level3/tracknet-dev-data/manifest.json \
  --split dev --evaluate --output outputs/level3/tracknet-dev-results
```

The layout is `gameN/ClipN/{frame images,Label.csv}`. `--limit N` prepares a deterministic
subset for a small development smoke run; all requested match folders must exist.
`--fps` defaults to 30; override only when it matches the actual footage.
`--splits` can supply a YAML using the existing `tracknet: {dev: [...], eval: [...]}`
layout. Default match groups come from `configs/splits.yaml`; overlapping groups fail.
Use separate directories when preparing dev and eval.

Preparation requires complete per-frame `status` labels (0 flight, 1 hit, 2 bounce).
Missing status annotations are rejected, never treated as no-bounce truth. Visibility
can be zero on a reference bounce. Consecutive bounce-labelled frames form one event
at their midpoint; these labels are frame-quantized, not exact physical contact times.
Preparation does not select clips using bounce answers, and may preserve multiple
events from a full rally. Known-position tracks have `source=ground_truth`, not tracker.

## Existing Level 2 tracker output (no event labels required)

```bash
python -m level3.run --track outputs/level2/game1_Clip1.csv \
  --output outputs/level3/tracker-game1-Clip1
```

For development evaluation, add a matching separately prepared reference:

```bash
python -m level3.run --track outputs/level2/game1_Clip1.csv \
  --reference outputs/level3/tracknet-dev-data/references/game1_Clip1.json \
  --output outputs/level3/tracker-game1-Clip1-evaluated
```

The detector reads only `detected` raw positions (`x_raw`, `y_raw`), original frame IDs,
actual timestamps, and track IDs. It never reads `status` labels or filtered `x`, `y`.
Long missing intervals and track switches split observations; predicted positions do
not count as measurements. Short allowed gaps retain their original timestamps.
Prediction finishes before evaluation opens the reference file.

## Baseline and output contract

`configs/level3.yaml` controls two-sided support, gap handling, speed, direction-change,
localized velocity-impulse and noise thresholds. Local median velocities provide a
sustained turn check. The median neighboring acceleration explains smooth curvature,
so a normal flight apex is not itself a bounce. Nearby candidates are suppressed.
Thresholds are in image pixels/seconds and need development-only calibration for
resolution and viewpoint changes. The impulse and turn angle are diagnostics, **not**
probabilities. The rule cannot reliably distinguish racket hits from ground contact;
it is a baseline for subsequent fitting/geometry, not a finished line caller.

Each `<clip_id>.json` contains source, method, FPS/frame count, detected count,
evaluated-frame bounding range, config hash, code commit, and one of:

- `bounce_detected`: one or more supported candidate events, each with observed frame,
  timestamp, image position, velocity-change magnitude, and turn angle. Stage 2 uses
  observed frames, not sub-frame timing or ground-plane positions.
- `no_bounce`: no supported event in the observed, two-sided evaluable portion. This is
  a baseline decision, not a guarantee about unobserved video or physical contact.
- `unknown`: too few measurements, low coverage, a discontinuity without a detected
  event, or a sharp edge event lacking two-sided support. `reason` explains why.

With references, `metrics.csv` records per-clip event metrics and `summary.json` pools
counts and matched timing errors. Event matching is one-to-one within an inclusive
frame tolerance, maximizing matches before minimizing timing error. Undefined metrics
are null/empty, not NaN. Unknown positive clips retain their false negatives; unknown
negative clips are not counted as correct negatives. Coverage and negative-clip false
alarms are reported alongside precision, recall, F1, and matched timing error.
This is **event** recall, not Level 2 ball-localization recall on bounce-labelled frames.

Manifest format (paths relative to the manifest; answers only in reference files):

```json
{
  "schema_version": "1.0",
  "cases": [
    {"clip_id": "game1_Clip1", "track": "tracks/game1_Clip1.csv",
     "reference": "references/game1_Clip1.json", "group_id": "game1", "split": "dev"}
  ]
}
```

Repeated clip IDs and a group appearing in both splits are rejected. Evaluation also
checks clip ID, FPS, frame count, and manifest/reference group and split agreement.

## Scoped checks

```bash
python -m pytest -q tests/test_level3_bounce.py tests/test_level3_data.py \
  tests/test_level3_evaluate.py tests/test_level3_run.py \
  tests/test_level2_io_schema.py tests/test_level2_dataset.py
```

The examples and tests verify stage 0–2 behavior only; no real-data accuracy claim is
made without running the held-out public footage. Later work is the separate formal
bounce model, tracker robustness, contact geometry, and uncertainty-aware line calls.
