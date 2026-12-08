# Level 3: event fitting, conditional placement and uncertainty-aware line decisions

This module provides trajectory/reference preparation, event fitting, paired tracker
evaluation, conditional court projection and conservative singles line decisions.
It reuses Level 1/2 without changing their algorithms. Definitive decisions require
confirmed contact and a declared complete error envelope; otherwise the system abstains.
Outputs are not certified physical-contact, total-error coverage or officiating claims.

Run commands from the repository root on the group repository's `main` branch.
Start with the [root README quickstart](../README.md) for installation and a no-download demo.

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

Preparation, prediction, tracking capture and paired evaluation require a fresh or empty
output directory. A competing writer to the same destination is rejected rather than
replacing or mixing results. Results appear at the destination only after the entire run
finishes successfully; ordinary failures discard unpublished work and preserve existing
contents. After an abrupt process termination, choose a fresh directory rather than
overriding a remaining reservation. Different output directories can run independently.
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

## Stage 3: continuous piecewise fitting

Choose `--method baseline`, `--method piecewise`, or `--method both`. The default remains
the original baseline. `both` runs both models on exactly the selected inputs before
opening their references, writes `baseline/` and `piecewise/` result directories, and
adds `comparison.json`.

The new method scans overlapping observation windows independently of the baseline
angle gate. It compares a smooth 2D quadratic (six parameters) with two quadratics
sharing one image position at one fitted event time (eleven parameters). Derivatives
may change at that time. It does not intersect two independently fitted curves.
These image-space quadratics are local approximations under perspective, not exact
3D ballistic recovery or proof of ground contact.

Both models use actual timestamps, normalized time, the same `sigma_px`, and SciPy
`least_squares(loss="soft_l1")` with analytic Jacobians. Conditional linear fits seed
bounded event-time optimization. Model selection uses:

```text
penalized_gain = smooth_loss - piecewise_loss - penalty_per_parameter * (11 - 6)
```

Losses sum soft-L1 residual penalties normalized by the same pixel noise scale.
This is an empirical complexity-penalized criterion, not a p-value or probability.
A lower split residual alone is insufficient. Acceptance also checks convergence,
two-sided inlier support, outlier fraction, a fitted velocity impulse, and event-time
stability under actual refits with trimmed support windows. No fit crosses an
unsupported observation gap or track switch. `fit` settings live in `configs/level3.yaml`;
freeze them before opening held-out evaluation results.
Overlapping accepted candidates are ranked by fitted robust residual per remaining
degree of freedom before temporal suppression. Raw loss reductions from different
support windows are not directly comparable and must not decide event location.

Fitted seconds are mapped to fractional frames through the original full time/frame
timeline, not `time * fps` or a compressed list of detections. The fitted image position
is a ball-center/event estimate, **not** a ground-plane contact point. Each fit diagnostic
records both losses, penalized gain, per-coordinate pixel RMSE, support counts, fitted
velocities, support interval, measured stability span in frames, and acceptance/rejection
reason. Stability is support sensitivity, not a calibrated confidence interval.

### Varied synthetic stress cases

```bash
python -m level3.benchmark --output outputs/level3/stress-data
python -m level3.run --manifest outputs/level3/stress-data/manifest.json \
  --split dev --method both --evaluate --output outputs/level3/stress-dev
```

Each independent scene family varies camera, fractional contact phase, velocity, and
restitution. All six cases stay in one split: clean/noisy/dropout-plus-outlier bounces,
a long-occluded positive, a smooth apex negative, and an above-ground racket-hit negative.
The ball-center simulation meets the court at minus the ball radius without ground
clamping. No rendered images or learned detections are involved. The same scene's
corruptions are related samples, not independent evidence. `--scenes-per-split N` grows
the dataset; use small inputs for development checks.

After development, evaluate once without retuning:

```bash
python -m level3.run --manifest outputs/level3/stress-data/manifest.json \
  --split eval --method both --evaluate --output outputs/level3/stress-eval
```

### Public real annotation-only comparison

The public derived annotation CSVs are available at a pinned repository revision.
Download them separately into ignored local outputs; no third-party labels are
committed to this repository:

```bash
mkdir -p outputs/level3/public-inputs
curl -fL https://raw.githubusercontent.com/tan1199/TrackNet/829c69c22b1ae6163fd8f0463bbffaa6112284f5/labels_train.csv \
  -o outputs/level3/public-inputs/labels_train.csv
curl -fL https://raw.githubusercontent.com/tan1199/TrackNet/829c69c22b1ae6163fd8f0463bbffaa6112284f5/labels_val.csv \
  -o outputs/level3/public-inputs/labels_val.csv
python -m level3.benchmark --public-labels-dir outputs/level3/public-inputs \
  --split dev --limit 1 --output outputs/level3/public-dev-data
python -m level3.run --manifest outputs/level3/public-dev-data/manifest.json \
  --method both --evaluate --output outputs/level3/public-dev-results
```

Use `--split eval` and fresh output directories for held-out annotations. The importer
merges both shuffled upstream CSVs **before** applying actual match splits from
`configs/splits.yaml`. It sorts eligible original clip IDs before `--limit`; it never
requires a positive event or selects by detector success. Incomplete-status clips are
excluded with per-clip reasons and counts in metadata and CLI output. Results therefore
describe only this complete-annotation subset, not all matches.

The public generator omits original frames 0 and 1. The adapter retains only a complete
contiguous observed suffix, rebases frame/time, records its original offset and paths,
and rejects gaps/conflicts rather than making runtime dummy images or labels. Coordinates
are the generator's original 1280x720 pixels; `path1` and `gt_path` identify the annotated
frame. Metadata records source hashes, coordinate evidence, exclusions, and limitations.
These are known labeled positions, **not** actual tracker outputs. Frame-level event
labels cannot establish physical subframe accuracy; the simulation is the timing oracle.
The [public bounce trainer](https://github.com/yastrebksv/TrackNet/blob/main/bounce_train.py)
also uses `status == 2`, but this is not independent physical-contact verification.

### Fair comparison and code locations

Every method's full metrics retain unknown positives as false negatives and report
coverage/negative-clip false alarms. `comparison.json` additionally measures timing on
the intersection of matched **reference-event identities**, so a method cannot appear
more precise just by missing harder events. Inspect both full F1/coverage and paired
timing; neither method is promised to win. Above-ground hits can remain false positives
because trajectory discontinuity alone cannot certify a ground bounce.

| File | Responsibility |
| --- | --- |
| `level3/fit.py` | Joint robust fitting, model selection, stability and fractional timing |
| `level3/config.py`, `configs/level3.yaml` | Support, loss, penalty and stability settings |
| `level3/run.py` | Baseline/piecewise selection and identical-input comparison |
| `level3/io_schema.py` | Fractional events and finite, measured fit diagnostics |
| `level3/evaluate.py` | One-to-one event scoring and common-event timing comparison |
| `level3/benchmark.py` | Group-isolated stress data and real public annotation preparation |
| `tests/test_level3_fit.py` | Numerical, noise, gap, no-event and unstable-fit regressions |

Prediction results now use schema **2.0** for fit diagnostics. Regenerate old 1.0
prediction JSON with the current runner; old prediction files are rejected explicitly.
Manifest and reference files remain **1.0**, so prepared inputs do not need migration.


## Baseline and shared output contract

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

- `bounce_detected`: one or more supported candidate events with frame, timestamp,
  image position, velocity-change magnitude, and turn angle. Baseline frames are observed;
  piecewise frames/times and image positions are model estimates, never ground positions.
- `no_bounce`: no supported event in the observed, two-sided evaluable portion. This is
  a method decision, not a guarantee about unobserved video or physical contact.
- `unknown`: too few measurements, low coverage, unsupported gaps or edges, optimization
  failure, or an unsupported/unstable fit. `reason` explains why.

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
python -m pytest -q tests/test_level3_*.py \
  tests/test_level2_io_schema.py tests/test_level2_dataset.py
```

These checks cover trajectory numerics, original-frame alignment, pixel-driven tracking,
four-condition scoring, and decoded-video integrity. They do not establish general
real-video line-calling accuracy; contact geometry and uncertainty-aware calls remain separate.

## Stage 4: actual tracking input and error propagation

Stage 3 public annotation runs used `source=ground_truth`, not image-derived tracking.
Stage 4 explicitly pairs those reference-position controls with `source=tracker`
trajectories generated by the existing Level 2 detector and Kalman/Hungarian tracker.
It does not copy reference coordinates, insert labels into inference, or change
teammates' source files. Both input sources use the same frozen event settings:

| Condition | Position input | Event method |
| --- | --- | --- |
| `reference_baseline` | Known reference positions | Velocity-change baseline |
| `reference_piecewise` | Known reference positions | Continuous robust fit |
| `tracker_baseline` | Actual Level 2 raw detections | Velocity-change baseline |
| `tracker_piecewise` | Actual Level 2 raw detections | Continuous robust fit |

### Produce tracker CSVs from original frames

Obtain the required original TrackNet clips from the
[public Kaggle mirror](https://www.kaggle.com/datasets/sofuskonglevoll/tracknet-tennis).
Only the selected clips are needed; no full archive download is required. The local
acquisition cache is `outputs/level3/raw-inputs/tracknet-kaggle/Dataset`, with original
`gameN/ClipN/0000.jpg` frame layout and ignored download provenance. Do not commit
third-party frames or signed download URLs. Original annotation copies and hashes are
kept separately in `outputs/level3/public-inputs` as described above.

For a small development run, prepare the complete-annotation subset, then run inference
on actual image pixels. All output directories must be fresh:

```bash
python -m level3.benchmark --public-labels-dir outputs/level3/public-inputs \
  --split dev --limit 1 --output outputs/level3/stage4-dev-reference
python -m level3.stage4 capture \
  --oracle-manifest outputs/level3/stage4-dev-reference/manifest.json \
  --frames-root outputs/level3/raw-inputs/tracknet-kaggle/Dataset \
  --split dev --clip-id game1_Clip11 --domain real_video \
  --output outputs/level3/stage4-dev-tracker
python -m level3.stage4 evaluate --pairs outputs/level3/stage4-dev-tracker/pairs.json \
  --split dev --overlay --output outputs/level3/stage4-dev-evaluation
```

Capture calls unchanged `BallDetector.detect_clip` and `track_candidates`; FPS is
declared from the source frame sequence's matching oracle metadata. The median method
uses the same evenly selected background frames without buffering the whole clip.
No event reference or ball-position label is read by inference. `--level2-config`
selects an explicit tracker configuration. Court prior is explicitly **off** unless
`--court-results` supplies matching usable Level 1 JSONs; an unusable requested prior
fails rather than silently changing the experiment. `--image-size` defaults to the
original TrackNet 1280x720 coordinate system and must match decoded images.

Capture records effective settings, configuration/source hashes, every input-frame
hash, original frame anchor, domain, and tracker provenance. `--domain synthetic_render`
is required for rendered experiments; a tracker run on rendered pixels is not
real-video evidence. Human reference annotations of renders may retain
`source=ground_truth`; the domain declaration, not that tag, identifies the media type.

For independent actual-match evaluation, prepare the eval references, select only a
clip whose images are available, and keep all parameters unchanged:

```bash
python -m level3.benchmark --public-labels-dir outputs/level3/public-inputs \
  --split eval --output outputs/level3/stage4-eval-reference
python -m level3.stage4 capture \
  --oracle-manifest outputs/level3/stage4-eval-reference/manifest.json \
  --frames-root outputs/level3/raw-inputs/tracknet-kaggle/Dataset \
  --split eval --clip-id game7_Clip2 --domain real_video \
  --output outputs/level3/stage4-eval-tracker
python -m level3.stage4 evaluate --pairs outputs/level3/stage4-eval-tracker/pairs.json \
  --split eval --overlay --output outputs/level3/stage4-eval-evaluation
```

Do not tune after seeing held-out results. Reusing an inspected clip for debugging
does not make it a new blind test. `--clip-id`/`--limit` select by declared identity and
ordering before loading event labels, never by detection success. A manifest containing
both dev and eval requires `--split`, rather than silently pooling them.

### Pair external teammate CSVs with explicit original-frame anchors

If the teammate already produced a real tracker CSV, no inference rerun is necessary.
Create a paired manifest, with paths relative to that manifest:

```json
{
  "schema_version": "1.0",
  "cases": [{
    "clip_id": "game1_Clip11",
    "tracker": "tracker/game1_Clip11.csv",
    "oracle": "reference/tracks/game1_Clip11.csv",
    "reference": "reference/references/game1_Clip11.json",
    "group_id": "game1", "split": "dev", "domain": "real_video",
    "tracker_start_frame": 0, "oracle_start_frame": 2,
    "image_size": [1280, 720],
    "frames_dir": "Dataset/game1/Clip11", "media_start_frame": 0
  }]
}
```

`frames_dir` or `video_path` is optional for CSV-only evaluation; provide exactly one
plus its `media_start_frame` for `--overlay`. The tracker must cover the **entire**
oracle/reference original interval. The aligner crops only the tracker, preserves
all missing/predicted states and IDs, and reindexes to the oracle span; it does not
intersect away hard reference events. Public derived references omit original frames
0 and 1, so full-clip tracking must be aligned using the recorded two-frame offset.
Other preparations require recorded origin metadata or explicit `--oracle-start-frame`.

Tracker times are rebased by their actual first selected timestamp to the oracle's
origin while preserving intervals; independent clocks must agree within the explicit
2ms serialization tolerance (`--timestamp-tolerance-sec`). FPS mismatches, missing
span coverage, unsafe group splits, or clock drift fail explicitly. Tolerance is not
permission to stretch video, resample observations, or change event answers. Numeric
source filenames must be contiguous; renamed files need an explicit media anchor.

### Reports and visualization

Evaluation writes predictions for all four conditions, `alignment/` evidence,
`diagnostics/` JSON, `comparison.json`, `four_way_metrics.csv`, `experiment.json`,
and a readable `report.md`. Algorithm comparison is paired within each input source;
tracking-input comparison is paired within each algorithm. Timing is reported only on
the corresponding common matched reference-event identities. Unknown positives retain
false negatives and missing evidence stays visible.

Diagnostics report raw coverage, missing/predicted observations, correct-position
recall, conditional localization errors, local two-sided support, longest missing
runs, ID changes, per-event outcomes and unmatched candidates. A tracking-degradation
signal requires a matched reference-input event and a missed/unknown tracker-input
counterpart. Reference-input failures are not blamed on tracking alone. Flags are
evidence associations, not a unique causal decomposition or proof that an event was
a racket hit. Missing oracle positions leave detections unscored rather than proving
false ball detections. Score/covariance fields are not treated as calibrated raw
measurement probabilities.

Overlays decode the full aligned interval without skipping media, distinguish raw
measured dots, filtered rings and predicted diamonds, and label positions/events from
the offline reference separately. Original and aligned frames, timestamps and
REAL VIDEO/SYNTHETIC RENDER domain are shown. Fractional events appear on their nearest
image without claiming that contact was captured there. Output videos are decoded
again to verify count, dimensions and FPS; 29.97fps is not silently accepted as30fps.
No overlay makes an in/out or certified physical-contact call.

| File | Stage 4 responsibility |
| --- | --- |
| `level3/integration.py` | Paired manifests, strict sources, original-frame/time alignment |
| `level3/track_input.py` | Pixel-driven unchanged Level 2 inference and producer provenance |
| `level3/stage4.py` | Capture/evaluate CLI, fixed four-way experiments and readable reports |
| `level3/diagnostics.py` | Tracking-quality evidence and conservative event-error associations |
| `level3/overlay.py` | Media-aligned observation/event video with decoded-output validation |
| `tests/test_level3_{integration,track_input,stage4,diagnostics,overlay}.py` | Alignment, inference, evaluation and video regressions |


## Stage 5: conditional ball-bottom placement and court uncertainty

`python -m level3.placement` consumes an existing schema 2.0 event result and a matching
Level 1 JSON with its relative uncertainty sidecar. It uses the existing `load_level1`,
`image_to_court`, and `position_sigma_cm` APIs. It does not rerun court detection,
change tracking, manufacture event candidates, or treat a ball center as a ground point.

For example, consume a real Stage 4 prediction and the Stage 4 handoff bundle:

```bash
python -m level3.placement \
  --events outputs/level3/step3-check.JE5zrH/with-prior-evaluation/predictions/tracker_piecewise/game1_Clip11.json \
  --court-result outputs/level3/step4-check.gWiNjt/handoff-bundle/game1_Clip11.json \
  --output outputs/level3/placement-dev
```

These cached paths are local examples, not committed data. An input event decision of
`unknown / track_discontinuity` remains unknown; the geometry stage cannot create a
bounce to fill the gap. A `no_bounce` event decision becomes `no_candidates`, not a
certificate of no physical court contact.

### Required ball-size evidence

The existing tracker CSV supplies centers, not verified outlines. To project a supported
candidate, additionally pass `--measurements /path/to/ball-boxes.json`. Boxes must come
from explicit manual measurements or segmentation, with a declared source/domain and
quality. Do not derive radius from foreground area, silently choose a fixed pixel offset,
or label motion-blurred/occluded boxes as clear.

The following is a **synthetic format example**, not annotations of the real clip:

```json
{
  "schema_version": "1.0",
  "clip_id": "example_clip",
  "fps": 30.0,
  "n_frames": 20,
  "image_size": [192, 128],
  "frame_space": "prediction",
  "source": "synthetic_ground_truth",
  "domain": "synthetic_render",
  "observations": [
    {"frame": 8, "t_sec": 0.266666667, "bbox_xyxy": [76, 66, 84, 74], "track_id": 0, "quality": "clear"},
    {"frame": 9, "t_sec": 0.3, "bbox_xyxy": [80, 68, 88, 76], "track_id": 0, "quality": "clear"}
  ]
}
```

`bbox_xyxy` contains pixel-center extrema `[left, top, right, bottom]`, not width/height.
Sources are `manual`, `segmentation`, or `synthetic_ground_truth`; domains are
`real_video` or `synthetic_render`. Synthetic truth cannot claim real-video origin.
Qualities are `clear`, `blurred`, `occluded`, or `uncertain`. Only clear, unclipped
measurements can support a projection.

IDs, FPS, frame count and image dimensions must match the event/calibration inputs.
Measurements use the **prediction timeline**, not raw-image filename indices. In a
Stage 4 run aligned to original frames 2–129, prediction frame 37 corresponds to
original frame 39. Apply the recorded alignment when preparing measurements; the
placement stage never guesses an offset or replaces actual seconds with `frame/fps`.

At an exact measured frame, the vertical half-height is taken from its measured box.
A fractional event requires same-ID adjacent measurements bracketing its frame and
timestamp. The radius is interpolated using actual seconds, then added to the fitted
candidate center's vertical coordinate. This estimates the bottom at the candidate
time; it does not map the bottom of a nearest frame that may still be airborne.
Clock inconsistency, center disagreement, clipping, poor quality, missing support,
gaps or ID changes produce explicit unknown reasons.

### Calibration and uncertainty safeguards

Automatic geometry requires `status=ok`; a status flag is not independent proof of a
correct fit. Known incorrect fits must be rejected through `--reject-auto-reason TEXT`
or the equivalent receiver argument. In particular, the Level 1 author identified
`game5_Clip4` as incorrect despite `ok`; keep its rejection explicit in the experiment
record rather than silently deleting it or hardcoding a special correction.

`--manual-court-result` can supply a separately paired manual result when automatic
geometry is unusable. A manual H stored on an automatic result cannot reuse that
automatic result's uncertainty map. Missing, singular, inconsistent, untrusted or
unpaired geometry stays unknown.

The receiver checks map coverage **before** calling `position_sigma_cm`: upstream
clamps out-of-grid coordinates, so a finite return value alone is not sufficient.
Court positions are meters; `geometry_sigma_perp_cm` and `geometry_band_2sigma_cm`
are centimeters. The latter is twice the geometry-only nearest-boundary perpendicular
sigma, not a calibrated 95% interval or the combined ball/contact uncertainty.
An estimated bottom is still conditional on the event being a real contact, and finite
pixel resolution, blur, deformation and the viewing angle remain limitations.

### Independent ground-reference checks and outputs

Optionally pass `--ground-references /path/to/ground-points.json`. Its schema 1.0 object
contains `clip_id`, `image_size`, and a nonempty `points` list; each point has `id`,
`image_xy_px` and independently known `court_xy_m`. Additional annotation metadata is
retained in the report. Do not generate the reference image pixels by projecting the
same H being checked. For visible painted-line centers, use the model's centerline
coordinates, not the outer-edge coordinates used for rule boundaries.

The fresh output directory contains `placements.json`, `line-calls.json` and, when
references are supplied, `ground-check.json`. Each original placement candidate keeps
its frame/time/index and remains `projected_candidate` or `unknown`. Missing contact
reviews make line decisions unknown; an estimated bottom alone is not verified contact.
Ground-reference errors are reported in centimeters, not presented as a physical
centimeter-accuracy certificate.

```bash
python -m pytest -q tests/test_level3_court.py tests/test_level3_contact.py \
  tests/test_level3_placement.py
```


## Conditional line decisions and abstention

The placement CLI also writes `line-calls.json`. `--contact-reviews FILE` supplies
independent contact/error evidence, and `--k-sigma FLOAT` sets the positive geometric
band multiplier (default 2). Without that evidence, the program does not guess a call.

```bash
python -m level3.placement \
  --events /path/to/events.json --court-result /path/to/level1/result.json \
  --measurements /path/to/ball-boxes.json \
  --contact-reviews /path/to/contact-reviews.json \
  --output outputs/level3/reviewed-placement
```

### Contact/error evidence

Reviews use schema 1.0 with `clip_id`, `placement_fingerprint`, `source`, `domain`,
`contact_model: "point_contact"` and a `reviews` list. Sources are `manual_review`
or `synthetic_ground_truth`; domains are `real_video` or `synthetic_render`.
Synthetic truth cannot claim real-video origin. Each review contains:

- `event_index`: the original candidate index, not a filtered/reordered index.
- `ground_contact`: `confirmed`, `uncertain` or `rejected`.
- `contact_region_px`: `[umin, vmin, umax, vmax]`, the closed image-pixel envelope of
  possible contact locations; a known exact point may have zero extent.
- `covered_errors`: the explicitly bounded components: `tracking`, `ball_bottom`,
  `bounce_time` and `model_bias`. The last includes contact approximation and systematic
  projection effects not modeled by keypoint-noise Monte Carlo.
- `basis`: a nonempty description/reference supporting confirmation and the bounds.

Do not mark all components covered merely to obtain a call. Missing regions/components,
unconfirmed or rejected contacts, and an estimated bottom outside its reviewed region
produce `unknown`. This interface does not infer total error from fit residuals or
pretend that a manual declaration proves a physical accuracy guarantee.

Reviews are bound to the complete placement candidate payload, including timing,
pixel estimates and calibration provenance. First run without reviews; read the
`placement_fingerprint` from its `line-calls.json`. Use that fingerprint only for
those reviewed candidates, then rerun the same inputs with reviews and a fresh output
directory. Moving/changing input provenance may require a new review fingerprint.
Stale/wrong identities or malformed reviews fail atomically rather than reusing evidence.
The placement payload itself is independent of reviews, avoiding circular fingerprints.

### Geometry and decision rule

The whole reviewed pixel rectangle is projected through the validated H. Regions
crossing the homography horizon or extending outside the image/uncertainty grid are
unknown; they are never clamped. Its court-space bounding box is conservatively expanded
by the geometric band. The original nearest-boundary perpendicular sigma is not reused
as if it bounded every boundary: the region uses the existing map's total geometric
sigma, `sqrt(trace(covariance))`, with a maximum over grid nodes covering intersected
interpolation cells. This bounds directional geometric sigma but is **not** total contact
uncertainty, a calibrated joint 95% interval, or evidence that model bias is negligible.
Non-geometry error is represented by the reviewed envelope, not an unsupported RSS sum.

| Event status | Meaning |
| --- | --- |
| `in` | The complete expanded region lies inside/on every singles outer boundary. |
| `out` | The complete expanded region lies beyond at least one outer boundary. |
| `too_close_to_call` | A supported region overlaps inside and outside. |
| `unknown` | Contact, error bounds, candidate projection or calibration is unreliable/missing. |

The rule uses native ITF **outer edges**, not painted-line centers or a ball-radius
widening. A zero-error point exactly on an outer boundary/corner is in; nonzero
uncertainty crossing it is refused. Rectangular overapproximation can conservatively
refuse additional corner cases. These are conditional point-contact decisions for
singles ground-stroke boundaries, not service-box rules or certified contact-patch calls.
Every candidate remains in the output and counts include abstentions. Empty upstream
`unknown / track_discontinuity` remains unknown, distinct from `no_candidates`.

```bash
python -m pytest -q tests/test_level3_line_call.py tests/test_level3_region.py \
  tests/test_level3_call_schema.py tests/test_level3_placement.py
```
