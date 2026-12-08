# EECE 5639: Tennis Court, Ball Tracking and Line Calls

A computer-vision project for tennis footage from a single static camera.

- **Level 1:** detect court lines/corners, estimate a court-plane homography, and provide geometry uncertainty.
- **Level 2:** detect and track the ball, keeping measured and predicted positions separate.
- **Level 3 (Shihua):** fit possible bounce events, project supported contact regions, and make conditional line calls or abstain.

This README is the starting guide for **Level 3 on `main`**. For the other modules, see
[Level 2 instructions](level2/README.md) and the Level 1 settings in
[`configs/level1.yaml`](configs/level1.yaml). The [detailed Level 3 guide](level3/README.md)
contains schemas, evaluation protocols, and additional examples.

## 1. Install

Use **Python 3.12**. Run all commands from the repository root, not from inside `level3/`.

```bash
git clone https://github.com/tmehrish/eece5639project.git
cd eece5639project
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r level3/requirements.txt
```

On Windows PowerShell, activate with `.\.venv\Scripts\Activate.ps1` instead.
The Level 3 requirements include the root dependencies and `pandas`. If you already
have a clone, update to the latest `main` without discarding local work; you do not
need a personal Level 3 branch. Reuse an existing environment rather than recreating it.

## 2. Start here: a demo with no dataset download

These two commands are enough to run the event-fitting part:

```bash
python -m level3.prepare --demo --output outputs/level3/quickstart-data
python -m level3.run \
  --manifest outputs/level3/quickstart-data/manifest.json \
  --split dev --method piecewise --evaluate \
  --output outputs/level3/quickstart-results
```

Open these files after the run:

| File | What to look for |
| --- | --- |
| `outputs/level3/quickstart-results/scene_1301_bounce.json` | Event `status`, candidate `frame`/`t_sec`, and `fit_diagnostics`. |
| `outputs/level3/quickstart-results/metrics.csv` | Per-clip event precision/recall/F1 and timing results. |
| `outputs/level3/quickstart-results/summary.json` | Aggregate event counts, coverage, and matched timing errors. |

The demo uses **simulated trajectories**, not rendered images or a real detector.
It does not produce a video or an in/out decision, and is not a real-video accuracy test.
A detected event is only a bounce **candidate**, not proof of physical ground contact.

**Reruns:** every Level 3 `--output` must be a fresh or empty directory. Keep the
prepared input and choose a new result directory to rerun fitting. Do not delete
someone else's results or bypass the overwrite check.

`--method piecewise` selects the continuous robust fit. `--method baseline` selects
the direction-change baseline; omitting `--method` also selects baseline. Use
`--method both` with a fresh output directory to compare them; results then go under
`baseline/` and `piecewise/`, with `comparison.json` when references are supplied.
Settings are in [`configs/level3.yaml`](configs/level3.yaml).

## 3. Run on a teammate's Level 2 track

No bounce labels or Level 1 result are needed for this event-fitting step. Ask for the
native Level 2 CSV, for example `outputs/level2/game1_Clip11.csv`. It is an external
input, not a file included in a fresh clone. See the [Level 2 guide](level2/README.md)
if you still need to generate it from video frames.

```bash
python -m level3.run \
  --track outputs/level2/game1_Clip11.csv \
  --method piecewise \
  --output outputs/level3/game1_Clip11-events
```

The prediction is `outputs/level3/game1_Clip11-events/game1_Clip11.json`.
Level 3 uses measured `x_raw`, `y_raw` positions with `state=detected`, actual timestamps,
and track IDs. Do not replace them with Kalman-smoothed or prediction-only positions.
`unknown` with a reason such as `track_discontinuity` is a valid refusal, not a crash.

For evaluation, supply a separately prepared, matching reference using `--reference`.
For original-frame alignment, paired reference/tracker evaluation and video overlays,
see [Stage 4](level3/README.md#stage-4-actual-tracking-input-and-error-propagation).
`level3.run` itself writes JSON/CSV, not an overlay video.

## 4. Add court placement and line calls

This is a separate step after event fitting. The following inputs must describe the
**same clip, image coordinates and prediction timeline**:

| Input | Where it comes from |
| --- | --- |
| Event JSON | The `level3.run` output above (schema 2.0). |
| Level 1 JSON and uncertainty `.npz` sidecar | The Level 1 handoff. Keep the sidecar at the relative path recorded in the JSON. |
| Ball-measurement JSON | Clear ball bounding boxes from manual measurement or segmentation, not just tracker centers. |
| Contact-review JSON | Contact confirmation and supported error bounds; needed for a definitive line call, not for the first pass. |

For Level 1 generation, set `paths.tracknet_root` in `configs/level1.yaml` to your own
data folder before using the teammate's `python -m level1.run_tracknet` command.
If the Level 1 and Level 2 outputs already exist, do not regenerate them just to run Level 3.

The commands below assume you have supplied the measurement/review files at the example
paths; the demo does **not** generate them. Their formats and timeline requirements are in
[ball measurements](level3/README.md#required-ball-size-evidence) and
[contact/error evidence](level3/README.md#contacterror-evidence).

First pass, without a contact review:

```bash
python -m level3.placement \
  --events outputs/level3/game1_Clip11-events/game1_Clip11.json \
  --court-result outputs/level1/game1_Clip11.json \
  --measurements outputs/level3/inputs/game1_Clip11-ball-boxes.json \
  --output outputs/level3/game1_Clip11-placement
```

This writes `placements.json` and `line-calls.json`. Without contact/error evidence,
line decisions remain `unknown`. If ball boxes are not yet available, omit
`--measurements`; the program will not invent a ball radius or contact location.

To make reviewed decisions, read `placement_fingerprint` from the first pass's
`line-calls.json`, and bind the contact-review file to those exact candidates. Then
rerun with the **same event, court and measurement inputs** and a **new output directory**:

```bash
python -m level3.placement \
  --events outputs/level3/game1_Clip11-events/game1_Clip11.json \
  --court-result outputs/level1/game1_Clip11.json \
  --measurements outputs/level3/inputs/game1_Clip11-ball-boxes.json \
  --contact-reviews outputs/level3/inputs/game1_Clip11-contact-reviews.json \
  --output outputs/level3/game1_Clip11-reviewed
```

Do not mark contact or errors as confirmed just to get a call. Reviews must bound
tracking, ball-bottom, bounce-time and model-bias errors. Changed inputs invalidate old
review fingerprints. Only use an automatic H with `status=ok`; reject known incorrect
fits even if marked `ok` (the reported `game5_Clip4` case) via `--reject-auto-reason`.
A separately paired manual calibration can be supplied with `--manual-court-result`;
otherwise unusable geometry stays unknown.

Read `events[*].status` and `reason` in `line-calls.json`, not just the run-level status:

| Decision | Meaning |
| --- | --- |
| `in` | The whole supported region is inside/on the singles outer boundaries. |
| `out` | The whole supported region is beyond at least one outer boundary. |
| `too_close_to_call` | The supported region overlaps inside and outside. |
| `unknown` | Contact, error bounds, tracking or calibration are insufficient. |

An empty upstream unknown stays unknown; `no_candidates` is a different result. H is
valid only on the court plane, and `2 sigma` is a geometry band, **not** total error
or a 95% guarantee. These are conditional point-contact decisions, not certified officiating.

## 5. Quick checks and troubleshooting

Run the focused event/placement/line-call checks:

```bash
python -m pytest -q tests/test_level3_run.py \
  tests/test_level3_placement.py tests/test_level3_line_call.py
```

- **`No module named level3`:** run from the repository root with the environment activated.
- **Missing `pandas` or another dependency:** install `level3/requirements.txt`, not only the root requirements.
- **Output already exists:** choose a fresh output directory; existing results are intentionally protected.
- **No `line-calls.json` after fitting:** `level3.run` finds candidates; `level3.placement` produces line decisions.
- **`unknown`:** inspect the output's `reason`, event-level reasons and input errors. A successful command does not guarantee a usable event or line call.

For full schema examples and more experiments, use the [Level 3 reference guide](level3/README.md).
