# Level 2: ball detection and tracking (Feiyu)

Run everything from the repo root. Level 2 reads the TrackNet path and the Level 1 outputs folder
from `configs/level1.yaml`, so the data path lives in one place. Its own settings are in `configs/level2.yaml`.

```bash
python -m level2.run --clip <tracknet_root>/game1/Clip1 --eval --video   # one clip
python -m level2.run --games 1-6 --eval                                    # several games
python -m level2.run --split dev --eval --method diff3                     # a split from configs/splits.yaml
python -m level2.run --games 7-10 --eval --no-court                        # without the Level 1 prior
python -m level2.synth --n 20                                              # synthetic clips with exact truth
python -m level2.export_gt --games 1-10                                    # ground truth tracks for Level 3
```

Outputs in `outputs/level2/`: one `<clip_id>.csv` track per clip, `videos/<clip_id>.mp4` overlays
(green detected, orange predicted, red cross ground truth, blue search region), `metrics_*.csv`,
and `ground_truth/<clip_id>.csv` from `export_gt`.

## For Level 3

```python
from level2.api import load_ball_track
track = load_ball_track("game7_Clip1")                     # or ground_truth=True while developing
frames, xy = track.raw_points()                            # use these raw detections for bounce fitting
```

One row per frame. `x y` are Kalman filtered and round off the bounce kink, so fit to `x_raw y_raw`.
`state` is `detected` or `predicted` (coasting through occlusion) or `none`. All positions are image pixels.

## Pipeline

1. **Foreground** (`detect.py`): median background (Level 1's `median_background`), three frame
   differencing, or MOG2. Median works best on short clips because MOG2 needs warm up frames.
2. **Candidates**: opening and dilation, connected components, size and aspect limits (blur makes streaks),
   people rejection, and a soft score from color, brightness, shape and expected size.
3. **Court prior** (`court_prior.py`): from the Level 1 homography, a search region (court plus margins,
   extended upward for a ball in the air) and the expected ball size at each image position from the
   largest singular value of the court to image Jacobian. H is never used to place an airborne ball on the court.
4. **Tracking** (`kalman.py`, `tracker.py`): constant acceleration Kalman filter, Mahalanobis gating,
   Hungarian assignment, M of N confirmation, coasting through occlusion, covariance inflation at hits and
   bounces, and track selection by hits times speed times detector score.

## Synthetic results so far

Eight clips from `level2.synth` (Level 1 scenes plus a 3D ball with gravity, one bounce near a line,
motion blur, occlusion by people and the net), tolerance 5 px:

| setting | F1 | mean error |
|---|---|---|
| threshold 15 (default) | 0.93 | 1.3 px |
| threshold 12, no prior | 0.70 | |
| threshold 12, court prior | 0.87 | |

The prior matters when the detector is noisy, which real broadcast footage will be. Retune on dev games.
