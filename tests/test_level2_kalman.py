import numpy as np

from level2.kalman import make_ball_filter

K = {"meas_std": 2.0, "accel_noise_std": 30.0, "init_vel_std": 900.0, "init_acc_std": 1000.0}


def test_tracks_parabola_and_recovers_gravity():
    dt, rng = 1 / 30, np.random.default_rng(0)
    t = np.arange(40) * dt
    x, y = 100 + 300 * t, 200 - 400 * t + 0.5 * 800 * t ** 2
    kf = make_ball_filter((x[0], y[0]), dt, K)
    err = []
    for k in range(1, 40):
        kf.predict()
        kf.update((x[k] + rng.normal(0, 2), y[k] + rng.normal(0, 2)))
        err.append(np.hypot(kf.x[0] - x[k], kf.x[1] - y[k]))
    assert np.mean(err[10:]) < 2.0
    assert abs(kf.x[5] - 800) < 200


def test_gate_rejects_far_measurement():
    kf = make_ball_filter((0, 0), 1 / 30, K, v0=(300, 0))
    for k in range(1, 10):
        kf.predict()
        kf.update((10 * k, 0))
    kf.predict()
    assert kf.mahalanobis2((100, 0)) < 9.21 < kf.mahalanobis2((100, 200))
