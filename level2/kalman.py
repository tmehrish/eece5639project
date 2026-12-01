from __future__ import annotations

from typing import Any

import numpy as np

# Constant acceleration model in image space with state x y vx vy ax ay and measurement x y.
# A ball in free flight follows a near parabolic image path so ay is roughly constant between hits and bounces.


# Linear Kalman filter with predict and update and Mahalanobis gating
class KalmanFilter:
    # Stores the model matrices and the initial state and covariance
    def __init__(self, F: np.ndarray, H: np.ndarray, Q: np.ndarray, R: np.ndarray, x0: np.ndarray, P0: np.ndarray):
        self.F, self.H, self.Q, self.R = (np.asarray(a, float) for a in (F, H, Q, R))
        self.x = np.asarray(x0, float).copy()
        self.P = np.asarray(P0, float).copy()

    # Prior estimate and covariance one step ahead
    def predict(self) -> np.ndarray:
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.x

    # Innovation and its covariance for a measurement
    def innovation(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        nu = np.asarray(z, float) - self.H @ self.x
        return nu, self.H @ self.P @ self.H.T + self.R

    # Squared Mahalanobis distance of a measurement from the prediction used for gating
    def mahalanobis2(self, z: np.ndarray) -> float:
        nu, S = self.innovation(z)
        return float(nu @ np.linalg.solve(S, nu))

    # Corrects the state with a measurement using the Joseph form so P stays symmetric positive definite
    def update(self, z: np.ndarray) -> np.ndarray:
        nu, S = self.innovation(z)
        K = self.P @ self.H.T @ np.linalg.inv(S)
        I_KH = np.eye(len(self.x)) - K @ self.H
        self.x = self.x + K @ nu
        self.P = I_KH @ self.P @ I_KH.T + K @ self.R @ K.T
        return self.x

    # Adds extra process noise without moving the state for a step where the motion model broke
    def inflate(self, factor: float) -> None:
        self.P = self.P + factor * self.Q

    # Position variance in px^2
    @property
    def pos_var(self) -> np.ndarray:
        return np.diag(self.H @ self.P @ self.H.T)


# F H Q R of the 2D constant acceleration model where acceleration changes by accel_noise_std each step
def const_accel_model(dt: float, meas_std: float, accel_noise_std: float
                      ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    f1 = np.array([[1.0, dt, 0.5 * dt * dt], [0.0, 1.0, dt], [0.0, 0.0, 1.0]])
    g = np.array([[0.5 * dt * dt], [dt], [1.0]])
    q1 = g @ g.T * accel_noise_std ** 2
    order = [0, 3, 1, 4, 2, 5]
    F6, Q6 = np.zeros((6, 6)), np.zeros((6, 6))
    F6[:3, :3] = F6[3:, 3:] = f1
    Q6[:3, :3] = Q6[3:, 3:] = q1
    H = np.zeros((2, 6))
    H[0, 0] = H[1, 1] = 1.0
    return F6[np.ix_(order, order)], H, Q6[np.ix_(order, order)], np.eye(2) * meas_std ** 2


# Starts a filter at a measurement with an optional initial velocity in px/s
def make_ball_filter(z0: np.ndarray, dt: float, k: dict[str, Any], v0: tuple[float, float] = (0.0, 0.0)
                     ) -> KalmanFilter:
    F, H, Q, R = const_accel_model(dt, k["meas_std"], k["accel_noise_std"])
    x0 = np.array([z0[0], z0[1], v0[0], v0[1], 0.0, 0.0])
    P0 = np.diag([k["meas_std"] ** 2] * 2 + [k["init_vel_std"] ** 2] * 2 + [k["init_acc_std"] ** 2] * 2)
    return KalmanFilter(F, H, Q, R, x0, P0)
