"""GPS-IMU Extended Kalman Filter localization."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from src.sensors.sensor_suite import GPSMeasurement, IMUMeasurement


@dataclass
class EKFState:
    x: float
    y: float
    yaw: float
    speed: float


class VehicleEKF:
    def __init__(
        self,
        initial_state: EKFState,
        dt: float,
        gps_noise_std: float = 0.35,
    ) -> None:
        self.dt = float(dt)
        self.state = np.array(
            [
                initial_state.x,
                initial_state.y,
                initial_state.yaw,
                initial_state.speed,
            ],
            dtype=float,
        )

        self.P = np.diag(
            [
                0.8**2,
                0.8**2,
                math.radians(5.0) ** 2,
                0.6**2,
            ]
        )

        self.H = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
            ],
            dtype=float,
        )

        self.R = np.eye(2, dtype=float) * gps_noise_std**2

    def predict(self, imu: IMUMeasurement) -> EKFState:
        x, y, yaw, speed = self.state
        dt = self.dt

        next_x = x + dt * speed * math.cos(yaw)
        next_y = y + dt * speed * math.sin(yaw)
        next_yaw = self.wrap_angle(
            yaw + dt * imu.yaw_rate
        )
        next_speed = max(
            0.0,
            speed + dt * imu.acceleration,
        )

        F = np.array(
            [
                [
                    1.0,
                    0.0,
                    -dt * speed * math.sin(yaw),
                    dt * math.cos(yaw),
                ],
                [
                    0.0,
                    1.0,
                    dt * speed * math.cos(yaw),
                    dt * math.sin(yaw),
                ],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=float,
        )

        Q = np.diag(
            [
                0.003,
                0.003,
                2e-6,
                0.002,
            ]
        )

        self.state = np.array(
            [
                next_x,
                next_y,
                next_yaw,
                next_speed,
            ],
            dtype=float,
        )

        self.P = F @ self.P @ F.T + Q
        return self.estimate

    def update_gps(self, gps: GPSMeasurement) -> EKFState:
        z = np.array([gps.x, gps.y], dtype=float)
        innovation = z - self.H @ self.state
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)

        self.state = self.state + K @ innovation
        self.state[2] = self.wrap_angle(self.state[2])

        I = np.eye(4, dtype=float)
        correction = I - K @ self.H
        self.P = (
            correction @ self.P @ correction.T
            + K @ self.R @ K.T
        )
        return self.estimate

    @property
    def estimate(self) -> EKFState:
        return EKFState(
            x=float(self.state[0]),
            y=float(self.state[1]),
            yaw=float(self.state[2]),
            speed=float(self.state[3]),
        )

    @staticmethod
    def wrap_angle(angle: float) -> float:
        return (angle + math.pi) % (2.0 * math.pi) - math.pi
