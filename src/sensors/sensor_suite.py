"""Multi-rate GPS, IMU, and LiDAR-like object sensor models."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from src.environment.world import CircularObstacle
from src.vehicle.bicycle_model import VehicleState


@dataclass
class GPSMeasurement:
    x: float
    y: float


@dataclass
class IMUMeasurement:
    acceleration: float
    yaw_rate: float


@dataclass
class LidarDetection:
    range: float
    bearing: float
    radius: float


class SensorSuite:
    def __init__(
        self,
        wheelbase: float,
        gps_position_noise_std: float = 0.35,
        imu_acceleration_noise_std: float = 0.06,
        imu_yaw_rate_noise_std: float = 0.004,
        imu_acceleration_bias: float = 0.015,
        imu_yaw_rate_bias: float = 0.0015,
        lidar_range_noise_std: float = 0.04,
        lidar_bearing_noise_std: float = math.radians(0.20),
        lidar_maximum_range: float = 18.0,
        seed: int = 901,
    ) -> None:
        self.wheelbase = float(wheelbase)
        self.gps_position_noise_std = float(gps_position_noise_std)
        self.imu_acceleration_noise_std = float(imu_acceleration_noise_std)
        self.imu_yaw_rate_noise_std = float(imu_yaw_rate_noise_std)
        self.imu_acceleration_bias = float(imu_acceleration_bias)
        self.imu_yaw_rate_bias = float(imu_yaw_rate_bias)
        self.lidar_range_noise_std = float(lidar_range_noise_std)
        self.lidar_bearing_noise_std = float(lidar_bearing_noise_std)
        self.lidar_maximum_range = float(lidar_maximum_range)
        self.rng = np.random.default_rng(seed)

    def gps(self, state: VehicleState) -> GPSMeasurement:
        return GPSMeasurement(
            x=state.x + float(
                self.rng.normal(0.0, self.gps_position_noise_std)
            ),
            y=state.y + float(
                self.rng.normal(0.0, self.gps_position_noise_std)
            ),
        )

    def imu(self, state: VehicleState) -> IMUMeasurement:
        true_yaw_rate = (
            state.speed
            / self.wheelbase
            * math.tan(state.steering)
            if state.speed > 1e-6
            else 0.0
        )

        return IMUMeasurement(
            acceleration=(
                state.acceleration
                + self.imu_acceleration_bias
                + float(
                    self.rng.normal(
                        0.0,
                        self.imu_acceleration_noise_std,
                    )
                )
            ),
            yaw_rate=(
                true_yaw_rate
                + self.imu_yaw_rate_bias
                + float(
                    self.rng.normal(
                        0.0,
                        self.imu_yaw_rate_noise_std,
                    )
                )
            ),
        )

    def lidar(
        self,
        state: VehicleState,
        obstacles: list[CircularObstacle],
    ) -> list[LidarDetection]:
        detections: list[LidarDetection] = []

        for obstacle in obstacles:
            dx = obstacle.x - state.x
            dy = obstacle.y - state.y
            distance = math.hypot(dx, dy)

            if distance > self.lidar_maximum_range:
                continue

            bearing = self.wrap_angle(
                math.atan2(dy, dx) - state.yaw
            )

            measured_range = max(
                0.0,
                distance
                + float(
                    self.rng.normal(
                        0.0,
                        self.lidar_range_noise_std,
                    )
                ),
            )

            measured_bearing = self.wrap_angle(
                bearing
                + float(
                    self.rng.normal(
                        0.0,
                        self.lidar_bearing_noise_std,
                    )
                )
            )

            detections.append(
                LidarDetection(
                    range=measured_range,
                    bearing=measured_bearing,
                    radius=obstacle.radius,
                )
            )

        return detections

    @staticmethod
    def wrap_angle(angle: float) -> float:
        return (angle + math.pi) % (2.0 * math.pi) - math.pi
