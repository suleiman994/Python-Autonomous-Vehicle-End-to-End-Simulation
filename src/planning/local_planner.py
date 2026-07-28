"""Short-horizon local trajectory planner."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from src.perception.tracker import Track
from src.vehicle.bicycle_model import VehicleState


@dataclass
class LocalPlan:
    desired_speed: float
    desired_yaw_rate: float
    trajectory: np.ndarray
    minimum_clearance: float
    target_x: float
    target_y: float
    emergency_stop: bool


class LocalTrajectoryPlanner:
    def __init__(
        self,
        robot_radius: float = 0.8,
        safety_margin: float = 0.45,
        horizon: float = 2.2,
        prediction_dt: float = 0.20,
        maximum_speed: float = 5.5,
        maximum_yaw_rate: float = 0.75,
    ) -> None:
        self.robot_radius = float(robot_radius)
        self.safety_margin = float(safety_margin)
        self.horizon = float(horizon)
        self.prediction_dt = float(prediction_dt)
        self.maximum_speed = float(maximum_speed)
        self.maximum_yaw_rate = float(maximum_yaw_rate)

    def plan(
        self,
        estimated_state: VehicleState,
        global_path: np.ndarray,
        path_index: int,
        tracks: list[Track],
    ) -> tuple[LocalPlan, int]:
        nearest = self.nearest_index(
            global_path,
            estimated_state.x,
            estimated_state.y,
            path_index,
        )
        target_index = self.lookahead_index(
            global_path,
            nearest,
            5.0,
        )

        target_x = float(global_path[target_index, 0])
        target_y = float(global_path[target_index, 1])

        speed_values = np.linspace(
            max(0.0, estimated_state.speed - 1.5),
            min(self.maximum_speed, estimated_state.speed + 1.2),
            7,
        )
        speed_values = np.unique(
            np.concatenate(([0.0], speed_values))
        )

        yaw_values = np.linspace(
            -self.maximum_yaw_rate,
            self.maximum_yaw_rate,
            25,
        )

        candidates = []

        for speed in speed_values:
            for yaw_rate in yaw_values:
                trajectory = self.predict(
                    estimated_state,
                    float(speed),
                    float(yaw_rate),
                )

                clearance = self.minimum_clearance(
                    trajectory,
                    tracks,
                )

                if clearance <= 0.0:
                    continue

                endpoint = trajectory[-1]
                target_distance = math.hypot(
                    target_x - endpoint[0],
                    target_y - endpoint[1],
                )

                path_distance = self.distance_to_path(
                    global_path,
                    endpoint[0],
                    endpoint[1],
                    target_index,
                )

                stopping_distance = (
                    speed**2 / (2.0 * 4.5)
                )

                if clearance <= stopping_distance + 0.15:
                    continue

                heading_to_target = math.atan2(
                    target_y - endpoint[1],
                    target_x - endpoint[0],
                )

                heading_error = abs(
                    self.wrap_angle(
                        heading_to_target - endpoint[2]
                    )
                )

                score = (
                    -2.2 * target_distance
                    -1.1 * path_distance
                    -0.5 * heading_error
                    +1.0 * speed
                    +0.6 * min(clearance, 3.0)
                    -0.08 * abs(yaw_rate)
                )

                candidates.append(
                    (
                        score,
                        float(speed),
                        float(yaw_rate),
                        trajectory,
                        clearance,
                    )
                )

        if not candidates:
            stop = self.predict(
                estimated_state,
                0.0,
                0.0,
            )
            return (
                LocalPlan(
                    desired_speed=0.0,
                    desired_yaw_rate=0.0,
                    trajectory=stop,
                    minimum_clearance=0.0,
                    target_x=target_x,
                    target_y=target_y,
                    emergency_stop=True,
                ),
                nearest,
            )

        selected = max(candidates, key=lambda item: item[0])

        return (
            LocalPlan(
                desired_speed=selected[1],
                desired_yaw_rate=selected[2],
                trajectory=selected[3],
                minimum_clearance=selected[4],
                target_x=target_x,
                target_y=target_y,
                emergency_stop=False,
            ),
            nearest,
        )

    def predict(
        self,
        state: VehicleState,
        speed: float,
        yaw_rate: float,
    ) -> np.ndarray:
        steps = int(math.ceil(self.horizon / self.prediction_dt))
        x = state.x
        y = state.y
        yaw = state.yaw

        output = [[x, y, yaw, 0.0]]

        for step in range(1, steps + 1):
            yaw = self.wrap_angle(
                yaw + self.prediction_dt * yaw_rate
            )
            x += self.prediction_dt * speed * math.cos(yaw)
            y += self.prediction_dt * speed * math.sin(yaw)

            output.append(
                [
                    x,
                    y,
                    yaw,
                    step * self.prediction_dt,
                ]
            )

        return np.asarray(output, dtype=float)

    def minimum_clearance(
        self,
        trajectory: np.ndarray,
        tracks: list[Track],
    ) -> float:
        if not tracks:
            return float("inf")

        minimum = float("inf")

        for point in trajectory:
            future_time = float(point[3])

            for track in tracks:
                obstacle_x = track.x + track.vx * future_time
                obstacle_y = track.y + track.vy * future_time

                clearance = (
                    math.hypot(
                        point[0] - obstacle_x,
                        point[1] - obstacle_y,
                    )
                    - self.robot_radius
                    - track.radius
                    - self.safety_margin
                )

                minimum = min(minimum, clearance)

        return minimum

    @staticmethod
    def nearest_index(
        path: np.ndarray,
        x: float,
        y: float,
        previous_index: int,
    ) -> int:
        start = max(0, previous_index - 8)
        end = min(len(path), previous_index + 100)
        segment = path[start:end]
        distance = np.linalg.norm(
            segment - np.array([x, y], dtype=float),
            axis=1,
        )
        return start + int(np.argmin(distance))

    @staticmethod
    def lookahead_index(
        path: np.ndarray,
        start_index: int,
        lookahead_distance: float,
    ) -> int:
        index = start_index
        accumulated = 0.0

        while index < len(path) - 1 and accumulated < lookahead_distance:
            accumulated += float(
                np.linalg.norm(path[index + 1] - path[index])
            )
            index += 1

        return index

    @staticmethod
    def distance_to_path(
        path: np.ndarray,
        x: float,
        y: float,
        center_index: int,
    ) -> float:
        start = max(0, center_index - 35)
        end = min(len(path), center_index + 70)
        segment = path[start:end]
        distance = np.linalg.norm(
            segment - np.array([x, y], dtype=float),
            axis=1,
        )
        return float(distance.min())

    @staticmethod
    def wrap_angle(angle: float) -> float:
        return (angle + math.pi) % (2.0 * math.pi) - math.pi
