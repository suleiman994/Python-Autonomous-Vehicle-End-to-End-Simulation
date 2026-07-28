"""Static and dynamic circular obstacles."""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass
class CircularObstacle:
    x: float
    y: float
    radius: float
    vx: float = 0.0
    vy: float = 0.0
    label: str = "obstacle"

    @property
    def is_dynamic(self) -> bool:
        return abs(self.vx) > 1e-9 or abs(self.vy) > 1e-9

    def step(self, dt: float) -> None:
        self.x += self.vx * dt
        self.y += self.vy * dt

    def predicted_position(self, future_time: float) -> tuple[float, float]:
        return (
            self.x + self.vx * future_time,
            self.y + self.vy * future_time,
        )

    def distance_to(self, x: float, y: float) -> float:
        return math.hypot(self.x - x, self.y - y)


def create_world() -> list[CircularObstacle]:
    return [
        CircularObstacle(
            x=14.0,
            y=2.2,
            radius=1.25,
            label="static_A",
        ),
        CircularObstacle(
            x=28.5,
            y=-2.6,
            radius=1.35,
            label="static_B",
        ),
        CircularObstacle(
            x=43.0,
            y=2.4,
            radius=1.20,
            label="static_C",
        ),
        CircularObstacle(
            x=22.0,
            y=-7.0,
            radius=0.75,
            vx=0.0,
            vy=0.65,
            label="dynamic_A",
        ),
        CircularObstacle(
            x=37.0,
            y=7.0,
            radius=0.70,
            vx=0.0,
            vy=-0.60,
            label="dynamic_B",
        ),
    ]
