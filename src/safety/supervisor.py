"""Independent emergency-braking safety supervisor."""

from __future__ import annotations

from dataclasses import dataclass
import math

from src.perception.tracker import Track
from src.vehicle.bicycle_model import VehicleState


@dataclass
class SafetyDecision:
    acceleration_command: float
    active: bool
    nearest_clearance: float


class SafetySupervisor:
    def __init__(
        self,
        robot_radius: float = 0.8,
        activation_clearance: float = 0.55,
        emergency_braking: float = -5.5,
    ) -> None:
        self.robot_radius = float(robot_radius)
        self.activation_clearance = float(activation_clearance)
        self.emergency_braking = float(emergency_braking)

    def supervise(
        self,
        state: VehicleState,
        tracks: list[Track],
        nominal_acceleration: float,
    ) -> SafetyDecision:
        if not tracks:
            return SafetyDecision(
                acceleration_command=nominal_acceleration,
                active=False,
                nearest_clearance=float("inf"),
            )

        nearest = min(
            (
                math.hypot(state.x - track.x, state.y - track.y)
                - self.robot_radius
                - track.radius
                for track in tracks
            ),
            default=float("inf"),
        )

        active = nearest <= self.activation_clearance

        return SafetyDecision(
            acceleration_command=(
                self.emergency_braking
                if active
                else nominal_acceleration
            ),
            active=active,
            nearest_clearance=nearest,
        )
