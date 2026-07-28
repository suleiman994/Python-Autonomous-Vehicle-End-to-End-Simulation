"""Low-level speed and yaw-rate tracking controller."""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass
class ControlCommand:
    steering_command: float
    acceleration_command: float
    speed_error: float


class MotionController:
    def __init__(
        self,
        wheelbase: float,
        dt: float,
        speed_kp: float = 1.15,
        speed_ki: float = 0.18,
        maximum_steering: float = math.radians(28.0),
    ) -> None:
        self.wheelbase = float(wheelbase)
        self.dt = float(dt)
        self.speed_kp = float(speed_kp)
        self.speed_ki = float(speed_ki)
        self.maximum_steering = abs(float(maximum_steering))
        self.integral = 0.0

    def compute(
        self,
        desired_speed: float,
        desired_yaw_rate: float,
        measured_speed: float,
    ) -> ControlCommand:
        speed_error = desired_speed - measured_speed

        proposed_integral = self.integral + self.dt * speed_error
        proposed_integral = min(6.0, max(-6.0, proposed_integral))

        acceleration = (
            self.speed_kp * speed_error
            + self.speed_ki * proposed_integral
        )

        acceleration = min(2.0, max(-5.0, acceleration))

        if not (
            (acceleration >= 2.0 and speed_error > 0.0)
            or
            (acceleration <= -5.0 and speed_error < 0.0)
        ):
            self.integral = proposed_integral

        effective_speed = max(0.5, measured_speed)
        steering = math.atan(
            self.wheelbase
            * desired_yaw_rate
            / effective_speed
        )

        steering = min(
            self.maximum_steering,
            max(-self.maximum_steering, steering),
        )

        return ControlCommand(
            steering_command=steering,
            acceleration_command=acceleration,
            speed_error=speed_error,
        )
