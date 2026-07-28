"""Actuated kinematic bicycle model."""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass
class VehicleState:
    x: float
    y: float
    yaw: float
    speed: float
    steering: float
    acceleration: float


class BicycleVehicle:
    def __init__(
        self,
        wheelbase: float,
        dt: float,
        maximum_speed: float = 7.0,
        maximum_steering: float = math.radians(30.0),
        maximum_acceleration: float = 2.0,
        maximum_braking: float = 5.5,
        steering_time_constant: float = 0.22,
        acceleration_time_constant: float = 0.28,
    ) -> None:
        self.wheelbase = float(wheelbase)
        self.dt = float(dt)
        self.maximum_speed = float(maximum_speed)
        self.maximum_steering = abs(float(maximum_steering))
        self.maximum_acceleration = float(maximum_acceleration)
        self.maximum_braking = abs(float(maximum_braking))
        self.steering_time_constant = float(steering_time_constant)
        self.acceleration_time_constant = float(acceleration_time_constant)

    def step(
        self,
        state: VehicleState,
        steering_command: float,
        acceleration_command: float,
    ) -> VehicleState:
        steering_command = min(
            self.maximum_steering,
            max(-self.maximum_steering, float(steering_command)),
        )
        acceleration_command = min(
            self.maximum_acceleration,
            max(-self.maximum_braking, float(acceleration_command)),
        )

        steering_rate = (
            steering_command - state.steering
        ) / self.steering_time_constant

        acceleration_rate = (
            acceleration_command - state.acceleration
        ) / self.acceleration_time_constant

        steering = state.steering + self.dt * steering_rate
        acceleration = state.acceleration + self.dt * acceleration_rate

        steering = min(
            self.maximum_steering,
            max(-self.maximum_steering, steering),
        )
        acceleration = min(
            self.maximum_acceleration,
            max(-self.maximum_braking, acceleration),
        )

        speed = max(
            0.0,
            min(
                self.maximum_speed,
                state.speed + self.dt * acceleration,
            ),
        )

        yaw_rate = (
            speed / self.wheelbase * math.tan(steering)
            if speed > 1e-6
            else 0.0
        )

        yaw = self.wrap_angle(
            state.yaw + self.dt * yaw_rate
        )

        x = state.x + self.dt * speed * math.cos(yaw)
        y = state.y + self.dt * speed * math.sin(yaw)

        return VehicleState(
            x=x,
            y=y,
            yaw=yaw,
            speed=speed,
            steering=steering,
            acceleration=acceleration,
        )

    @staticmethod
    def wrap_angle(angle: float) -> float:
        return (angle + math.pi) % (2.0 * math.pi) - math.pi
