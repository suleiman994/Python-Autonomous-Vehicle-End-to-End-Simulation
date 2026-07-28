"""End-to-end autonomous-driving integration experiment."""

from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Circle, Polygon
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.control.controller import MotionController
from src.environment.world import CircularObstacle, create_world
from src.localization.ekf import EKFState, VehicleEKF
from src.perception.tracker import DetectionGlobal, ObjectTracker
from src.planning.global_planner import (
    astar,
    build_static_map,
    smooth_path,
    world_path,
)
from src.planning.local_planner import LocalPlan, LocalTrajectoryPlanner
from src.safety.supervisor import SafetySupervisor
from src.sensors.sensor_suite import SensorSuite
from src.vehicle.bicycle_model import BicycleVehicle, VehicleState


DT = 0.05
TOTAL_TIME = 34.0
WHEELBASE = 2.8
ROBOT_RADIUS = 0.8
GOAL = (55.0, 0.0)
GOAL_TOLERANCE = 1.2


def clone_obstacles(
    obstacles: list[CircularObstacle],
) -> list[CircularObstacle]:
    return [
        CircularObstacle(
            x=obstacle.x,
            y=obstacle.y,
            radius=obstacle.radius,
            vx=obstacle.vx,
            vy=obstacle.vy,
            label=obstacle.label,
        )
        for obstacle in obstacles
    ]


def transform_detections(
    detections,
    estimated_state: EKFState,
) -> list[DetectionGlobal]:
    output = []

    for detection in detections:
        global_angle = estimated_state.yaw + detection.bearing
        x = estimated_state.x + detection.range * math.cos(global_angle)
        y = estimated_state.y + detection.range * math.sin(global_angle)

        output.append(
            DetectionGlobal(
                x=x,
                y=y,
                radius=detection.radius,
            )
        )

    return output


def goal_reached(state: VehicleState) -> bool:
    return math.hypot(state.x - GOAL[0], state.y - GOAL[1]) <= GOAL_TOLERANCE


def true_clearance(
    state: VehicleState,
    obstacles: list[CircularObstacle],
) -> float:
    return min(
        (
            math.hypot(state.x - obstacle.x, state.y - obstacle.y)
            - ROBOT_RADIUS
            - obstacle.radius
            for obstacle in obstacles
        ),
        default=float("inf"),
    )


def vehicle_polygon(state: VehicleState) -> np.ndarray:
    length = 4.2
    width = 1.8

    local = np.array(
        [
            [length / 2.0, width / 2.0],
            [length / 2.0, -width / 2.0],
            [-length / 2.0, -width / 2.0],
            [-length / 2.0, width / 2.0],
        ]
    )

    rotation = np.array(
        [
            [math.cos(state.yaw), -math.sin(state.yaw)],
            [math.sin(state.yaw), math.cos(state.yaw)],
        ]
    )

    return local @ rotation.T + np.array([state.x, state.y])


def run_simulation() -> dict:
    obstacles = create_world()

    grid = build_static_map(
        obstacles,
        robot_radius=ROBOT_RADIUS,
        safety_margin=0.45,
    )

    raw_path = astar(
        grid,
        start_world=(1.0, 0.0),
        goal_world=GOAL,
    )
    smoothed = smooth_path(grid, raw_path)
    global_path = world_path(grid, smoothed)

    vehicle_model = BicycleVehicle(
        wheelbase=WHEELBASE,
        dt=DT,
    )
    sensors = SensorSuite(
        wheelbase=WHEELBASE,
    )
    ekf = VehicleEKF(
        initial_state=EKFState(
            x=1.0,
            y=0.0,
            yaw=0.0,
            speed=0.0,
        ),
        dt=DT,
    )
    tracker = ObjectTracker(
        dt=0.20,
    )
    local_planner = LocalTrajectoryPlanner(
        robot_radius=ROBOT_RADIUS,
    )
    controller = MotionController(
        wheelbase=WHEELBASE,
        dt=DT,
    )
    safety = SafetySupervisor(
        robot_radius=ROBOT_RADIUS,
    )

    state = VehicleState(
        x=1.0,
        y=0.0,
        yaw=0.0,
        speed=0.0,
        steering=0.0,
        acceleration=0.0,
    )

    times = np.arange(0.0, TOTAL_TIME + DT, DT)
    path_index = 0
    latest_tracks = []
    latest_plan = LocalPlan(
        desired_speed=0.0,
        desired_yaw_rate=0.0,
        trajectory=np.asarray([[state.x, state.y, state.yaw, 0.0]]),
        minimum_clearance=float("inf"),
        target_x=float(global_path[0, 0]),
        target_y=float(global_path[0, 1]),
        emergency_stop=False,
    )

    rows = []
    truth_history = []
    estimate_history = []
    obstacle_history = []
    track_history = []
    plan_history = []
    collision = False
    reached_goal = False

    for index, time in enumerate(times):
        imu = sensors.imu(state)
        estimate = ekf.predict(imu)

        gps_available = index % int(round(0.50 / DT)) == 0
        if gps_available:
            estimate = ekf.update_gps(sensors.gps(state))

        lidar_available = index % int(round(0.20 / DT)) == 0
        if lidar_available:
            detections = sensors.lidar(state, obstacles)
            global_detections = transform_detections(detections, estimate)
            latest_tracks = tracker.update(global_detections)

        estimated_vehicle_state = VehicleState(
            x=estimate.x,
            y=estimate.y,
            yaw=estimate.yaw,
            speed=estimate.speed,
            steering=state.steering,
            acceleration=state.acceleration,
        )

        latest_plan, nearest_index = local_planner.plan(
            estimated_state=estimated_vehicle_state,
            global_path=global_path,
            path_index=path_index,
            tracks=latest_tracks,
        )
        path_index = max(path_index, nearest_index)

        nominal = controller.compute(
            desired_speed=latest_plan.desired_speed,
            desired_yaw_rate=latest_plan.desired_yaw_rate,
            measured_speed=estimate.speed,
        )

        safety_decision = safety.supervise(
            state=estimated_vehicle_state,
            tracks=latest_tracks,
            nominal_acceleration=nominal.acceleration_command,
        )

        clearance = true_clearance(state, obstacles)
        current_collision = clearance <= 0.0
        current_goal = goal_reached(state)

        truth_history.append(state)
        estimate_history.append(estimate)
        obstacle_history.append(clone_obstacles(obstacles))
        track_history.append(
            [
                {
                    "track_id": track.track_id,
                    "x": track.x,
                    "y": track.y,
                    "vx": track.vx,
                    "vy": track.vy,
                    "radius": track.radius,
                    "misses": track.misses,
                }
                for track in latest_tracks
            ]
        )
        plan_history.append(latest_plan.trajectory.copy())

        rows.append(
            {
                "time": float(time),
                "true_x": state.x,
                "true_y": state.y,
                "true_yaw": state.yaw,
                "true_speed": state.speed,
                "estimated_x": estimate.x,
                "estimated_y": estimate.y,
                "estimated_yaw": estimate.yaw,
                "estimated_speed": estimate.speed,
                "local_desired_speed": latest_plan.desired_speed,
                "local_desired_yaw_rate": latest_plan.desired_yaw_rate,
                "steering_command": nominal.steering_command,
                "acceleration_command": safety_decision.acceleration_command,
                "safety_active": safety_decision.active,
                "emergency_stop": latest_plan.emergency_stop,
                "true_clearance": clearance,
                "estimated_track_count": len(latest_tracks),
                "path_index": path_index,
                "gps_available": gps_available,
                "lidar_available": lidar_available,
                "collision": current_collision,
                "goal_reached": current_goal,
            }
        )

        if current_collision:
            collision = True
            break

        if current_goal:
            reached_goal = True
            break

        state = vehicle_model.step(
            state=state,
            steering_command=nominal.steering_command,
            acceleration_command=safety_decision.acceleration_command,
        )

        for obstacle in obstacles:
            obstacle.step(DT)

    return {
        "rows": rows,
        "truth": truth_history,
        "estimate": estimate_history,
        "obstacles": obstacle_history,
        "tracks": track_history,
        "plans": plan_history,
        "global_path": global_path,
        "collision": collision,
        "goal_reached": reached_goal,
    }


def array(data: dict, key: str) -> np.ndarray:
    return np.array(
        [row[key] for row in data["rows"]],
        dtype=float,
    )


def save_csv(data: dict) -> None:
    output = (
        PROJECT_ROOT
        / "results"
        / "metrics"
        / "end_to_end_log.csv"
    )

    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "time_s",
                "true_x_m",
                "true_y_m",
                "true_yaw_rad",
                "true_speed_mps",
                "estimated_x_m",
                "estimated_y_m",
                "estimated_yaw_rad",
                "estimated_speed_mps",
                "local_desired_speed_mps",
                "local_desired_yaw_rate_radps",
                "steering_command_rad",
                "acceleration_command_mps2",
                "safety_active",
                "local_emergency_stop",
                "true_clearance_m",
                "estimated_track_count",
                "global_path_index",
                "gps_available",
                "lidar_available",
                "collision",
                "goal_reached",
            ]
        )

        for row in data["rows"]:
            writer.writerow(
                [
                    f"{row['time']:.6f}",
                    f"{row['true_x']:.6f}",
                    f"{row['true_y']:.6f}",
                    f"{row['true_yaw']:.6f}",
                    f"{row['true_speed']:.6f}",
                    f"{row['estimated_x']:.6f}",
                    f"{row['estimated_y']:.6f}",
                    f"{row['estimated_yaw']:.6f}",
                    f"{row['estimated_speed']:.6f}",
                    f"{row['local_desired_speed']:.6f}",
                    f"{row['local_desired_yaw_rate']:.6f}",
                    f"{row['steering_command']:.6f}",
                    f"{row['acceleration_command']:.6f}",
                    int(row["safety_active"]),
                    int(row["emergency_stop"]),
                    f"{row['true_clearance']:.6f}",
                    row["estimated_track_count"],
                    row["path_index"],
                    int(row["gps_available"]),
                    int(row["lidar_available"]),
                    int(row["collision"]),
                    int(row["goal_reached"]),
                ]
            )

    localization_error = np.hypot(
        array(data, "estimated_x") - array(data, "true_x"),
        array(data, "estimated_y") - array(data, "true_y"),
    )

    summary = (
        PROJECT_ROOT
        / "results"
        / "metrics"
        / "summary_metrics.csv"
    )

    with summary.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "goal_reached",
                "collision",
                "completion_time_s",
                "localization_rmse_m",
                "minimum_true_clearance_m",
                "mean_speed_mps",
                "maximum_track_count",
                "safety_intervention_count",
                "local_emergency_stop_count",
            ]
        )
        writer.writerow(
            [
                int(data["goal_reached"]),
                int(data["collision"]),
                f"{data['rows'][-1]['time']:.6f}",
                f"{math.sqrt(float(np.mean(localization_error**2))):.6f}",
                f"{float(np.min(array(data, 'true_clearance'))):.6f}",
                f"{float(np.mean(array(data, 'true_speed'))):.6f}",
                int(np.max(array(data, "estimated_track_count"))),
                int(np.sum(array(data, "safety_active"))),
                int(np.sum(array(data, "emergency_stop"))),
            ]
        )

    path_file = (
        PROJECT_ROOT
        / "results"
        / "metrics"
        / "global_path.csv"
    )

    with path_file.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["index", "x_m", "y_m"])
        for index, point in enumerate(data["global_path"]):
            writer.writerow(
                [
                    index,
                    f"{point[0]:.6f}",
                    f"{point[1]:.6f}",
                ]
            )


def draw_obstacles(ax, obstacles) -> None:
    for obstacle in obstacles:
        ax.add_patch(
            Circle(
                (obstacle.x, obstacle.y),
                obstacle.radius,
                fill=False,
                linewidth=1.8,
                linestyle="--" if obstacle.is_dynamic else "-",
            )
        )
        ax.text(
            obstacle.x,
            obstacle.y + obstacle.radius + 0.25,
            obstacle.label,
            ha="center",
            fontsize=7,
        )


def save_trajectory(data: dict) -> None:
    fig, ax = plt.subplots(figsize=(12, 7))

    ax.plot(
        data["global_path"][:, 0],
        data["global_path"][:, 1],
        linestyle="--",
        linewidth=2,
        label="Global A-star path",
    )

    ax.plot(
        array(data, "true_x"),
        array(data, "true_y"),
        linewidth=2.4,
        label="Executed vehicle path",
    )

    ax.plot(
        array(data, "estimated_x"),
        array(data, "estimated_y"),
        linewidth=1.5,
        label="EKF estimated path",
    )

    draw_obstacles(ax, data["obstacles"][0])

    for initial in data["obstacles"][0]:
        if not initial.is_dynamic:
            continue
        final = next(
            obstacle
            for obstacle in data["obstacles"][-1]
            if obstacle.label == initial.label
        )
        ax.arrow(
            initial.x,
            initial.y,
            final.x - initial.x,
            final.y - initial.y,
            width=0.04,
            length_includes_head=True,
        )

    ax.scatter([1.0], [0.0], s=90, label="Start")
    ax.scatter([GOAL[0]], [GOAL[1]], marker="*", s=160, label="Goal")

    ax.set_title("End-to-End Autonomous-Driving Trajectory")
    ax.set_xlabel("Global x position [m]")
    ax.set_ylabel("Global y position [m]")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(
        PROJECT_ROOT
        / "results"
        / "figures"
        / "01_end_to_end_trajectory.png",
        dpi=190,
    )
    plt.close(fig)


def save_localization_error(data: dict) -> None:
    error = np.hypot(
        array(data, "estimated_x") - array(data, "true_x"),
        array(data, "estimated_y") - array(data, "true_y"),
    )

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(array(data, "time"), error, linewidth=2)
    ax.set_title("EKF Localization Position Error")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Position error [m]")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(
        PROJECT_ROOT
        / "results"
        / "figures"
        / "02_localization_error.png",
        dpi=190,
    )
    plt.close(fig)


def save_motion_commands(data: dict) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(
        array(data, "time"),
        array(data, "local_desired_speed"),
        linewidth=2,
        label="Local-planner desired speed",
    )
    ax.plot(
        array(data, "time"),
        array(data, "true_speed"),
        linewidth=1.7,
        label="Actual speed",
    )
    ax.set_title("Local Planning and Longitudinal Control")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Speed [m/s]")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(
        PROJECT_ROOT
        / "results"
        / "figures"
        / "03_speed_control.png",
        dpi=190,
    )
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(
        array(data, "time"),
        np.degrees(array(data, "steering_command")),
        linewidth=2,
        label="Steering command",
    )
    ax.plot(
        array(data, "time"),
        array(data, "acceleration_command"),
        linewidth=1.7,
        label="Acceleration command",
    )
    ax.set_title("Low-Level Control Commands")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Command value")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(
        PROJECT_ROOT
        / "results"
        / "figures"
        / "04_control_commands.png",
        dpi=190,
    )
    plt.close(fig)


def save_clearance(data: dict) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(
        array(data, "time"),
        array(data, "true_clearance"),
        linewidth=2,
        label="True obstacle clearance",
    )
    ax.axhline(0.0, linestyle="--", linewidth=1.2, label="Collision boundary")
    ax.axhline(0.45, linestyle=":", linewidth=1.2, label="Planning margin")
    ax.set_title("Obstacle Clearance and Safety")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Surface clearance [m]")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(
        PROJECT_ROOT
        / "results"
        / "figures"
        / "05_clearance_history.png",
        dpi=190,
    )
    plt.close(fig)


def save_sensor_activity(data: dict) -> None:
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.step(
        array(data, "time"),
        array(data, "gps_available"),
        where="post",
        linewidth=1.6,
        label="GPS update",
    )
    ax.step(
        array(data, "time"),
        array(data, "lidar_available"),
        where="post",
        linewidth=1.6,
        label="LiDAR update",
    )
    ax.plot(
        array(data, "time"),
        array(data, "estimated_track_count"),
        linewidth=2,
        label="Active object tracks",
    )
    ax.set_title("Multi-Rate Sensor and Perception Activity")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("State or count")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(
        PROJECT_ROOT
        / "results"
        / "figures"
        / "06_sensor_and_tracking_activity.png",
        dpi=190,
    )
    plt.close(fig)


def save_animation(data: dict) -> None:
    fig, ax = plt.subplots(figsize=(11, 7))
    frame_step = 4
    frames = range(0, len(data["truth"]), frame_step)

    def update(index: int):
        ax.clear()

        state = data["truth"][index]
        estimate = data["estimate"][index]
        plan = data["plans"][index]

        ax.plot(
            data["global_path"][:, 0],
            data["global_path"][:, 1],
            linestyle="--",
            linewidth=1.6,
            label="Global path",
        )

        ax.plot(
            array(data, "true_x")[: index + 1],
            array(data, "true_y")[: index + 1],
            linewidth=2.2,
            label="Executed path",
        )

        ax.plot(
            plan[:, 0],
            plan[:, 1],
            linewidth=2.5,
            label="Selected local trajectory",
        )

        draw_obstacles(ax, data["obstacles"][index])

        for track in data["tracks"][index]:
            ax.scatter([track["x"]], [track["y"]], s=45)
            ax.arrow(
                track["x"],
                track["y"],
                track["vx"],
                track["vy"],
                width=0.015,
                length_includes_head=True,
            )
            ax.text(
                track["x"],
                track["y"] + 0.45,
                f"ID {track['track_id']}",
                ha="center",
                fontsize=7,
            )

        ax.add_patch(
            Polygon(
                vehicle_polygon(state),
                closed=True,
                fill=False,
                linewidth=2.4,
            )
        )

        ax.scatter(
            [estimate.x],
            [estimate.y],
            marker="x",
            s=80,
            label="EKF estimate",
        )

        row = data["rows"][index]

        ax.text(
            0.02,
            0.98,
            (
                f"t = {row['time']:.1f} s\n"
                f"speed = {row['true_speed']:.2f} m/s\n"
                f"tracks = {row['estimated_track_count']}\n"
                f"clearance = {row['true_clearance']:.2f} m\n"
                f"local stop = {row['emergency_stop']}\n"
                f"safety brake = {row['safety_active']}"
            ),
            transform=ax.transAxes,
            va="top",
            bbox={"boxstyle": "round", "alpha": 0.88},
        )

        ax.set_xlim(max(-2.0, state.x - 10.0), state.x + 22.0)
        ax.set_ylim(state.y - 11.0, state.y + 11.0)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title("End-to-End Autonomous-Driving Pipeline")
        ax.set_xlabel("Global x position [m]")
        ax.set_ylabel("Global y position [m]")
        ax.grid(True, alpha=0.25)
        ax.legend(loc="lower right", fontsize=7)

        return []

    animation = FuncAnimation(
        fig,
        update,
        frames=frames,
        interval=DT * frame_step * 1000,
        blit=False,
    )

    animation.save(
        PROJECT_ROOT
        / "results"
        / "animations"
        / "end_to_end_autonomous_driving.gif",
        writer=PillowWriter(fps=10),
    )
    plt.close(fig)


def print_summary(data: dict) -> None:
    localization_error = np.hypot(
        array(data, "estimated_x") - array(data, "true_x"),
        array(data, "estimated_y") - array(data, "true_y"),
    )

    print("End-to-end autonomous-driving experiment completed successfully.")
    print(f"Goal reached: {data['goal_reached']}")
    print(f"Collision: {data['collision']}")
    print(f"Completion time: {data['rows'][-1]['time']:.2f} s")
    print(
        "Localization RMSE: "
        f"{math.sqrt(float(np.mean(localization_error**2))):.3f} m"
    )
    print(
        "Minimum true clearance: "
        f"{float(np.min(array(data, 'true_clearance'))):.3f} m"
    )
    print("Results saved under results/.")


def main() -> None:
    data = run_simulation()

    save_csv(data)
    save_trajectory(data)
    save_localization_error(data)
    save_motion_commands(data)
    save_clearance(data)
    save_sensor_activity(data)
    save_animation(data)
    print_summary(data)


if __name__ == "__main__":
    main()
