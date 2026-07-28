<div align="center">

# End-to-End Autonomous-Driving Simulation

### Sensors · EKF Localization · Object Tracking · A-star Global Planning · Local Trajectory Planning · Closed-Loop Control · Safety Supervision

**A standalone educational Python project that integrates the complete autonomous-driving pipeline**

</div>

---

## README Formatting

All equations use plain-text code blocks.

No LaTeX dollar delimiters are used.

---

## Project Overview

This project combines the previous project stages into one closed-loop autonomous-driving scenario.

The integrated pipeline is:

```mermaid
flowchart LR
    A[True Vehicle and World] --> B[GPS IMU and LiDAR]
    B --> C[EKF Localization]
    B --> D[Object Detection]
    C --> E[Global Coordinate Transformation]
    D --> E
    E --> F[Multi-Object Tracking]
    G[Static Map] --> H[A-star Global Planner]
    H --> I[Global Path]
    C --> J[Local Trajectory Planner]
    F --> J
    I --> J
    J --> K[Desired Speed and Yaw Rate]
    K --> L[Low-Level Controller]
    L --> M[Steering and Acceleration]
    F --> N[Safety Supervisor]
    M --> N
    N --> A
```

The vehicle must:

- Localize itself from GPS and IMU
- Detect nearby obstacles with a LiDAR-like sensor
- Transform detections into the global frame
- Maintain persistent obstacle tracks
- Follow an A-star global route
- Avoid static and moving obstacles locally
- Convert motion targets into steering and acceleration
- Apply emergency braking when necessary
- Reach the goal without collision

---

## Table of Contents

1. [What End-to-End Integration Means](#1-what-end-to-end-integration-means)
2. [Complete System Architecture](#2-complete-system-architecture)
3. [Simulation Scenario](#3-simulation-scenario)
4. [Vehicle Model](#4-vehicle-model)
5. [Multi-Rate Sensors](#5-multi-rate-sensors)
6. [GPS-IMU EKF Localization](#6-gps-imu-ekf-localization)
7. [LiDAR Object Detections](#7-lidar-object-detections)
8. [Global Coordinate Transformation](#8-global-coordinate-transformation)
9. [Object Tracking](#9-object-tracking)
10. [A-star Global Planning](#10-a-star-global-planning)
11. [Local Trajectory Planning](#11-local-trajectory-planning)
12. [Dynamic Obstacle Prediction](#12-dynamic-obstacle-prediction)
13. [Low-Level Control](#13-low-level-control)
14. [Safety Supervisor](#14-safety-supervisor)
15. [System Timing](#15-system-timing)
16. [How One End-to-End Cycle Works](#16-how-one-end-to-end-cycle-works)
17. [Simulation Results](#17-simulation-results)
18. [Code Structure](#18-code-structure)
19. [CSV Outputs](#19-csv-outputs)
20. [Installation and Run](#20-installation-and-run)
21. [What Is Simplified](#21-what-is-simplified)
22. [Main Learning Outcomes](#22-main-learning-outcomes)
23. [Questions and Short Answers](#23-questions-and-short-answers)
24. [Portfolio Roadmap](#24-portfolio-roadmap)

---

# 1. What End-to-End Integration Means

End-to-end integration means that the output of one subsystem becomes the input of the next subsystem.

Example:

```text
GPS and IMU
    ↓
estimated vehicle state
    ↓
planning
    ↓
desired vehicle motion
    ↓
control
    ↓
new physical vehicle state
```

The full loop repeats while the vehicle moves.

---

# 2. Complete System Architecture

The project contains seven main layers:

```text
1. Vehicle and world simulation
2. Sensors
3. Localization
4. Perception and tracking
5. Global and local planning
6. Low-level control
7. Independent safety supervision
```

No layer is isolated.

A localization error changes obstacle positions.

Obstacle positions affect planning.

Planning changes control commands.

Control commands change the next sensor measurements.

---

# 3. Simulation Scenario

The vehicle starts near:

```text
start = (1.0 m, 0.0 m)
```

The goal is:

```text
goal = (55.0 m, 0.0 m)
```

The environment contains:

```text
three static circular obstacles
two moving crossing obstacles
```

The global planner knows only the static obstacles.

The local planner uses tracked nearby obstacles, including moving objects.

---

# 4. Vehicle Model

The vehicle uses an actuated kinematic bicycle model.

The approximate yaw rate is:

```text
yaw_rate =
    speed / wheelbase
    * tan(actual_steering)
```

The heading update is:

```text
yaw_next =
    yaw + sample_time * yaw_rate
```

The position update is:

```text
x_next =
    x + sample_time * speed * cos(yaw_next)
```

```text
y_next =
    y + sample_time * speed * sin(yaw_next)
```

Steering and acceleration include actuator lag.

---

# 5. Multi-Rate Sensors

The simulation runs at:

```text
simulation_rate = 20 Hz
```

The sensor rates are:

```text
IMU rate = 20 Hz
GPS rate = 2 Hz
LiDAR rate = 5 Hz
```

The IMU provides:

```text
longitudinal acceleration
yaw rate
```

GPS provides:

```text
global x position
global y position
```

The LiDAR-like sensor provides:

```text
range
bearing
estimated object radius
```

---

# 6. GPS-IMU EKF Localization

The EKF state is:

```text
state = [x, y, yaw, speed]
```

IMU prediction:

```text
x_next =
    x + sample_time * speed * cos(yaw)
```

```text
y_next =
    y + sample_time * speed * sin(yaw)
```

```text
yaw_next =
    yaw + sample_time * measured_yaw_rate
```

```text
speed_next =
    speed + sample_time * measured_acceleration
```

GPS correction updates x and y.

The controller and planner use the estimated state, not perfect ground truth.

---

# 7. LiDAR Object Detections

For each visible obstacle, the LiDAR-like sensor returns:

```text
measured_range
measured_bearing
object_radius
```

Noise is added to range and bearing.

The sensor has a limited maximum range.

Objects outside the range do not appear in the current detection set.

---

# 8. Global Coordinate Transformation

LiDAR measurements begin in the vehicle frame.

The global detection direction is:

```text
global_angle =
    estimated_vehicle_yaw + measured_bearing
```

The estimated global obstacle position is:

```text
obstacle_x =
    estimated_vehicle_x
    + measured_range * cos(global_angle)
```

```text
obstacle_y =
    estimated_vehicle_y
    + measured_range * sin(global_angle)
```

Localization quality therefore directly affects perceived obstacle positions.

---

# 9. Object Tracking

The tracker predicts each previous track:

```text
predicted_x =
    previous_x + sample_time * velocity_x
```

```text
predicted_y =
    previous_y + sample_time * velocity_y
```

It associates new detections using nearest-neighbor distance.

Matched detections correct position and velocity with an alpha-beta update.

Each track stores:

```text
track ID
position
velocity
radius
age
hit count
miss count
```

The local planner uses the track states.

---

# 10. A-star Global Planning

The static environment is converted into an occupancy grid.

Static obstacles are inflated by:

```text
vehicle radius + safety margin
```

A-star finds a collision-free route from start to goal.

Its search priority is:

```text
priority =
    known cost from start
    + estimated distance to goal
```

The grid path is then smoothed using line-of-sight checks.

The global path is calculated once before vehicle execution.

---

# 11. Local Trajectory Planning

The local planner repeatedly samples:

```text
candidate speed
candidate yaw rate
```

Each pair creates a short predicted trajectory.

Candidates are evaluated using:

```text
distance to the local path target
distance from the global path
heading error
forward speed
predicted obstacle clearance
turning effort
stopping distance
```

The highest-scoring admissible trajectory is selected.

---

# 12. Dynamic Obstacle Prediction

A tracked object is predicted using:

```text
future_x =
    current_x + velocity_x * future_time
```

```text
future_y =
    current_y + velocity_y * future_time
```

The local trajectory and tracked object are compared at the same future times.

This allows the vehicle to react before a moving obstacle reaches the route.

---

# 13. Low-Level Control

The local planner outputs:

```text
desired speed
desired yaw rate
```

The speed controller calculates acceleration from speed error:

```text
speed_error =
    desired_speed - estimated_speed
```

The yaw-rate target is converted into steering:

```text
steering_command =
    atan(
        wheelbase
        * desired_yaw_rate
        / effective_speed
    )
```

The commands pass through the vehicle actuator dynamics.

---

# 14. Safety Supervisor

The safety supervisor is separate from the local planner.

It calculates the nearest tracked-object clearance.

When clearance becomes too small:

```text
final_acceleration_command =
    emergency_braking
```

Otherwise:

```text
final_acceleration_command =
    nominal_controller_command
```

The safety supervisor has higher priority than normal control.

---

# 15. System Timing

The simulation sample time is:

```text
sample_time = 0.05 s
```

At every sample:

```text
IMU prediction
local planning
control
vehicle update
```

At every 0.20 seconds:

```text
LiDAR detection
object-tracker update
```

At every 0.50 seconds:

```text
GPS correction
```

This is a multi-rate closed-loop system.

---

# 16. How One End-to-End Cycle Works

```text
1. Read the current true vehicle and world states
2. Generate the current IMU measurement
3. Run the EKF prediction
4. Generate GPS when its sample time arrives
5. Correct the EKF state with GPS
6. Generate LiDAR detections when available
7. Transform detections with the estimated ego pose
8. Predict and update object tracks
9. Find progress on the global A-star path
10. Sample local speed and yaw-rate candidates
11. Predict vehicle and obstacle motion
12. Reject predicted collisions
13. Reject trajectories with insufficient stopping distance
14. Select the highest-scoring local trajectory
15. Convert desired speed and yaw rate to actuator commands
16. Apply the safety supervisor
17. Move the physical vehicle
18. Move dynamic obstacles
19. Repeat from the new state
```

---

# 17. Simulation Results

## Complete End-to-End Trajectory

<p align="center">
  <img src="./results/figures/01_end_to_end_trajectory.png" alt="Complete end-to-end autonomous-driving trajectory" width="930">
</p>

---

## Localization Error

<p align="center">
  <img src="./results/figures/02_localization_error.png" alt="EKF localization position error" width="900">
</p>

---

## Speed Planning and Control

<p align="center">
  <img src="./results/figures/03_speed_control.png" alt="Local-planner desired speed and actual vehicle speed" width="900">
</p>

---

## Low-Level Commands

<p align="center">
  <img src="./results/figures/04_control_commands.png" alt="Steering and acceleration commands" width="900">
</p>

---

## Obstacle Clearance

<p align="center">
  <img src="./results/figures/05_clearance_history.png" alt="True obstacle clearance and safety margins" width="900">
</p>

---

## Sensor and Tracking Activity

<p align="center">
  <img src="./results/figures/06_sensor_and_tracking_activity.png" alt="Multi-rate sensors and object tracking activity" width="900">
</p>

---

## End-to-End Animation

<p align="center">
  <img src="./results/animations/end_to_end_autonomous_driving.gif" alt="Animated complete autonomous-driving pipeline" width="930">
</p>

---

# 18. Code Structure

```text
python-end-to-end-autonomous-driving-simulation/
│
├── README.md
├── requirements.txt
├── run.py
│
├── src/
│   ├── vehicle/
│   │   └── bicycle_model.py
│   ├── environment/
│   │   └── world.py
│   ├── sensors/
│   │   └── sensor_suite.py
│   ├── localization/
│   │   └── ekf.py
│   ├── perception/
│   │   └── tracker.py
│   ├── planning/
│   │   ├── global_planner.py
│   │   └── local_planner.py
│   ├── control/
│   │   └── controller.py
│   └── safety/
│       └── supervisor.py
│
├── experiments/
│   └── end_to_end_autonomous_driving.py
│
├── results/
│   ├── figures/
│   ├── animations/
│   └── metrics/
│
└── docs/
    └── exam_notes_ar.md
```

---

# 19. CSV Outputs

## Complete integrated log

```text
results/metrics/end_to_end_log.csv
```

Important columns include:

- True and estimated vehicle state
- GPS and LiDAR update flags
- Active track count
- Global-path progress
- Local desired speed and yaw rate
- Steering and acceleration commands
- Safety-supervisor state
- Obstacle clearance
- Collision and goal status

## Summary metrics

```text
results/metrics/summary_metrics.csv
```

The summary contains:

- Goal status
- Collision status
- Completion time
- Localization RMSE
- Minimum true clearance
- Mean speed
- Maximum track count
- Safety interventions
- Local emergency stops

## Global path

```text
results/metrics/global_path.csv
```

---

# 20. Installation and Run

Clone the repository:

```bash
git clone https://github.com/suleiman994/Python-Autonomous-Vehicle-End-to-End-Simulation.git
```

Enter the project:

```bash
cd Python-Autonomous-Vehicle-End-to-End-Simulation
```

Create a virtual environment:

```bash
python3 -m venv .venv
```

Activate it:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run:

```bash
python3 run.py
```

---

# 21. What Is Simplified

This educational project simplifies:

- Raw LiDAR ray processing
- Camera perception
- Radar fusion
- Semantic classification
- Full vehicle dynamics
- Tire slip
- Road traffic rules
- Lane changes
- Behavior planning
- Complex occlusion
- Probabilistic data association
- Hardware delays
- Real-time operating systems
- Production safety certification

The purpose is to show how the subsystem interfaces work together.

---

# 22. Main Learning Outcomes

After studying this project, the reader should understand:

1. How autonomous-driving subsystems are connected.
2. Why localization affects perception.
3. Why perception affects planning.
4. Why planning and control are different.
5. How sensor rates can differ.
6. How the EKF provides the ego-state estimate.
7. How LiDAR detections become global object positions.
8. How persistent tracks provide obstacle velocity.
9. How A-star provides a global route.
10. How the local planner avoids moving obstacles.
11. How planning targets become actuator commands.
12. Why a safety supervisor is separate.
13. Why all layers run in a closed loop.
14. Why ground truth is used only for evaluation.
15. Why subsystem errors propagate downstream.
16. Why global and local planning are both required.
17. Why low-level control remains necessary after planning.
18. Why multi-rate timing matters.
19. Which metrics evaluate the integrated system.
20. Which simplifications separate this simulation from production autonomy.

---

# 23. Questions and Short Answers

## What is the purpose of this project?

**Short answer:** To integrate sensing, localization, perception, planning, control, and safety in one closed loop.

## Does the planner use true vehicle position?

**Short answer:** No. It uses the EKF estimate.

## Does the tracker receive perfect obstacle positions?

**Short answer:** No. It receives noisy LiDAR detections transformed using the EKF pose.

## Why does localization error affect obstacle position?

**Short answer:** Vehicle pose is required to transform sensor measurements into the global frame.

## What does the global planner know?

**Short answer:** The static map, start, goal, vehicle radius, and safety margin.

## What does the local planner know?

**Short answer:** The global path, estimated ego state, and current object tracks.

## Why are dynamic obstacles excluded from A-star?

**Short answer:** They change during execution and are handled by repeated local planning.

## What does the tracker estimate?

**Short answer:** Object position, velocity, radius, and persistent ID.

## What does the local planner output?

**Short answer:** Desired speed, desired yaw rate, and a short predicted trajectory.

## What does the low-level controller output?

**Short answer:** Steering and acceleration commands.

## Why is the safety supervisor separate?

**Short answer:** It can override normal commands when immediate clearance becomes unsafe.

## What happens when no local trajectory is admissible?

**Short answer:** The local planner requests a stop.

## Are all sensors sampled at the same rate?

**Short answer:** No. IMU, GPS, and LiDAR use different update rates.

## What runs at every simulation sample?

**Short answer:** EKF prediction, local planning, control, safety checking, and vehicle motion.

## Is ground truth used by the autonomous pipeline?

**Short answer:** No. It is used for simulation physics and performance evaluation.

## Is the LiDAR model raw ray tracing?

**Short answer:** No. It is an object-level range-and-bearing sensor model.

## Is the vehicle model fully dynamic?

**Short answer:** No. It is an actuated kinematic bicycle model.

## Is this behavior planning?

**Short answer:** No. The project does not choose lanes, overtake, or interpret traffic rules.

## Is this production-ready autonomy?

**Short answer:** No. It is an educational integrated simulation.

## What comes after this project?

**Short answer:** Dataset analysis and machine learning.

---

# 24. Portfolio Roadmap

- [x] **Phase 1:** Kinematic bicycle model and open-loop motion
- [x] **Phase 2:** LiDAR, Camera, Radar, GPS, and IMU simulation
- [x] **Phase 3A:** LiDAR point-cloud perception and clustering
- [x] **Phase 3B:** LiDAR multi-object tracking
- [x] **Phase 3C:** LiDAR-radar multi-sensor object fusion
- [x] **Phase 4:** GPS-IMU localization and Extended Kalman Filter
- [x] **Phase 5A:** ACC, FCW, and AEB longitudinal ADAS
- [x] **Phase 5B:** Lane Departure Warning and Lane Keeping Assistance
- [x] **Phase 6A:** Global path planning
- [x] **Phase 6B:** Local trajectory planning and dynamic obstacle avoidance
- [x] **Phase 7:** Closed-loop longitudinal and lateral control
- [x] **Phase 8:** End-to-end autonomous-driving scenario
- [ ] **Phase 9:** Dataset analysis and machine learning

---

<div align="center">

**Python · Autonomous Driving · Sensor Fusion · EKF · Tracking · A-star · Local Planning · Control · Safety**

</div>
