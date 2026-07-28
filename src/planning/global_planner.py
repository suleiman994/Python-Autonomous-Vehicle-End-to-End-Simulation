"""Occupancy-grid A-star global planner."""

from __future__ import annotations

import heapq
import math

import numpy as np

from src.environment.world import CircularObstacle


GridCell = tuple[int, int]


class GridMap:
    def __init__(
        self,
        width: int,
        height: int,
        resolution: float,
        origin_x: float,
        origin_y: float,
    ) -> None:
        self.width = int(width)
        self.height = int(height)
        self.resolution = float(resolution)
        self.origin_x = float(origin_x)
        self.origin_y = float(origin_y)
        self.occupancy = np.zeros(
            (self.height, self.width),
            dtype=bool,
        )

    def world_to_grid(self, x: float, y: float) -> GridCell:
        return (
            int((x - self.origin_x) / self.resolution),
            int((y - self.origin_y) / self.resolution),
        )

    def grid_to_world(self, cell: GridCell) -> tuple[float, float]:
        column, row = cell
        return (
            self.origin_x + (column + 0.5) * self.resolution,
            self.origin_y + (row + 0.5) * self.resolution,
        )

    def inside(self, cell: GridCell) -> bool:
        column, row = cell
        return (
            0 <= column < self.width
            and 0 <= row < self.height
        )

    def free(self, cell: GridCell) -> bool:
        if not self.inside(cell):
            return False
        column, row = cell
        return not bool(self.occupancy[row, column])

    def add_circle(
        self,
        x: float,
        y: float,
        radius: float,
    ) -> None:
        center = self.world_to_grid(x, y)
        radius_cells = int(
            math.ceil(radius / self.resolution)
        )

        for dc in range(-radius_cells, radius_cells + 1):
            for dr in range(-radius_cells, radius_cells + 1):
                cell = (center[0] + dc, center[1] + dr)
                if not self.inside(cell):
                    continue

                wx, wy = self.grid_to_world(cell)
                if math.hypot(wx - x, wy - y) <= radius:
                    self.occupancy[cell[1], cell[0]] = True


def build_static_map(
    obstacles: list[CircularObstacle],
    robot_radius: float,
    safety_margin: float,
) -> GridMap:
    grid = GridMap(
        width=124,
        height=64,
        resolution=0.5,
        origin_x=-2.0,
        origin_y=-16.0,
    )

    grid.occupancy[:2, :] = True
    grid.occupancy[-2:, :] = True
    grid.occupancy[:, :2] = True
    grid.occupancy[:, -2:] = True

    inflation = robot_radius + safety_margin

    for obstacle in obstacles:
        if obstacle.is_dynamic:
            continue
        grid.add_circle(
            obstacle.x,
            obstacle.y,
            obstacle.radius + inflation,
        )

    return grid


def neighbors(
    grid: GridMap,
    cell: GridCell,
) -> list[tuple[GridCell, float]]:
    moves = [
        (1, 0, 1.0),
        (-1, 0, 1.0),
        (0, 1, 1.0),
        (0, -1, 1.0),
        (1, 1, math.sqrt(2.0)),
        (1, -1, math.sqrt(2.0)),
        (-1, 1, math.sqrt(2.0)),
        (-1, -1, math.sqrt(2.0)),
    ]

    output = []

    for dc, dr, cost in moves:
        candidate = (cell[0] + dc, cell[1] + dr)

        if not grid.free(candidate):
            continue

        if dc != 0 and dr != 0:
            if (
                not grid.free((cell[0] + dc, cell[1]))
                or not grid.free((cell[0], cell[1] + dr))
            ):
                continue

        output.append((candidate, cost))

    return output


def astar(
    grid: GridMap,
    start_world: tuple[float, float],
    goal_world: tuple[float, float],
) -> list[GridCell]:
    start = grid.world_to_grid(*start_world)
    goal = grid.world_to_grid(*goal_world)

    frontier: list[tuple[float, GridCell]] = [(0.0, start)]
    came_from: dict[GridCell, GridCell | None] = {start: None}
    cost: dict[GridCell, float] = {start: 0.0}

    while frontier:
        _, current = heapq.heappop(frontier)

        if current == goal:
            break

        for candidate, step_cost in neighbors(grid, current):
            new_cost = cost[current] + step_cost

            if candidate not in cost or new_cost < cost[candidate]:
                cost[candidate] = new_cost
                heuristic = math.hypot(
                    goal[0] - candidate[0],
                    goal[1] - candidate[1],
                )
                heapq.heappush(
                    frontier,
                    (new_cost + heuristic, candidate),
                )
                came_from[candidate] = current

    if goal not in came_from:
        raise RuntimeError("A-star failed to find a global path.")

    path = [goal]
    current = goal

    while current != start:
        parent = came_from[current]
        if parent is None:
            break
        current = parent
        path.append(current)

    path.reverse()
    return path


def line_cells(start: GridCell, end: GridCell) -> list[GridCell]:
    x0, y0 = start
    x1, y1 = end
    cells = []

    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    error = dx - dy

    while True:
        cells.append((x0, y0))
        if x0 == x1 and y0 == y1:
            break

        e2 = 2 * error
        if e2 > -dy:
            error -= dy
            x0 += sx
        if e2 < dx:
            error += dx
            y0 += sy

    return cells


def smooth_path(
    grid: GridMap,
    path: list[GridCell],
) -> list[GridCell]:
    if len(path) <= 2:
        return list(path)

    output = [path[0]]
    anchor = 0

    while anchor < len(path) - 1:
        candidate = len(path) - 1

        while candidate > anchor + 1:
            if all(
                grid.free(cell)
                for cell in line_cells(path[anchor], path[candidate])
            ):
                break
            candidate -= 1

        output.append(path[candidate])
        anchor = candidate

    return output


def world_path(
    grid: GridMap,
    path: list[GridCell],
) -> np.ndarray:
    return np.asarray(
        [grid.grid_to_world(cell) for cell in path],
        dtype=float,
    )
