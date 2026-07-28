"""Nearest-neighbor alpha-beta object tracker."""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass
class DetectionGlobal:
    x: float
    y: float
    radius: float


@dataclass
class Track:
    track_id: int
    x: float
    y: float
    vx: float
    vy: float
    radius: float
    age: int = 1
    hits: int = 1
    misses: int = 0


class ObjectTracker:
    def __init__(
        self,
        dt: float,
        association_gate: float = 2.2,
        maximum_misses: int = 5,
        alpha: float = 0.72,
        beta: float = 0.20,
    ) -> None:
        self.dt = float(dt)
        self.association_gate = float(association_gate)
        self.maximum_misses = int(maximum_misses)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.tracks: list[Track] = []
        self.next_id = 1

    def update(
        self,
        detections: list[DetectionGlobal],
    ) -> list[Track]:
        for track in self.tracks:
            track.x += self.dt * track.vx
            track.y += self.dt * track.vy
            track.age += 1
            track.misses += 1

        candidates: list[tuple[float, int, int]] = []

        for track_index, track in enumerate(self.tracks):
            for detection_index, detection in enumerate(detections):
                distance = math.hypot(
                    track.x - detection.x,
                    track.y - detection.y,
                )
                if distance <= self.association_gate:
                    candidates.append(
                        (distance, track_index, detection_index)
                    )

        candidates.sort(key=lambda item: item[0])

        used_tracks: set[int] = set()
        used_detections: set[int] = set()

        for _, track_index, detection_index in candidates:
            if (
                track_index in used_tracks
                or detection_index in used_detections
            ):
                continue

            track = self.tracks[track_index]
            detection = detections[detection_index]

            residual_x = detection.x - track.x
            residual_y = detection.y - track.y

            track.x += self.alpha * residual_x
            track.y += self.alpha * residual_y
            track.vx += (
                self.beta / self.dt * residual_x
            )
            track.vy += (
                self.beta / self.dt * residual_y
            )
            track.radius = detection.radius
            track.hits += 1
            track.misses = 0

            used_tracks.add(track_index)
            used_detections.add(detection_index)

        for detection_index, detection in enumerate(detections):
            if detection_index in used_detections:
                continue

            self.tracks.append(
                Track(
                    track_id=self.next_id,
                    x=detection.x,
                    y=detection.y,
                    vx=0.0,
                    vy=0.0,
                    radius=detection.radius,
                )
            )
            self.next_id += 1

        self.tracks = [
            track
            for track in self.tracks
            if track.misses <= self.maximum_misses
        ]

        return list(self.tracks)
