from __future__ import annotations

import csv
from pathlib import Path
from typing import List

from .types import GazeSample, GazeTrajectory


class GazeProvider:
    def trajectory_until(self, timestamp_s: float) -> GazeTrajectory:
        raise NotImplementedError


class NullGazeProvider(GazeProvider):
    def trajectory_until(self, timestamp_s: float) -> GazeTrajectory:
        return GazeTrajectory(samples=[])


class CSVGazeReplayProvider(GazeProvider):
    """
    Replay gaze samples from CSV for future AR headset integration.
    Expected headers: timestamp_s,x,y,confidence
    """

    def __init__(self, path: Path) -> None:
        if not path.exists():
            raise FileNotFoundError(f"Gaze CSV not found: {path}")
        self._samples = self._load(path)
        self._cursor = 0

    def _load(self, path: Path) -> List[GazeSample]:
        rows: List[GazeSample] = []
        with path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                rows.append(
                    GazeSample(
                        timestamp_s=float(row["timestamp_s"]),
                        x=float(row["x"]),
                        y=float(row["y"]),
                        confidence=float(row.get("confidence", 1.0)),
                    )
                )
        rows.sort(key=lambda s: s.timestamp_s)
        return rows

    def trajectory_until(self, timestamp_s: float) -> GazeTrajectory:
        batch: List[GazeSample] = []
        while self._cursor < len(self._samples) and self._samples[self._cursor].timestamp_s <= timestamp_s:
            batch.append(self._samples[self._cursor])
            self._cursor += 1
        return GazeTrajectory(samples=batch)
