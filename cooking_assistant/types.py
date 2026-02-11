from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np


@dataclass
class FramePacket:
    frame_index: int
    timestamp_s: float
    bgr: np.ndarray


@dataclass
class GazeSample:
    x: float
    y: float
    timestamp_s: float
    confidence: float = 1.0


@dataclass
class GazeTrajectory:
    samples: List[GazeSample] = field(default_factory=list)


@dataclass
class SegmentOutput:
    mask: np.ndarray
    contour: Optional[np.ndarray]
    activity_score: float
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SteeringSignal:
    temporal_weight: float = 1.0
    focus_tokens: List[str] = field(default_factory=list)
    enabled: bool = False
    reason: str = ""


@dataclass
class GuidanceOutput:
    step_index: int
    step_instruction: str
    next_instruction: str
    completed_steps: int
    total_steps: int
    done: bool
    message: str
    debug: Dict[str, Any] = field(default_factory=dict)
