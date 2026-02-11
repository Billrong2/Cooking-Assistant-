from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass
class RuntimeConfig:
    source: str = "0"
    recipe_path: Path = Path("recipes/demo_omelet.yaml")
    output_video: Optional[Path] = None
    resize_width: int = 960
    min_step_seconds_default: float = 6.0
    activity_threshold_default: float = 0.010
    segmentation_threshold: int = 25
    display: bool = True
    use_steering: bool = True
    steering_prior: str = "lex"
    steering_bins: int = 6
    steering_window: int = 16
    gaze_file: Optional[Path] = None
