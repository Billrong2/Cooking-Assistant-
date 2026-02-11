from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

import yaml


@dataclass
class RecipeStep:
    instruction: str
    min_duration_s: float = 6.0
    min_activity: float = 0.010
    notes: str = ""


@dataclass
class RecipePlan:
    title: str
    steps: List[RecipeStep] = field(default_factory=list)


def _to_step(payload: dict, defaults: dict) -> RecipeStep:
    return RecipeStep(
        instruction=str(payload["instruction"]),
        min_duration_s=float(payload.get("min_duration_s", defaults["min_duration_s"])),
        min_activity=float(payload.get("min_activity", defaults["min_activity"])),
        notes=str(payload.get("notes", "")),
    )


def load_recipe(path: Path, default_min_duration: float, default_min_activity: float) -> RecipePlan:
    if not path.exists():
        raise FileNotFoundError(f"Recipe file not found: {path}")

    suffix = path.suffix.lower()
    if suffix in {".yaml", ".yml"}:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    elif suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
    else:
        raise ValueError("Recipe must be .yaml/.yml or .json")

    if not isinstance(data, dict):
        raise ValueError("Recipe root must be a mapping")

    title = str(data.get("title", "Untitled Recipe"))
    steps_raw = data.get("steps", [])
    if not isinstance(steps_raw, list) or not steps_raw:
        raise ValueError("Recipe must include a non-empty 'steps' list")

    defaults = {
        "min_duration_s": float(data.get("default_min_duration_s", default_min_duration)),
        "min_activity": float(data.get("default_min_activity", default_min_activity)),
    }

    steps: List[RecipeStep] = []
    for idx, step in enumerate(steps_raw):
        if not isinstance(step, dict) or "instruction" not in step:
            raise ValueError(f"Invalid step at index {idx}: each step requires 'instruction'")
        steps.append(_to_step(step, defaults))
    return RecipePlan(title=title, steps=steps)
