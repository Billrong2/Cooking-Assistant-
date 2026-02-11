from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .recipe import RecipePlan
from .types import GazeTrajectory, GuidanceOutput, SteeringSignal


@dataclass
class _StepState:
    step_index: int = 0
    step_started_s: Optional[float] = None
    done: bool = False


class GuidanceEngine:
    def __init__(self, recipe: RecipePlan) -> None:
        self.recipe = recipe
        self.state = _StepState()

    def force_next_step(self, timestamp_s: float) -> None:
        if self.state.done:
            return
        self.state.step_index += 1
        self.state.step_started_s = timestamp_s
        if self.state.step_index >= len(self.recipe.steps):
            self.state.done = True

    def update(
        self,
        *,
        timestamp_s: float,
        activity_score: float,
        steering: SteeringSignal,
        gaze: GazeTrajectory,
    ) -> GuidanceOutput:
        if self.state.step_started_s is None:
            self.state.step_started_s = timestamp_s

        if self.state.done:
            return GuidanceOutput(
                step_index=len(self.recipe.steps) - 1,
                step_instruction="Recipe completed",
                next_instruction="-",
                completed_steps=len(self.recipe.steps),
                total_steps=len(self.recipe.steps),
                done=True,
                message="All steps completed.",
                debug={"activity_score": activity_score},
            )

        step = self.recipe.steps[self.state.step_index]
        elapsed_s = max(0.0, timestamp_s - float(self.state.step_started_s))
        gaze_boost = 1.0 + min(0.25, 0.02 * len(gaze.samples))
        completion_weight = max(0.5, steering.temporal_weight * gaze_boost)
        effective_min_duration = step.min_duration_s / completion_weight
        enough_time = elapsed_s >= effective_min_duration
        enough_activity = activity_score >= step.min_activity

        if enough_time and enough_activity:
            self.state.step_index += 1
            self.state.step_started_s = timestamp_s
            if self.state.step_index >= len(self.recipe.steps):
                self.state.done = True
                return GuidanceOutput(
                    step_index=len(self.recipe.steps) - 1,
                    step_instruction="Recipe completed",
                    next_instruction="-",
                    completed_steps=len(self.recipe.steps),
                    total_steps=len(self.recipe.steps),
                    done=True,
                    message="All steps completed.",
                    debug={
                        "elapsed_s": elapsed_s,
                        "activity_score": activity_score,
                        "effective_min_duration": effective_min_duration,
                    },
                )
            step = self.recipe.steps[self.state.step_index]

        next_instruction = (
            self.recipe.steps[self.state.step_index + 1].instruction
            if self.state.step_index + 1 < len(self.recipe.steps)
            else "-"
        )
        return GuidanceOutput(
            step_index=self.state.step_index,
            step_instruction=step.instruction,
            next_instruction=next_instruction,
            completed_steps=self.state.step_index,
            total_steps=len(self.recipe.steps),
            done=False,
            message=f"Step {self.state.step_index + 1}/{len(self.recipe.steps)}",
            debug={
                "elapsed_s": elapsed_s,
                "activity_score": activity_score,
                "min_activity": step.min_activity,
                "effective_min_duration": effective_min_duration,
                "steering_weight": steering.temporal_weight,
                "gaze_samples": len(gaze.samples),
            },
        )
