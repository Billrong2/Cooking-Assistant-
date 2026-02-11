from __future__ import annotations

import sys
from pathlib import Path
from typing import Sequence

import numpy as np

from .types import SteeringSignal


def _tokenize_recipe_text(step_texts: Sequence[str]) -> list[str]:
    text = " ".join(step_texts).strip()
    if not text:
        return []
    return text.split()


class SteeringPriorAdapter:
    """
    Adapter that reuses eyetracking steering priors to shape cooking guidance.
    """

    def __init__(
        self,
        *,
        use_steering: bool,
        recipe_steps: Sequence[str],
        prior: str,
        n_bins: int,
        lex_window: int,
    ) -> None:
        self.enabled = False
        self.reason = ""
        self._manager = None
        self._prompt_tokens: list[str] = _tokenize_recipe_text(recipe_steps)
        self._n_steps = max(1, len(recipe_steps))

        if not use_steering:
            self.reason = "disabled-by-config"
            return
        if not self._prompt_tokens:
            self.reason = "empty-recipe-text"
            return

        workspace_root = Path(__file__).resolve().parents[2]
        if str(workspace_root) not in sys.path:
            sys.path.insert(0, str(workspace_root))

        try:
            from eyetracking.steering.config import SteeringConfig
            from eyetracking.steering.manager import SteeringManager
        except Exception as exc:
            self.reason = f"steering-import-failed: {exc}"
            return

        try:
            config = SteeringConfig(
                prior=prior,
                n_bins=int(max(1, n_bins)),
                lex_window=int(max(1, lex_window)),
                enabled_levels=[],
                steering_enabled=False,
            )
            self._manager = SteeringManager(
                config=config,
                prompt_tokens=self._prompt_tokens,
                code_text=" ".join(self._prompt_tokens),
                vocab_tokens=[],
            )
            self._manager.init_bins(self._n_steps)
            self.enabled = True
            self.reason = "ok"
        except Exception as exc:
            self.reason = f"steering-init-failed: {exc}"

    def signal(self, step_index: int, top_k: int = 5) -> SteeringSignal:
        if not self.enabled or self._manager is None:
            return SteeringSignal(
                temporal_weight=1.0,
                focus_tokens=[],
                enabled=False,
                reason=self.reason or "steering-unavailable",
            )

        step = int(np.clip(step_index, 0, self._n_steps - 1))
        self._manager.step(step)
        prior = self._manager.prior_vector().astype(float)
        if prior.size == 0:
            return SteeringSignal(temporal_weight=1.0, enabled=True, reason="empty-prior")

        spread = float(np.std(prior))
        temporal_weight = float(np.clip(1.0 + 6.0 * spread, 0.90, 1.40))

        idxs = np.argsort(prior)[-max(1, top_k) :][::-1]
        focus_tokens = [self._prompt_tokens[i] for i in idxs if 0 <= i < len(self._prompt_tokens)]
        return SteeringSignal(
            temporal_weight=temporal_weight,
            focus_tokens=focus_tokens,
            enabled=True,
            reason=self.reason,
        )
