from __future__ import annotations

from typing import Iterable, List

import cv2
import numpy as np

from .types import GazeTrajectory, GuidanceOutput, SegmentOutput, SteeringSignal


class AROverlayRenderer:
    def __init__(self) -> None:
        self._font = cv2.FONT_HERSHEY_SIMPLEX

    def render(
        self,
        frame_bgr: np.ndarray,
        *,
        segment: SegmentOutput,
        guidance: GuidanceOutput,
        steering: SteeringSignal,
        gaze: GazeTrajectory,
        fps: float,
    ) -> np.ndarray:
        frame = frame_bgr.copy()
        self._draw_segmentation(frame, segment)
        self._draw_gaze(frame, gaze)
        self._draw_text_panel(frame, guidance, steering, fps)
        return frame

    def _draw_segmentation(self, frame: np.ndarray, segment: SegmentOutput) -> None:
        if segment.mask.size == 0:
            return
        tint = np.zeros_like(frame)
        tint[:, :, 1] = segment.mask
        frame[:] = cv2.addWeighted(frame, 1.0, tint, 0.35, 0)
        if segment.contour is not None and len(segment.contour) >= 3:
            cv2.drawContours(frame, [segment.contour], contourIdx=-1, color=(0, 220, 0), thickness=2)

    def _draw_gaze(self, frame: np.ndarray, gaze: GazeTrajectory) -> None:
        h, w = frame.shape[:2]
        for sample in gaze.samples[-10:]:
            x = sample.x
            y = sample.y
            if 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0:
                px, py = int(x * w), int(y * h)
            else:
                px, py = int(x), int(y)
            radius = max(2, int(3 + 5 * sample.confidence))
            cv2.circle(frame, (px, py), radius, (0, 180, 255), thickness=-1)

    def _draw_text_panel(self, frame: np.ndarray, guidance: GuidanceOutput, steering: SteeringSignal, fps: float) -> None:
        lines: List[str] = [
            guidance.message,
            f"Current: {guidance.step_instruction}",
            f"Next: {guidance.next_instruction}",
            f"Progress: {guidance.completed_steps}/{guidance.total_steps}",
            f"Activity: {guidance.debug.get('activity_score', 0.0):.3f}",
            f"Steering weight: {steering.temporal_weight:.2f}",
            f"FPS: {fps:.1f}",
        ]
        if steering.focus_tokens:
            lines.append("Focus: " + " ".join(steering.focus_tokens[:5]))

        self._draw_block(frame, lines, x=12, y=14, line_h=24)

    def _draw_block(self, frame: np.ndarray, lines: Iterable[str], *, x: int, y: int, line_h: int) -> None:
        lines = list(lines)
        if not lines:
            return

        max_len = max(len(line) for line in lines)
        width = max(420, int(max_len * 9))
        height = line_h * len(lines) + 18
        overlay = frame.copy()
        cv2.rectangle(overlay, (x - 6, y - 6), (x + width, y + height), (15, 15, 15), thickness=-1)
        frame[:] = cv2.addWeighted(overlay, 0.55, frame, 0.45, 0)

        yy = y + 16
        for line in lines:
            cv2.putText(frame, line, (x, yy), self._font, 0.55, (245, 245, 245), 1, cv2.LINE_AA)
            yy += line_h
