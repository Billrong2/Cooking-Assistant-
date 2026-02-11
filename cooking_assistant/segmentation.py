from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from .types import SegmentOutput


class MotionSegmenter:
    """
    Lightweight real-time segmentation using frame differencing.
    This is intentionally simple and fast for a video-first baseline.
    """

    def __init__(self, threshold: int = 25) -> None:
        self.threshold = int(threshold)
        self._prev_gray: Optional[np.ndarray] = None
        self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    def segment(self, frame_bgr: np.ndarray) -> SegmentOutput:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        if self._prev_gray is None:
            self._prev_gray = gray
            mask = np.zeros_like(gray, dtype=np.uint8)
            return SegmentOutput(mask=mask, contour=None, activity_score=0.0, meta={"warmup": True})

        diff = cv2.absdiff(gray, self._prev_gray)
        _, mask = cv2.threshold(diff, self.threshold, 255, cv2.THRESH_BINARY)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._kernel, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_DILATE, self._kernel, iterations=1)
        self._prev_gray = gray

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contour = max(contours, key=cv2.contourArea) if contours else None
        activity_score = float(mask.mean() / 255.0)
        return SegmentOutput(
            mask=mask,
            contour=contour,
            activity_score=activity_score,
            meta={"num_contours": len(contours)},
        )
