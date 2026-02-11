from __future__ import annotations

import time
from typing import Iterator

import cv2

from .types import FramePacket


class VideoSource:
    def __init__(self, source: str, resize_width: int = 960) -> None:
        self.source = int(source) if source.isdigit() else source
        self.resize_width = max(0, int(resize_width))
        self._cap = cv2.VideoCapture(self.source)
        if not self._cap.isOpened():
            raise RuntimeError(f"Failed to open video source: {source}")

    def frames(self) -> Iterator[FramePacket]:
        frame_idx = 0
        while True:
            ok, frame = self._cap.read()
            if not ok:
                break

            if self.resize_width > 0 and frame.shape[1] > 0:
                ratio = self.resize_width / frame.shape[1]
                new_h = max(1, int(frame.shape[0] * ratio))
                frame = cv2.resize(frame, (self.resize_width, new_h), interpolation=cv2.INTER_LINEAR)

            yield FramePacket(frame_index=frame_idx, timestamp_s=time.monotonic(), bgr=frame)
            frame_idx += 1

    def fps(self) -> float:
        return float(self._cap.get(cv2.CAP_PROP_FPS) or 0.0)

    def release(self) -> None:
        self._cap.release()
