from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import cv2

from .config import RuntimeConfig
from .gaze import CSVGazeReplayProvider, GazeProvider, NullGazeProvider
from .guidance import GuidanceEngine
from .overlay import AROverlayRenderer
from .recipe import load_recipe
from .segmentation import MotionSegmenter
from .steering_adapter import SteeringPriorAdapter
from .video import VideoSource


class CookingAssistantPipeline:
    def __init__(self, config: RuntimeConfig) -> None:
        self.config = config
        self.recipe = load_recipe(
            path=config.recipe_path,
            default_min_duration=config.min_step_seconds_default,
            default_min_activity=config.activity_threshold_default,
        )
        self.guidance = GuidanceEngine(self.recipe)
        self.segmenter = MotionSegmenter(threshold=config.segmentation_threshold)
        self.renderer = AROverlayRenderer()
        self.steering = SteeringPriorAdapter(
            use_steering=config.use_steering,
            recipe_steps=[s.instruction for s in self.recipe.steps],
            prior=config.steering_prior,
            n_bins=config.steering_bins,
            lex_window=config.steering_window,
        )
        self.gaze_provider: GazeProvider = self._build_gaze_provider(config.gaze_file)

    def _build_gaze_provider(self, gaze_file: Optional[Path]) -> GazeProvider:
        if gaze_file is None:
            return NullGazeProvider()
        return CSVGazeReplayProvider(gaze_file)

    def run(self) -> None:
        source = VideoSource(source=self.config.source, resize_width=self.config.resize_width)
        writer: Optional[cv2.VideoWriter] = None
        start_s = time.monotonic()
        last_s = start_s
        fps = 0.0

        try:
            for packet in source.frames():
                now_s = time.monotonic()
                dt = max(1e-6, now_s - last_s)
                last_s = now_s
                fps = 0.90 * fps + 0.10 * (1.0 / dt)

                relative_time_s = packet.timestamp_s - start_s
                segment = self.segmenter.segment(packet.bgr)
                gaze = self.gaze_provider.trajectory_until(relative_time_s)
                steering_signal = self.steering.signal(self.guidance.state.step_index)
                guidance = self.guidance.update(
                    timestamp_s=relative_time_s,
                    activity_score=segment.activity_score,
                    steering=steering_signal,
                    gaze=gaze,
                )

                frame = self.renderer.render(
                    packet.bgr,
                    segment=segment,
                    guidance=guidance,
                    steering=steering_signal,
                    gaze=gaze,
                    fps=fps,
                )

                writer = self._write_frame_if_requested(writer, frame, fps)

                if self.config.display:
                    cv2.imshow("Cooking Assistant", frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q"):
                        break
                    if key == ord("n"):
                        self.guidance.force_next_step(relative_time_s)
                elif guidance.done:
                    break
        finally:
            source.release()
            if writer is not None:
                writer.release()
            cv2.destroyAllWindows()

    def _write_frame_if_requested(
        self,
        writer: Optional[cv2.VideoWriter],
        frame,
        fps: float,
    ) -> Optional[cv2.VideoWriter]:
        if self.config.output_video is None:
            return writer

        if writer is None:
            out_path = self.config.output_video
            out_path.parent.mkdir(parents=True, exist_ok=True)
            h, w = frame.shape[:2]
            target_fps = 30.0 if fps <= 1e-6 else min(60.0, max(10.0, fps))
            writer = cv2.VideoWriter(
                str(out_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                target_fps,
                (w, h),
            )
            if not writer.isOpened():
                raise RuntimeError(f"Failed to open output video writer: {out_path}")

        writer.write(frame)
        return writer
