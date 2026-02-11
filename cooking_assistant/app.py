from __future__ import annotations

import argparse
from pathlib import Path

from .config import RuntimeConfig


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="AR Cooking Assistant (video-first baseline)")
    parser.add_argument("--source", default="0", help="Video source: webcam index (e.g., 0) or video file path")
    parser.add_argument("--recipe", type=Path, default=Path("recipes/demo_omelet.yaml"))
    parser.add_argument("--output-video", type=Path, default=None, help="Optional output video path")
    parser.add_argument("--resize-width", type=int, default=960)
    parser.add_argument("--segmentation-threshold", type=int, default=25)
    parser.add_argument("--min-step-seconds-default", type=float, default=6.0)
    parser.add_argument("--activity-threshold-default", type=float, default=0.010)
    parser.add_argument("--display", choices=["on", "off"], default="on")
    parser.add_argument("--use-steering", choices=["on", "off"], default="on")
    parser.add_argument("--steering-prior", choices=["lex", "uniform", "rand", "cfg", "ast", "slice"], default="lex")
    parser.add_argument("--steering-bins", type=int, default=6)
    parser.add_argument("--steering-window", type=int, default=16)
    parser.add_argument("--gaze-file", type=Path, default=None, help="CSV gaze replay file")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    config = RuntimeConfig(
        source=str(args.source),
        recipe_path=args.recipe,
        output_video=args.output_video,
        resize_width=args.resize_width,
        min_step_seconds_default=args.min_step_seconds_default,
        activity_threshold_default=args.activity_threshold_default,
        segmentation_threshold=args.segmentation_threshold,
        display=(args.display == "on"),
        use_steering=(args.use_steering == "on"),
        steering_prior=args.steering_prior,
        steering_bins=args.steering_bins,
        steering_window=args.steering_window,
        gaze_file=args.gaze_file,
    )
    from .pipeline import CookingAssistantPipeline

    pipeline = CookingAssistantPipeline(config)
    pipeline.run()


if __name__ == "__main__":
    main()
