# Cooking Assistant (AR, Video-First)

Real-time cooking assistant scaffold for AR workflows.

Current phase:
- Input: live video stream (`webcam` or video file).
- Outputs:
  - Real-time text guidance from recipe steps.
  - Lightweight segmentation overlay for active cooking regions.
- Reuses the existing `eyetracking/steering` algorithm to produce temporal guidance weights.

Next phase:
- Add gaze trajectories and fuse gaze + video flow for attention-aware guidance.

## Project Layout

- `cooking_assistant/app.py`: CLI entrypoint.
- `cooking_assistant/pipeline.py`: end-to-end runtime loop.
- `cooking_assistant/segmentation.py`: real-time motion segmentation.
- `cooking_assistant/guidance.py`: recipe progression state machine.
- `cooking_assistant/steering_adapter.py`: bridge to `eyetracking/steering`.
- `cooking_assistant/gaze.py`: gaze interfaces and file replay provider.
- `recipes/demo_omelet.yaml`: example recipe.

## Quick Start

1. Install dependencies:

```bash
cd Cook-Assistant
pip3 install -r requirements.txt
```

2. Run with webcam:

```bash
python3 -m cooking_assistant.app --source 0 --recipe recipes/demo_omelet.yaml
```

3. Run with a video file:

```bash
python3 -m cooking_assistant.app --source /path/to/cooking_video.mp4 --recipe recipes/demo_omelet.yaml
```

Controls:
- `q`: quit
- `n`: force next recipe step

## How Existing Algorithm Is Used

`steering_adapter.py` imports and uses:
- `eyetracking.steering.config.SteeringConfig`
- `eyetracking.steering.manager.SteeringManager`

For each step, it computes:
- `temporal_weight`: scales step completion time threshold.
- `focus_tokens`: top-priority tokens from the steering prior.

If steering dependencies are unavailable, runtime falls back to neutral weights (`1.0`) with no crash.

## Gaze Integration Plan (Phase 2)

- Connect AR headset gaze stream to `GazeProvider`.
- Feed gaze trajectory into `GuidanceEngine.update(...)`.
- Fuse `gaze + segmentation` signals for step confidence.
- Prioritize text prompts by gaze dwell and steering focus.
