"""Detect troops in a Clash Royale recording and save a video with boxes.

Install with: pip install ultralytics==8.4.235 imageio-ffmpeg
Example: python predict_video.py /path/to/match.mp4
"""

import argparse
from collections import Counter
from itertools import islice
from math import isfinite
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_WEIGHTS = PROJECT_ROOT / "runs/real_finetune/baseline_finetuned/weights/best.pt"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "runs/hog_cycle_demo"
COLORS = {
    "hog-rider": (75, 155, 250),
    "musketeer": (232, 103, 176),
    "ice-golem": (235, 180, 52),
    "skeleton": (183, 225, 216),
}


def draw_detections(frame, result, y_offset: int, counts: Counter) -> None:
    import cv2

    for x1, y1, x2, y2, confidence, class_id in result.boxes.data.cpu().tolist():
        name = result.names[int(class_id)]
        counts[name] += 1
        left, top = round(x1), round(y1 + y_offset)
        right, bottom = round(x2), round(y2 + y_offset)
        color = COLORS.get(name, (210, 210, 210))
        cv2.rectangle(frame, (left, top), (right, bottom), (20, 20, 20), 5, cv2.LINE_AA)
        cv2.rectangle(frame, (left, top), (right, bottom), color, 2, cv2.LINE_AA)

        caption = f"{name} {confidence:.0%}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        (caption_width, _), _ = cv2.getTextSize(caption, font, 0.55, 1)
        label_width = caption_width + 12
        label_x = max(0, min(left, frame.shape[1] - label_width))
        label_y = max(0, top - 27)
        cv2.rectangle(frame, (label_x, label_y), (label_x + label_width, label_y + 25), color, -1)
        cv2.putText(frame, caption, (label_x + 6, label_y + 18), font, 0.55, (20, 20, 20), 1, cv2.LINE_AA)


def resized_frames(capture, first_frame, size: tuple[int, int], stride: int):
    import cv2

    frame = first_frame
    index = 0
    while frame is not None:
        if index % stride == 0:
            yield cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        index += 1
        read, frame = capture.read()
        if not read:
            break


def predict_video(args: argparse.Namespace, destination: Path) -> None:
    import cv2
    import imageio_ffmpeg

    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    import torch
    from ultralytics import YOLO

    device = args.device
    if device is None:
        if torch.cuda.is_available():
            device = "0"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

    capture = cv2.VideoCapture(str(args.video))
    try:
        read, first = capture.read()
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not read or not isfinite(fps) or fps <= 0:
            raise RuntimeError(f"Could not read video frames or frame rate from {args.video}")

        source_height, source_width = first.shape[:2]
        width = 720
        height = 2 * round(source_height * width / source_width / 2)
        arena_top, arena_bottom = (round(height * edge) for edge in args.arena)
        if height < 2 or arena_bottom <= arena_top:
            raise ValueError("The chosen arena is empty at the output resolution.")

        # A 60 FPS recording is sampled at about 30 FPS, keeping the playback speed.
        stride = 2 if fps > 50 else 1
        frames = resized_frames(capture, first, (width, height), stride)
        model = YOLO(str(args.weights))
        cv2.setNumThreads(2)
        print(f"Using {device}. Output: {width}x{height} at {fps / stride:.2f} FPS.", flush=True)

        destination.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=destination.parent, prefix=".predict-video-") as temp:
            staged_video = Path(temp) / "video.mp4"
            log = Path(temp) / "ffmpeg.log"
            command = [
                imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error",
                "-f", "rawvideo", "-pix_fmt", "bgr24", "-video_size", f"{width}x{height}",
                "-framerate", f"{fps / stride:.8f}", "-i", "pipe:0", "-i", str(args.video),
                "-map", "0:v:0", "-map", "1:a:0?", "-c:v", "libx264", "-preset", "veryfast",
                "-crf", "19", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k",
                "-shortest", "-movflags", "+faststart", str(staged_video),
            ]

            counts = Counter()
            processed = 0
            with log.open("w", encoding="utf-8") as errors:
                with subprocess.Popen(command, stdin=subprocess.PIPE, stderr=errors) as encoder:
                    try:
                        with encoder.stdin as pipe:
                            while batch := list(islice(frames, 8)):
                                # Exclude the hand and elixir UI from detection, then draw on the full frame.
                                crops = [frame[arena_top:arena_bottom].copy() for frame in batch]
                                predictions = model.predict(
                                    crops, imgsz=640, conf=args.conf, device=device, verbose=False,
                                )
                                for frame, result in zip(batch, predictions, strict=True):
                                    draw_detections(frame, result, arena_top, counts)
                                    pipe.write(frame.tobytes())
                                processed += len(batch)
                                if processed % 192 == 0:
                                    print(f"Processed {processed:,} frames.", flush=True)
                    except BrokenPipeError as error:
                        encoder.wait()
                        raise RuntimeError(log.read_text().strip() or "FFmpeg stopped encoding.") from error
                    if encoder.wait() != 0:
                        raise RuntimeError(log.read_text().strip() or "FFmpeg could not encode the video.")

            if processed == 0 or staged_video.stat().st_size == 0:
                raise RuntimeError("No video was encoded.")
            os.link(staged_video, destination)
    finally:
        capture.release()

    print(f"Saved {processed:,} frames to {destination}")
    print(f"Detections across frames: {dict(counts)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video", type=Path, help="Input gameplay recording")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS, help="YOLO .pt checkpoint")
    parser.add_argument("--output", type=Path, help="Output .mp4 path. Defaults to runs/hog_cycle_demo/")
    parser.add_argument("--conf", type=float, default=0.35, help="Minimum confidence (default: 0.35)")
    parser.add_argument(
        "--arena", type=float, nargs=2, default=(0.085, 0.821), metavar=("TOP", "BOTTOM"),
        help="Arena bounds as fractions of frame height. Use --arena 0 1 to detect across the full frame.",
    )
    parser.add_argument("--device", help="Inference device, e.g. mps, 0, cpu. Default: fastest available.")
    args = parser.parse_args()

    args.video = args.video.resolve()
    args.weights = args.weights.resolve()
    destination = (args.output or DEFAULT_OUTPUT_DIR / f"{args.video.stem}_detected.mp4").resolve()
    if not 0 <= args.conf <= 1 or not 0 <= args.arena[0] < args.arena[1] <= 1:
        parser.error("Use a confidence in [0, 1] and arena bounds satisfying 0 <= TOP < BOTTOM <= 1.")
    if destination.suffix.lower() != ".mp4":
        parser.error("--output must end in .mp4.")
    if destination.exists():
        parser.error(f"{destination} already exists. Choose another --output to keep the saved video.")
    for path in (args.video, args.weights):
        if not path.is_file():
            parser.error(f"File not found: {path}")

    try:
        predict_video(args, destination)
    except ModuleNotFoundError as error:
        parser.exit(1, f"{error}. Install dependencies with: pip install ultralytics==8.4.235 imageio-ffmpeg\n")
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
