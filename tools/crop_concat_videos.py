"""
Crop all .mp4 videos in a directory to a rect region and concatenate them.

Usage:
    python crop_concat_videos.py --rect 100,200,740,920 D:/path/to/videos/
    python crop_concat_videos.py --rect 0,0,1280,720 -o output.mp4 D:/path/to/videos/
"""

import argparse
import glob
import os
import sys

import cv2


def parse_rect(value: str) -> tuple[int, int, int, int]:
    parts = value.split(",")
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("rect must be x1,y1,x2,y2")
    x1, y1, x2, y2 = int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3])
    if x2 <= x1 or y2 <= y1:
        raise argparse.ArgumentTypeError("rect requires x2 > x1 and y2 > y1")
    return (x1, y1, x2, y2)


def main():
    parser = argparse.ArgumentParser(
        description="Crop and concatenate .mp4 videos to a rect region."
    )
    parser.add_argument(
        "input_dir",
        help="Directory containing .mp4 files (non-recursive).",
    )
    parser.add_argument(
        "--rect",
        required=True,
        type=parse_rect,
        metavar="x1,y1,x2,y2",
        help="Crop region: x1,y1,x2,y2 (pixels, top-left and bottom-right corners).",
    )
    parser.add_argument(
        "-o", "--output",
        default="output.mp4",
        help="Output video path (default: output.mp4).",
    )
    args = parser.parse_args()

    x1, y1, x2, y2 = args.rect
    w = x2 - x1
    h = y2 - y1
    input_dir = args.input_dir
    output_path = args.output
    if not output_path.lower().endswith(".mp4"):
        output_path += ".mp4"
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    if not os.path.isdir(input_dir):
        print(f"Error: '{input_dir}' is not a directory.", file=sys.stderr)
        sys.exit(1)

    video_files = sorted(
        glob.glob(os.path.join(input_dir, "*.mp4"))
    )
    if not video_files:
        print(f"Error: no .mp4 files found in '{input_dir}'.", file=sys.stderr)
        sys.exit(1)

    print(f"Found {len(video_files)} video(s):")
    for vf in video_files:
        print(f"  {os.path.basename(vf)}")
    print(f"Crop rect: x1={x1} y1={y1} x2={x2} y2={y2} -> {w}x{h}")

    writer = None
    total_frames = 0

    for idx, vf in enumerate(video_files):
        cap = cv2.VideoCapture(vf)
        if not cap.isOpened():
            print(f"Warning: cannot open '{vf}', skipping.", file=sys.stderr)
            cap.release()
            continue

        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        if x2 > width or y2 > height or x1 < 0 or y1 < 0:
            print(
                f"Warning: rect {x1},{y1},{x2},{y2} exceeds video "
                f"'{os.path.basename(vf)}' dimensions {width}x{height}, skipping.",
                file=sys.stderr,
            )
            cap.release()
            continue

        if writer is None:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))
            if not writer.isOpened():
                print("Error: failed to open output video writer.", file=sys.stderr)
                cap.release()
                sys.exit(1)

        frame_count = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            cropped = frame[y1:y2, x1:x2]
            writer.write(cropped)
            frame_count += 1

        print(f"  [{idx + 1}/{len(video_files)}] {os.path.basename(vf)}: {frame_count} frames")
        total_frames += frame_count
        cap.release()

    if writer is not None:
        writer.release()

    if total_frames == 0:
        print("No frames processed.", file=sys.stderr)
        sys.exit(1)

    print(f"Done: {total_frames} frames -> {output_path}")


if __name__ == "__main__":
    main()
