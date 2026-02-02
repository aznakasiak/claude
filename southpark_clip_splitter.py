#!/usr/bin/env python3
"""
South Park Clip Splitter

A tool to split South Park episode videos into 3-second clips.
"""

import argparse
import subprocess
import os
import sys
from pathlib import Path


def get_video_duration(video_path: str) -> float:
    """Get the duration of a video in seconds using ffprobe."""
    cmd = [
        "ffprobe",
        "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        video_path
    ]

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        return float(result.stdout.strip())
    except subprocess.CalledProcessError as e:
        print(f"Error getting video duration: {e.stderr}", file=sys.stderr)
        sys.exit(1)
    except ValueError:
        print("Error: Could not parse video duration", file=sys.stderr)
        sys.exit(1)


def split_video(
    video_path: str,
    output_dir: str,
    clip_duration: float = 3.0,
    output_format: str = "mp4"
) -> list[str]:
    """
    Split a video into clips of specified duration.

    Args:
        video_path: Path to the input video file
        output_dir: Directory to save the clips
        clip_duration: Duration of each clip in seconds (default: 3)
        output_format: Output format for clips (default: mp4)

    Returns:
        List of paths to created clip files
    """
    video_path = os.path.abspath(video_path)
    output_dir = os.path.abspath(output_dir)

    if not os.path.exists(video_path):
        print(f"Error: Video file not found: {video_path}", file=sys.stderr)
        sys.exit(1)

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Get video duration
    total_duration = get_video_duration(video_path)
    print(f"Video duration: {total_duration:.2f} seconds")

    # Calculate number of clips
    num_clips = int(total_duration // clip_duration)
    if total_duration % clip_duration > 0:
        num_clips += 1  # Include the final partial clip

    print(f"Splitting into {num_clips} clips of {clip_duration} seconds each...")

    # Get base name for output files
    video_name = Path(video_path).stem

    created_clips = []

    for i in range(num_clips):
        start_time = i * clip_duration
        clip_num = str(i + 1).zfill(4)  # Zero-padded clip number
        output_path = os.path.join(output_dir, f"{video_name}_clip_{clip_num}.{output_format}")

        # FFmpeg command to extract clip
        cmd = [
            "ffmpeg",
            "-y",  # Overwrite output files
            "-i", video_path,
            "-ss", str(start_time),
            "-t", str(clip_duration),
            "-c:v", "libx264",  # Video codec
            "-c:a", "aac",      # Audio codec
            "-avoid_negative_ts", "make_zero",
            "-loglevel", "error",
            output_path
        ]

        try:
            subprocess.run(cmd, check=True)
            created_clips.append(output_path)
            print(f"  Created: {os.path.basename(output_path)} ({start_time:.1f}s - {min(start_time + clip_duration, total_duration):.1f}s)")
        except subprocess.CalledProcessError as e:
            print(f"  Error creating clip {clip_num}: {e}", file=sys.stderr)

    return created_clips


def main():
    parser = argparse.ArgumentParser(
        description="Split South Park episode videos into 3-second clips",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s episode.mp4
  %(prog)s episode.mp4 -o clips/
  %(prog)s episode.mp4 -d 5 -o clips/
  %(prog)s video.mkv -f webm
        """
    )

    parser.add_argument(
        "video",
        help="Path to the video file to split"
    )

    parser.add_argument(
        "-o", "--output",
        default="clips",
        help="Output directory for clips (default: ./clips)"
    )

    parser.add_argument(
        "-d", "--duration",
        type=float,
        default=3.0,
        help="Duration of each clip in seconds (default: 3)"
    )

    parser.add_argument(
        "-f", "--format",
        default="mp4",
        choices=["mp4", "webm", "mkv", "avi"],
        help="Output format (default: mp4)"
    )

    args = parser.parse_args()

    # Check if ffmpeg is available
    try:
        subprocess.run(["ffmpeg", "-version"], capture_output=True, check=True)
    except FileNotFoundError:
        print("Error: ffmpeg is not installed or not in PATH", file=sys.stderr)
        print("Install ffmpeg: https://ffmpeg.org/download.html", file=sys.stderr)
        sys.exit(1)

    print(f"South Park Clip Splitter")
    print(f"========================")
    print(f"Input: {args.video}")
    print(f"Output directory: {args.output}")
    print(f"Clip duration: {args.duration}s")
    print(f"Output format: {args.format}")
    print()

    clips = split_video(
        video_path=args.video,
        output_dir=args.output,
        clip_duration=args.duration,
        output_format=args.format
    )

    print()
    print(f"Done! Created {len(clips)} clips in '{args.output}'")


if __name__ == "__main__":
    main()
