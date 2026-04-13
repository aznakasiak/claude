"""Render an MP4 via ffmpeg concat demuxer."""

from __future__ import annotations

import logging
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

from .align import LineAlignment

log = logging.getLogger("vo_align.render")


class FFmpegError(RuntimeError):
    pass


@dataclass
class ImageClip:
    image_path: Path
    duration: float  # seconds


def check_ffmpeg() -> str:
    path = shutil.which("ffmpeg")
    if not path:
        raise FFmpegError(
            "ffmpeg not found on PATH. Install it (brew install ffmpeg / apt "
            "install ffmpeg) and retry."
        )
    return path


def _write_concat_file(clips: Sequence[ImageClip], concat_path: Path) -> None:
    """Write the ffmpeg concat-demuxer file.

    Per ffmpeg docs, the LAST entry must be duplicated without a duration so
    its final frame renders correctly. See:
    https://trac.ffmpeg.org/wiki/Slideshow
    """
    lines: list[str] = []
    for clip in clips:
        # Escape single quotes per concat demuxer rules.
        escaped = str(clip.image_path.resolve()).replace("'", r"'\''")
        lines.append(f"file '{escaped}'")
        lines.append(f"duration {clip.duration:.6f}")
    # Repeat the last file without a duration.
    if clips:
        escaped_last = str(clips[-1].image_path.resolve()).replace("'", r"'\''")
        lines.append(f"file '{escaped_last}'")
    concat_path.write_text("\n".join(lines) + "\n")


_PROGRESS_FRAME = re.compile(r"frame=\s*(\d+)")
_PROGRESS_TIME = re.compile(r"time=(\d+):(\d+):(\d+\.\d+)")


def render_video(
    clips: Sequence[ImageClip],
    audio_path: Path,
    output_path: Path,
    *,
    width: int = 1920,
    height: int = 1080,
    fps: int = 30,
    total_duration: float | None = None,
    progress: Callable[[str, float | None], None] | None = None,
) -> Path:
    """Render `clips` + `audio_path` → `output_path` via ffmpeg concat demuxer."""
    ffmpeg = check_ffmpeg()
    if not clips:
        raise FFmpegError("no image clips supplied")
    if not audio_path.exists():
        raise FFmpegError(f"audio not found: {audio_path}")

    concat_path = output_path.parent / "_concat.txt"
    _write_concat_file(clips, concat_path)

    vf = (
        f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,"
        f"setsar=1"
    )

    cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "info",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(concat_path),
        "-i",
        str(audio_path),
        "-vf",
        vf,
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-r",
        str(fps),
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-shortest",
        "-movflags",
        "+faststart",
        str(output_path),
    ]

    log.info("running ffmpeg: %s", " ".join(cmd))
    if progress:
        progress("Starting ffmpeg", 0.0)

    # Stream stderr for progress.
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )

    total_frames = int((total_duration or 0) * fps) if total_duration else 0
    tail: list[str] = []

    assert proc.stderr is not None
    for raw_line in proc.stderr:
        line = raw_line.rstrip()
        tail.append(line)
        if len(tail) > 40:
            tail.pop(0)

        if progress:
            fm = _PROGRESS_FRAME.search(line)
            tm = _PROGRESS_TIME.search(line)
            if fm and total_frames > 0:
                frame = int(fm.group(1))
                frac = min(1.0, frame / total_frames)
                progress(
                    f"Rendering video (frame {frame}/{total_frames})", frac
                )
            elif tm and total_duration:
                h, m, s = tm.groups()
                t = int(h) * 3600 + int(m) * 60 + float(s)
                frac = min(1.0, t / total_duration)
                progress(f"Rendering video ({int(frac*100)}%)", frac)

    rc = proc.wait()
    if rc != 0:
        raise FFmpegError(
            "ffmpeg failed (exit %d):\n%s" % (rc, "\n".join(tail))
        )

    # Clean up concat list — keep it for debugging? Leave it; it's tiny.
    log.info("render complete: %s", output_path)
    if progress:
        progress("Render complete", 1.0)
    return output_path


def clips_from_alignments(
    alignments: Sequence[LineAlignment],
    images: Sequence[Path],
) -> list[ImageClip]:
    if len(alignments) != len(images):
        raise ValueError(
            f"alignment count ({len(alignments)}) != image count ({len(images)})"
        )
    return [
        ImageClip(image_path=img, duration=max(0.05, a.display_end - a.display_start))
        for a, img in zip(alignments, images)
    ]
