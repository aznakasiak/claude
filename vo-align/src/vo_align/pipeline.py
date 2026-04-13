"""Orchestration: validate → transcribe → align → render.

Also usable directly as a CLI:

    python -m vo_align.pipeline ./test-project
    python -m vo_align.pipeline ./test-project --force-transcribe
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Optional

from . import align as _align
from . import render as _render
from . import transcribe as _transcribe

log = logging.getLogger("vo_align.pipeline")

AUDIO_NAMES = ("voiceover.mp3", "voiceover.wav")
IMAGE_EXTS = (".png", ".jpg", ".jpeg")


@dataclass
class ProjectLayout:
    root: Path
    audio: Path
    script: Path
    images_dir: Path
    images: list[Path]
    script_lines: list[str]

    def summary(self) -> dict:
        return {
            "root": str(self.root),
            "audio": str(self.audio),
            "script": str(self.script),
            "images_dir": str(self.images_dir),
            "image_count": len(self.images),
            "line_count": len(self.script_lines),
        }


class ValidationError(RuntimeError):
    pass


def _sort_key(p: Path) -> tuple[int, str]:
    """Sort images naturally: numeric stem first, then alphabetical."""
    stem = p.stem
    try:
        return (0, f"{int(stem):020d}")
    except ValueError:
        return (1, stem.lower())


def validate_project(project_dir: Path) -> ProjectLayout:
    """Inspect `project_dir` and return a ProjectLayout or raise."""
    project_dir = project_dir.expanduser().resolve()
    if not project_dir.is_dir():
        raise ValidationError(f"not a directory: {project_dir}")

    audio_matches = [project_dir / name for name in AUDIO_NAMES if (project_dir / name).exists()]
    if not audio_matches:
        raise ValidationError(
            f"no voiceover found — expected one of {AUDIO_NAMES} in {project_dir}"
        )
    if len(audio_matches) > 1:
        raise ValidationError(
            f"multiple voiceover files found ({[p.name for p in audio_matches]}); keep exactly one"
        )
    audio = audio_matches[0]

    script = project_dir / "script.txt"
    if not script.exists():
        raise ValidationError(f"script.txt not found in {project_dir}")

    images_dir = project_dir / "images"
    if not images_dir.is_dir():
        raise ValidationError(f"images/ directory not found in {project_dir}")

    images = sorted(
        [p for p in images_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS and p.is_file()],
        key=_sort_key,
    )
    if not images:
        raise ValidationError(f"no images found in {images_dir}")

    script_text = script.read_text(encoding="utf-8")
    script_lines = _align.parse_script(script_text)
    if not script_lines:
        raise ValidationError("script.txt is empty after stripping blank lines")

    if len(script_lines) != len(images):
        raise ValidationError(
            f"script has {len(script_lines)} lines but images/ has {len(images)} files"
        )

    return ProjectLayout(
        root=project_dir,
        audio=audio,
        script=script,
        images_dir=images_dir,
        images=images,
        script_lines=script_lines,
    )


def setup_project_logging(project_dir: Path) -> logging.Handler:
    """Add a file handler for vo-align.log in the project folder.

    Returns the handler so callers can remove it later if they want.
    """
    log_path = project_dir / "vo-align.log"
    handler = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    )
    logging.getLogger("vo_align").addHandler(handler)
    return handler


ProgressCb = Callable[[str, Optional[float]], None]


def run_pipeline(
    project_dir: Path,
    *,
    force_transcribe: bool = False,
    model_name: str = _transcribe.DEFAULT_MODEL,
    progress: ProgressCb | None = None,
    output_name: str = "final.mp4",
) -> Path:
    """Run the full pipeline. Returns the output MP4 path."""
    layout = validate_project(project_dir)
    handler = setup_project_logging(layout.root)
    try:
        log.info("project validated: %s", layout.summary())
        if progress:
            progress(
                f"Validated: {len(layout.script_lines)} lines, "
                f"{len(layout.images)} images",
                0.0,
            )

        # 1. Transcribe (cached).
        def _t_progress(msg: str, frac: float | None) -> None:
            if progress:
                progress(msg, frac)

        transcript = _transcribe.transcribe(
            layout.audio,
            layout.root,
            model_name=model_name,
            progress=_t_progress,
            force=force_transcribe,
        )

        # 2. Align.
        if progress:
            progress("Aligning script lines", None)
        alignments = _align.align_lines(
            transcript,
            layout.script_lines,
            audio_duration=transcript.duration,
        )

        alignment_path = layout.root / "alignment.json"
        alignment_path.write_text(
            json.dumps([asdict(a) for a in alignments], indent=2)
        )
        log.info("wrote alignment to %s", alignment_path)

        # 3. Render.
        clips = _render.clips_from_alignments(alignments, layout.images)
        total_duration = sum(c.duration for c in clips)
        log.info("total render duration: %.2fs (%d clips)", total_duration, len(clips))

        output_path = layout.root / output_name
        _render.render_video(
            clips,
            layout.audio,
            output_path,
            total_duration=total_duration,
            progress=progress,
        )
        return output_path
    finally:
        logging.getLogger("vo_align").removeHandler(handler)
        handler.close()


def _cli_progress(msg: str, frac: float | None) -> None:
    if frac is None:
        print(f"[  ..%] {msg}", flush=True)
    else:
        print(f"[{int(frac * 100):3d}%] {msg}", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="vo-align.pipeline",
        description="Align images to voiceover script lines and render MP4.",
    )
    parser.add_argument("project_dir", type=Path, help="project folder")
    parser.add_argument(
        "--force-transcribe",
        action="store_true",
        help="ignore cached transcript.json",
    )
    parser.add_argument(
        "--model",
        default=_transcribe.DEFAULT_MODEL,
        help=f"whisper model (default {_transcribe.DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--output",
        default="final.mp4",
        help="output filename within project folder",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    try:
        out = run_pipeline(
            args.project_dir,
            force_transcribe=args.force_transcribe,
            model_name=args.model,
            progress=_cli_progress,
            output_name=args.output,
        )
    except (ValidationError, _render.FFmpegError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except Exception as e:
        logging.exception("pipeline failed")
        print(f"error: {e}", file=sys.stderr)
        return 1

    print(f"\nrendered: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
