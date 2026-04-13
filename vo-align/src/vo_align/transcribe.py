"""faster-whisper wrapper with on-disk caching of word-level transcripts."""

from __future__ import annotations

import json
import logging
import os
import platform
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterable

log = logging.getLogger("vo_align.transcribe")

MODEL_CACHE_DIR = Path(os.path.expanduser("~/.cache/vo-align"))
DEFAULT_MODEL = "large-v3"


@dataclass
class Word:
    word: str
    start: float
    end: float
    probability: float


@dataclass
class Transcript:
    model: str
    language: str
    duration: float
    words: list[Word]

    def to_json(self) -> dict:
        return {
            "model": self.model,
            "language": self.language,
            "duration": self.duration,
            "words": [asdict(w) for w in self.words],
        }

    @classmethod
    def from_json(cls, data: dict) -> "Transcript":
        return cls(
            model=data["model"],
            language=data["language"],
            duration=data["duration"],
            words=[Word(**w) for w in data["words"]],
        )


def _pick_device_and_compute() -> tuple[str, str]:
    """Return (device, compute_type) appropriate for this machine.

    faster-whisper uses CTranslate2 which supports cpu and cuda only — there is
    no MPS backend. On Apple Silicon we run on CPU with int8 for speed.
    """
    try:
        import ctranslate2  # type: ignore

        cuda_count = ctranslate2.get_cuda_device_count()
    except Exception:
        cuda_count = 0

    if cuda_count > 0:
        return "cuda", "float16"

    machine = platform.machine().lower()
    if machine in {"arm64", "aarch64"} and platform.system() == "Darwin":
        # Apple Silicon: int8 is markedly faster than float32 on CPU.
        return "cpu", "int8"
    return "cpu", "int8"


def transcribe(
    audio_path: Path,
    project_dir: Path,
    model_name: str = DEFAULT_MODEL,
    progress: Callable[[str, float | None], None] | None = None,
    force: bool = False,
) -> Transcript:
    """Transcribe `audio_path` with word timestamps; cache as transcript.json.

    Args:
        audio_path: path to voiceover audio file.
        project_dir: folder where transcript.json will be cached.
        model_name: whisper model (default large-v3).
        progress: optional callback (message, fraction 0..1 or None).
        force: if True, ignore any existing cache.
    """
    cache_path = project_dir / "transcript.json"
    if not force and cache_path.exists():
        log.info("using cached transcript at %s", cache_path)
        if progress:
            progress("Loaded cached transcript", 1.0)
        return Transcript.from_json(json.loads(cache_path.read_text()))

    MODEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    device, compute_type = _pick_device_and_compute()
    log.info(
        "loading faster-whisper model=%s device=%s compute=%s",
        model_name,
        device,
        compute_type,
    )
    if progress:
        progress(f"Loading {model_name} ({device}/{compute_type})", None)

    # Imported lazily — this is ~3GB of native deps.
    from faster_whisper import WhisperModel

    model = WhisperModel(
        model_name,
        device=device,
        compute_type=compute_type,
        download_root=str(MODEL_CACHE_DIR),
    )

    log.info("transcribing %s", audio_path)
    if progress:
        progress("Transcribing audio", 0.0)

    segments_iter, info = model.transcribe(
        str(audio_path),
        word_timestamps=True,
        vad_filter=False,
    )
    total = float(info.duration) if info.duration else 0.0
    words: list[Word] = []

    # segments_iter is a generator — consume it so we get progress updates.
    for seg in segments_iter:
        if seg.words:
            for w in seg.words:
                words.append(
                    Word(
                        word=(w.word or "").strip(),
                        start=float(w.start),
                        end=float(w.end),
                        probability=float(getattr(w, "probability", 0.0) or 0.0),
                    )
                )
        if progress and total > 0:
            frac = min(1.0, (seg.end or 0.0) / total)
            progress(f"Transcribing ({int(frac * 100)}%)", frac)

    transcript = Transcript(
        model=model_name,
        language=info.language,
        duration=total,
        words=words,
    )
    cache_path.write_text(json.dumps(transcript.to_json(), indent=2))
    log.info("cached transcript to %s (%d words)", cache_path, len(words))
    if progress:
        progress("Transcription complete", 1.0)
    return transcript
