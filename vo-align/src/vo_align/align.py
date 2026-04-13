"""Align script lines to word-level transcript spans via rapidfuzz."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Sequence

from rapidfuzz import fuzz

from .transcribe import Transcript, Word

log = logging.getLogger("vo_align.align")

# Pattern for leading numbering like "1.", "1)", "01 -", "1:", "(1)"
_NUMBER_PREFIX = re.compile(r"^\s*[\(\[]?\d+[\)\].:\-\s]+")
_NON_ALNUM = re.compile(r"[^a-z0-9\s]")
_WHITESPACE = re.compile(r"\s+")


@dataclass
class LineAlignment:
    index: int  # 0-based script line index
    text: str  # cleaned script text used for matching
    raw_text: str  # original script line
    start: float  # start time in seconds
    end: float  # end time in seconds (for line N, = start of line N+1 or audio end)
    display_start: float  # when the image actually starts on screen
    display_end: float  # when the image actually ends on screen
    word_start_idx: int
    word_end_idx: int
    score: float  # fuzzy match score (0..100)


def parse_script(script_text: str) -> list[str]:
    """Split script.txt into logical lines.

    - Blank lines are ignored.
    - Leading numbering like '1.', '01 -', '(3)' is stripped.
    - Returns the raw (display) text with numbering stripped, one entry per line.
    """
    out: list[str] = []
    for raw in script_text.splitlines():
        line = raw.rstrip()
        if not line.strip():
            continue
        line = _NUMBER_PREFIX.sub("", line).strip()
        if not line:
            continue
        out.append(line)
    return out


def _normalize(text: str) -> str:
    text = text.lower()
    text = _NON_ALNUM.sub(" ", text)
    text = _WHITESPACE.sub(" ", text).strip()
    return text


def _concat_words(words: Sequence[Word]) -> tuple[str, list[tuple[int, int]]]:
    """Return (normalized_text, list of (word_index, char_start_in_text)).

    The char_start map lets us convert a character index in the concatenated
    string back to the originating word index.
    """
    parts: list[str] = []
    char_to_word: list[tuple[int, int]] = []  # (char_offset, word_index)
    cursor = 0
    for i, w in enumerate(words):
        norm = _normalize(w.word)
        if not norm:
            continue
        if parts:
            cursor += 1  # the space we add between words
        char_to_word.append((cursor, i))
        parts.append(norm)
        cursor += len(norm)
    joined = " ".join(parts)
    return joined, char_to_word


def _char_to_word_index(char_pos: int, char_to_word: list[tuple[int, int]]) -> int:
    """Binary-search: which word contains this character position?"""
    if not char_to_word:
        return 0
    lo, hi = 0, len(char_to_word) - 1
    best = 0
    while lo <= hi:
        mid = (lo + hi) // 2
        if char_to_word[mid][0] <= char_pos:
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    return char_to_word[best][1]


def _find_span(
    query: str,
    haystack: str,
    search_from_char: int,
) -> tuple[int, int, float]:
    """Find the best span in haystack[search_from_char:] matching query.

    Returns (char_start, char_end, score). Uses Indel.opcodes on a sliding
    window around the best partial_ratio location.
    """
    window = haystack[search_from_char:]
    if not query or not window:
        return search_from_char, search_from_char, 0.0

    # partial_ratio_alignment returns the aligned window within the longer string.
    try:
        alignment = fuzz.partial_ratio_alignment(query, window)
    except Exception:
        alignment = None

    if alignment is None:
        return search_from_char, search_from_char + len(query), 0.0

    # rapidfuzz aligns (shorter, longer). We want the span *in haystack*.
    if len(query) <= len(window):
        dest_start = alignment.dest_start
        dest_end = alignment.dest_end
    else:
        # query longer than remaining haystack — clamp to end.
        dest_start = 0
        dest_end = len(window)

    abs_start = search_from_char + dest_start
    abs_end = search_from_char + dest_end
    score = float(alignment.score) if hasattr(alignment, "score") else float(
        fuzz.partial_ratio(query, window)
    )
    return abs_start, abs_end, score


def align_lines(
    transcript: Transcript,
    script_lines: list[str],
    audio_duration: float | None = None,
) -> list[LineAlignment]:
    """Align each script line to a span of transcript words.

    - Matching is monotonic: line N+1 cannot start before line N ends.
    - Image N displays from its own start to line N+1's start.
    - Line 1's display_start is 0 (cover any intro silence).
    - Last line's display_end is the audio duration.
    """
    if not script_lines:
        return []

    words = transcript.words
    if not words:
        raise ValueError("transcript has no words — cannot align")

    haystack, char_to_word = _concat_words(words)
    duration = audio_duration if audio_duration is not None else transcript.duration
    if duration <= 0 and words:
        duration = words[-1].end

    cursor_char = 0
    alignments: list[LineAlignment] = []

    for idx, raw_line in enumerate(script_lines):
        query = _normalize(raw_line)
        if not query:
            # Degenerate empty-after-normalize line — spread evenly from cursor.
            w_idx = _char_to_word_index(cursor_char, char_to_word)
            start = words[w_idx].start if w_idx < len(words) else duration
            alignments.append(
                LineAlignment(
                    index=idx,
                    text="",
                    raw_text=raw_line,
                    start=start,
                    end=start,
                    display_start=0.0,
                    display_end=0.0,
                    word_start_idx=w_idx,
                    word_end_idx=w_idx,
                    score=0.0,
                )
            )
            continue

        char_start, char_end, score = _find_span(query, haystack, cursor_char)

        # Map chars back to word indices.
        w_start = _char_to_word_index(char_start, char_to_word)
        # For the end, find the word whose start is <= (char_end - 1).
        w_end = _char_to_word_index(max(char_end - 1, char_start), char_to_word)
        if w_end < w_start:
            w_end = w_start

        start_time = words[w_start].start
        end_time = words[w_end].end

        log.debug(
            "line %d aligned words=%d..%d score=%.1f t=%.2f..%.2f '%s'",
            idx,
            w_start,
            w_end,
            score,
            start_time,
            end_time,
            raw_line[:60],
        )

        alignments.append(
            LineAlignment(
                index=idx,
                text=query,
                raw_text=raw_line,
                start=start_time,
                end=end_time,
                display_start=0.0,  # filled below
                display_end=0.0,
                word_start_idx=w_start,
                word_end_idx=w_end,
                score=score,
            )
        )

        # Advance cursor to just past this match so line N+1 starts after line N.
        if w_end + 1 < len(char_to_word):
            cursor_char = char_to_word[w_end + 1][0]
        else:
            cursor_char = len(haystack)

    # Enforce monotonic starts and compute display windows.
    # Line N's image displays from its start (or 0 for line 0) to line N+1's start.
    for i, a in enumerate(alignments):
        if i > 0 and a.start < alignments[i - 1].start:
            a.start = alignments[i - 1].start

    for i, a in enumerate(alignments):
        if i == 0:
            a.display_start = 0.0
        else:
            a.display_start = a.start

        if i + 1 < len(alignments):
            nxt = alignments[i + 1].start
            # Ensure strictly positive duration.
            if nxt <= a.display_start:
                nxt = a.display_start + 0.05
            a.display_end = nxt
        else:
            a.display_end = max(duration, a.display_start + 0.05)

    return alignments
