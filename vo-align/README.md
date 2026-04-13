# vo-align

Local web app that takes a voiceover, a script, and one image per script line,
and renders an MP4 where each image is shown for exactly the duration its line
is spoken.

## How it works

1. **Transcribe** the voiceover with `faster-whisper` (`large-v3`, word-level
   timestamps). The result is cached in the project folder as
   `transcript.json` so subsequent renders are instant.
2. **Align** each script line to a span of transcript words via
   `rapidfuzz.fuzz.partial_ratio_alignment`, advancing a cursor so alignment
   is monotonic (line N+1 cannot start before line N ends).
3. **Render** via an `ffmpeg` concat-demuxer: each image is shown from its
   line's start time to the next line's start time; the last line runs to the
   audio end. Line 1's image covers any leading silence from `t=0`.

## Project folder layout

```
my-episode/
  voiceover.mp3           # or voiceover.wav (exactly one)
  script.txt              # one scripted line per line; "1." / "01 -" prefixes stripped; blank lines ignored
  images/
    001.png               # or .jpg / .jpeg; filenames sorted numerically
    002.png
    ...
```

The script line count (after stripping blanks) must equal the number of images.

## Install

Requires Python 3.11+, [`uv`](https://docs.astral.sh/uv/), and `ffmpeg` on
`PATH` (`brew install ffmpeg` or `apt install ffmpeg`).

```bash
cd vo-align
uv sync
```

The first transcription will download the whisper `large-v3` model (~3 GB) to
`~/.cache/vo-align/`.

### Device selection

`faster-whisper` uses CTranslate2, which has `cpu` and `cuda` backends only —
there is **no** MPS backend. On Apple Silicon the app runs on CPU with `int8`
(markedly faster than `float32` CPU).  On NVIDIA GPUs it uses `cuda` with
`float16`.

## Usage — web UI

```bash
uv run vo-align
```

Open <http://localhost:8765>, drag your project folder (or paste an absolute
path) into the UI, validate, hit **Render**, and watch progress stream live.
On completion you'll get an inline preview player, a download button, and a
"Reveal in folder" button that opens the project folder in your OS file
manager (`open` on macOS, `explorer` on Windows, `xdg-open` on Linux).

> **Note on drag-and-drop:** browsers do not expose absolute paths for
> dragged folders for security reasons. The UI reads the top-level folder
> name from the drop event and asks you to confirm/paste the absolute path.

## Usage — CLI

The pipeline is also runnable directly, which is what I use for debugging:

```bash
cd vo-align
uv run python -m vo_align.pipeline /path/to/my-episode
uv run python -m vo_align.pipeline /path/to/my-episode --force-transcribe
uv run python -m vo_align.pipeline /path/to/my-episode --model medium
```

Outputs written into the project folder:

| File | Description |
| --- | --- |
| `transcript.json` | Cached word-level whisper transcript |
| `alignment.json` | Per-line alignment with start/end/display times and match scores |
| `_concat.txt` | ffmpeg concat-demuxer input (handy for debugging) |
| `final.mp4` | The rendered video |
| `vo-align.log` | Full log for the run |

## Troubleshooting

- **"ffmpeg not found on PATH"** — install ffmpeg (`brew install ffmpeg` /
  `apt install ffmpeg`) and re-run.
- **"script has N lines but images/ has M files"** — the count must match
  exactly after blank lines are dropped and numbering like `1.` / `01 -` is
  stripped. Check `script.txt`.
- **Bad alignment on noisy audio** — open `alignment.json` and look at the
  `score` field per line. If a line scored below ~70 the match is probably
  wrong; edit the script line to match what's actually spoken and re-run
  (transcription is cached, so it's instant).
- **Force re-transcribe** — tick the box in the UI, or pass
  `--force-transcribe` on the CLI.

## Architecture

```
src/vo_align/
  transcribe.py   # faster-whisper wrapper + JSON cache
  align.py        # script parsing + rapidfuzz monotonic alignment
  render.py       # ffmpeg concat-demuxer subprocess + progress parsing
  pipeline.py     # validate → transcribe → align → render + CLI entry
  main.py         # FastAPI app + SSE progress stream
static/
  index.html      # single-page UI, Tailwind CDN, vanilla JS
```

Progress streaming: the pipeline takes a `progress(msg, fraction)` callback.
The CLI prints it; the web layer routes it into a per-job event queue that
an SSE endpoint drains via `text/event-stream`.
