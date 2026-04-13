"""FastAPI app for vo-align: local web UI at http://localhost:8765."""

from __future__ import annotations

import asyncio
import json
import logging
import shutil
import subprocess
import sys
import threading
import time
import traceback
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import pipeline as _pipeline

log = logging.getLogger("vo_align.main")

APP_ROOT = Path(__file__).resolve().parent.parent.parent  # vo-align/
STATIC_DIR = APP_ROOT / "static"


# --- Job bookkeeping ---------------------------------------------------------


@dataclass
class Job:
    id: str
    project_dir: Path
    force_transcribe: bool = False
    status: str = "pending"  # pending | running | done | error
    message: str = ""
    fraction: float | None = None
    output: Optional[Path] = None
    error: Optional[str] = None
    events: list[dict] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    _cond: threading.Condition = field(default_factory=threading.Condition)

    def emit(self, kind: str, **payload) -> None:
        with self._cond:
            event = {"kind": kind, "ts": time.time(), **payload}
            self.events.append(event)
            self._cond.notify_all()

    def snapshot(self) -> dict:
        return {
            "id": self.id,
            "project_dir": str(self.project_dir),
            "status": self.status,
            "message": self.message,
            "fraction": self.fraction,
            "output": str(self.output) if self.output else None,
            "error": self.error,
        }


JOBS: dict[str, Job] = {}
JOBS_LOCK = threading.Lock()


def _new_job(project_dir: Path, force_transcribe: bool) -> Job:
    job = Job(
        id=uuid.uuid4().hex[:12],
        project_dir=project_dir,
        force_transcribe=force_transcribe,
    )
    with JOBS_LOCK:
        JOBS[job.id] = job
    return job


# --- Pipeline runner (threaded, wraps sync pipeline) -------------------------


def _run_job(job: Job) -> None:
    job.status = "running"
    job.emit("status", status="running", message="Starting")

    def progress_cb(msg: str, frac: float | None) -> None:
        job.message = msg
        job.fraction = frac
        job.emit("progress", message=msg, fraction=frac)

    try:
        out = _pipeline.run_pipeline(
            job.project_dir,
            force_transcribe=job.force_transcribe,
            progress=progress_cb,
        )
        job.output = out
        job.status = "done"
        job.message = "Render complete"
        job.fraction = 1.0
        job.finished_at = time.time()
        job.emit("done", output=str(out))
    except Exception as e:
        job.status = "error"
        job.error = str(e)
        job.finished_at = time.time()
        tb = traceback.format_exc()
        log.error("job %s failed: %s\n%s", job.id, e, tb)
        job.emit("error", error=str(e), traceback=tb)


# --- Request models ----------------------------------------------------------


class ValidateReq(BaseModel):
    project_dir: str


class RenderReq(BaseModel):
    project_dir: str
    force_transcribe: bool = False


# --- FastAPI app -------------------------------------------------------------


app = FastAPI(title="vo-align", version="0.1.0")


@app.on_event("startup")
async def _startup() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    log.info("vo-align starting on http://localhost:8765")


if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    idx = STATIC_DIR / "index.html"
    if not idx.exists():
        return HTMLResponse(
            "<h1>vo-align</h1><p>static/index.html not found</p>", status_code=500
        )
    return HTMLResponse(idx.read_text(encoding="utf-8"))


@app.post("/api/validate")
async def api_validate(req: ValidateReq) -> JSONResponse:
    try:
        layout = _pipeline.validate_project(Path(req.project_dir))
    except _pipeline.ValidationError as e:
        return JSONResponse({"ok": False, "error": str(e)}, status_code=400)
    except Exception as e:
        return JSONResponse({"ok": False, "error": str(e)}, status_code=500)

    # Estimate render time *very* roughly: transcription dominates. If a
    # cached transcript exists we only need to render; assume ~0.5x realtime.
    cached = (layout.root / "transcript.json").exists()
    ffmpeg_ok = shutil.which("ffmpeg") is not None
    return JSONResponse(
        {
            "ok": True,
            "summary": layout.summary(),
            "lines": layout.script_lines,
            "images": [p.name for p in layout.images],
            "transcript_cached": cached,
            "ffmpeg_available": ffmpeg_ok,
        }
    )


@app.post("/api/render")
async def api_render(req: RenderReq) -> JSONResponse:
    project_dir = Path(req.project_dir)
    try:
        _pipeline.validate_project(project_dir)
    except _pipeline.ValidationError as e:
        return JSONResponse({"ok": False, "error": str(e)}, status_code=400)

    job = _new_job(project_dir, req.force_transcribe)
    threading.Thread(target=_run_job, args=(job,), daemon=True).start()
    return JSONResponse({"ok": True, "job_id": job.id})


@app.get("/api/job/{job_id}")
async def api_job(job_id: str) -> JSONResponse:
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(404, "job not found")
    return JSONResponse(job.snapshot())


@app.get("/api/job/{job_id}/events")
async def api_job_events(job_id: str) -> StreamingResponse:
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(404, "job not found")

    async def event_stream():
        # Replay existing events first so late subscribers catch up.
        sent = 0
        loop = asyncio.get_event_loop()
        while True:
            def wait_for_more() -> list[dict]:
                with job._cond:
                    while len(job.events) <= sent and job.status not in ("done", "error"):
                        job._cond.wait(timeout=1.0)
                    return list(job.events[sent:])

            new_events = await loop.run_in_executor(None, wait_for_more)
            for ev in new_events:
                yield f"event: {ev['kind']}\ndata: {json.dumps(ev)}\n\n"
                sent += 1
            if job.status in ("done", "error") and sent >= len(job.events):
                break
        # Final sentinel
        yield "event: close\ndata: {}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/api/video")
async def api_video(path: str = Query(...)) -> FileResponse:
    """Serve a rendered MP4 by absolute path. Local-only app."""
    p = Path(path).resolve()
    if not p.exists() or not p.is_file():
        raise HTTPException(404, "file not found")
    if p.suffix.lower() != ".mp4":
        raise HTTPException(400, "not an mp4")
    return FileResponse(str(p), media_type="video/mp4")


@app.post("/api/reveal")
async def api_reveal(req: ValidateReq) -> JSONResponse:
    """Open the project folder in the OS file manager."""
    p = Path(req.project_dir).resolve()
    if not p.exists():
        return JSONResponse({"ok": False, "error": "path not found"}, status_code=404)

    if sys.platform == "darwin":
        cmd = ["open", str(p)]
    elif sys.platform.startswith("win"):
        cmd = ["explorer", str(p)]
    else:
        cmd = ["xdg-open", str(p)]

    try:
        subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except FileNotFoundError as e:
        return JSONResponse({"ok": False, "error": str(e)}, status_code=500)
    return JSONResponse({"ok": True})


# --- CLI entry point ---------------------------------------------------------


def run() -> None:
    """Entry point for `uv run vo-align`."""
    import uvicorn

    uvicorn.run(
        "vo_align.main:app",
        host="127.0.0.1",
        port=8765,
        log_level="info",
        reload=False,
    )


if __name__ == "__main__":
    run()
