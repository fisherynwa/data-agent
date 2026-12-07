"""Web app (FastAPI) and server entry point:
    uv run data-agent server.port=9000 llm.model=...
"""
from __future__ import annotations

import asyncio
import gzip
import json
import secrets
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import hydra
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse
from omegaconf import DictConfig, OmegaConf

from .pipeline import (
    SUPPORTED,
    PipelineResult,
    list_schemas,
    load_schema,
    load_verifier_prompt,
    make_model,
    run_pipeline,
)

# ============================================================================
# Web app
# ============================================================================
# FastAPI app.
#
# Multi-user model: every upload creates a session with an unguessable id that
# acts as an access token. Sessions live in memory with files on disk under
# server.data_dir, and are deleted after server.session_ttl_minutes. A bounded
# thread pool (server.max_concurrent_pipelines) runs pipelines; extra uploads
# queue. Progress streams to the browser over Server-Sent Events.
#
# Single-process by design. To scale out, move SessionStore to Redis/Postgres and
# the pool to a job queue. The API stays the same.

INDEX = Path(__file__).parent / "index.html"
_PLOTLY_GZ: bytes | None = None
TERMINAL = {"done", "rejected", "error"}


@dataclass
class Session:
    id: str
    dir: Path
    filename: str
    schema: str | None
    created: float = field(default_factory=time.time)
    status: str = "queued"          # queued | running | done | rejected | error
    events: list[dict] = field(default_factory=list)
    result: PipelineResult | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)

    def emit(self, event: dict) -> None:
        with self.lock:
            self.events.append({"id": len(self.events), "t": round(time.time() - self.created, 2), **event})

    def summary(self) -> dict[str, Any]:
        r = self.result
        return {
            "id": self.id, "filename": self.filename, "schema": self.schema, "status": self.status,
            "shape": list(r.raw.shape) if r and r.raw is not None else None,
            "checks": [c.to_dict() for c in r.checks] if r else [],
            "verdict": r.verdict.to_dict() if r and r.verdict else None,
            "processed_dtypes": r.processed.dtypes if r and r.processed else None,
            "has_profile": bool(r and r.processed),
            "n_charts": len(r.charts) if r else 0,
            "has_deck": bool(r and r.report_path and r.report_path.exists()),
            "timings": r.timings if r else {},
            "error": r.error if r else None,
        }


class SessionStore:
    def __init__(self, root: Path, ttl_s: float):
        self.root, self.ttl = root, ttl_s
        self._s: dict[str, Session] = {}
        self._lock = threading.Lock()
        root.mkdir(parents=True, exist_ok=True)

    def create(self, filename: str, schema: str | None) -> Session:
        self.cleanup()
        sid = secrets.token_urlsafe(16)
        d = self.root / sid
        d.mkdir()
        s = Session(sid, d, filename, schema)
        with self._lock:
            self._s[sid] = s
        return s

    def get(self, sid: str) -> Session:
        s = self._s.get(sid)
        if s is None:
            raise HTTPException(404, "session not found or expired")
        return s

    def cleanup(self) -> None:
        now = time.time()
        with self._lock:
            expired = [k for k, s in self._s.items() if now - s.created > self.ttl and s.status in TERMINAL]
            for k in expired:
                shutil.rmtree(self._s.pop(k).dir, ignore_errors=True)


def create_app(cfg: dict) -> FastAPI:
    srv = cfg["server"]
    store = SessionStore(Path(srv["data_dir"]), srv["session_ttl_minutes"] * 60)
    pool = ThreadPoolExecutor(max_workers=srv["max_concurrent_pipelines"], thread_name_prefix="pipeline")
    model = make_model(cfg["llm"])  # stateless client, safe to share across sessions
    llm = cfg["llm"]
    print(f"LLM preset '{llm['name']}': " + (f"verifier agent on ({llm['model']})" if model else
          "verifier agent OFF (no API key, or llm.enabled=false): verdicts from rules only"))
    load_verifier_prompt(cfg, None)  # fail at startup, not on the first upload
    max_bytes = srv["max_upload_mb"] * 1024 * 1024

    @asynccontextmanager
    async def lifespan(_app):
        yield
        pool.shutdown(wait=False, cancel_futures=True)

    app = FastAPI(title="data-agent", lifespan=lifespan)

    def work(s: Session, path: Path) -> None:
        s.status = "running"
        try:
            schema = load_schema(cfg["schemas_dir"], s.schema)
            s.result = run_pipeline(path, schema, cfg, model, emit=s.emit,
                                    report_dir=s.dir, filename=s.filename)
            if s.result.error:
                s.status = "error"
            elif s.result.verdict and s.result.verdict.status == "fail":
                s.status = "rejected"
            else:
                s.status = "done"
        except Exception as e:
            s.status = "error"
            s.emit({"type": "error", "message": f"{type(e).__name__}: {e}"})
        s.emit({"type": "end", "status": s.status})

    @app.get("/", response_class=HTMLResponse)
    def index():
        return FileResponse(INDEX)

    @app.get("/api/config")
    def public_config():
        return {"schemas": list_schemas(cfg["schemas_dir"]), "max_upload_mb": srv["max_upload_mb"],
                "formats": sorted(SUPPORTED), "agent_enabled": model is not None,
                "llm": cfg["llm"]["name"] if model else None}

    @app.post("/api/sessions")
    async def upload(file: UploadFile = File(...), schema_name: str = Form("")):
        suffix = Path(file.filename or "").suffix.lower()
        if suffix not in SUPPORTED:
            raise HTTPException(415, f"unsupported file type; use one of {sorted(SUPPORTED)}")
        if schema_name and schema_name not in list_schemas(cfg["schemas_dir"]):
            raise HTTPException(400, f"unknown schema '{schema_name}'")
        s = store.create(Path(file.filename).name, schema_name or None)
        path = s.dir / f"upload{suffix}"          # never trust the client's filename on disk
        size = 0
        with path.open("wb") as out:
            while chunk := await file.read(1 << 20):
                size += len(chunk)
                if size > max_bytes:
                    out.close()
                    shutil.rmtree(s.dir, ignore_errors=True)
                    raise HTTPException(413, f"file larger than {srv['max_upload_mb']} MB")
                out.write(chunk)
        s.emit({"type": "queued"})
        pool.submit(work, s, path)
        return {"session_id": s.id}

    @app.get("/api/sessions/{sid}")
    def get_session(sid: str):
        return store.get(sid).summary()

    @app.get("/api/sessions/{sid}/events")
    async def events(sid: str, request: Request):
        s = store.get(sid)
        start = int(request.headers.get("last-event-id", -1)) + 1

        async def stream():
            i = start
            while True:
                if await request.is_disconnected():
                    return
                with s.lock:
                    new = s.events[i:]
                for e in new:
                    yield f"id: {e['id']}\ndata: {json.dumps(e, default=str)}\n\n"
                    i += 1
                    if e["type"] == "end":
                        return
                await asyncio.sleep(0.25)

        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.get("/api/sessions/{sid}/profile", response_class=HTMLResponse)
    def profile(sid: str):
        r = store.get(sid).result
        if not r or not r.processed:
            raise HTTPException(404, "no data profile for this session")
        return HTMLResponse(r.processed.report_html)

    @app.get("/api/sessions/{sid}/charts")
    def charts(sid: str):
        r = store.get(sid).result
        return [c.to_dict() for c in r.charts] if r else []

    @app.get("/api/sessions/{sid}/report.pptx")
    def deck(sid: str):
        s = store.get(sid)
        if not s.result or not s.result.report_path or not s.result.report_path.exists():
            raise HTTPException(404, "no report for this session")
        return FileResponse(s.result.report_path, filename=f"{Path(s.filename).stem}_report.pptx",
                            media_type="application/vnd.openxmlformats-officedocument.presentationml.presentation")

    @app.get("/plotly.min.js")
    def plotly_js(request: Request):
        # Served from the installed plotly package: version-matched, works offline.
        global _PLOTLY_GZ
        if _PLOTLY_GZ is None:
            from plotly.offline import get_plotlyjs
            _PLOTLY_GZ = gzip.compress(get_plotlyjs().encode(), compresslevel=6)
        headers = {"Cache-Control": "public, max-age=86400"}
        if "gzip" in request.headers.get("accept-encoding", ""):
            return Response(_PLOTLY_GZ, media_type="application/javascript",
                            headers={**headers, "Content-Encoding": "gzip"})
        return Response(gzip.decompress(_PLOTLY_GZ), media_type="application/javascript", headers=headers)

    return app


# ============================================================================
# Entry point
# ============================================================================
# Web server entry point: `uv run data-agent server.port=9000 llm.model=...`

CONF_DIR = str(Path.cwd() / "conf")


@hydra.main(version_base="1.3", config_path=CONF_DIR, config_name="config")
def main(cfg: DictConfig) -> None:
    c = OmegaConf.to_container(cfg, resolve=True)
    uvicorn.run(create_app(c), host=c["server"]["host"], port=c["server"]["port"])
