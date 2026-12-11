"""Entry point.  Run:  uvicorn server.app.main:app --host 0.0.0.0 --port 8000
Then open http://localhost:8000 in Chrome."""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket
from fastapi.staticfiles import StaticFiles

from .config import settings
from .session import Session
from .vad import SileroModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("main")

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["vad_model"] = SileroModel(settings.vad_model_path)     # load once, share across sessions
    state["active"] = 0
    log.info("VAD model loaded from %s", settings.vad_model_path)
    yield


app = FastAPI(title="Realtime Multimodal Voice Agent", lifespan=lifespan)


@app.get("/health")
async def health():
    return {"ok": True, "active_sessions": state.get("active", 0), "vad": settings.vad.__dict__}


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    session = Session(ws, state["vad_model"], settings)
    state["active"] += 1
    log.info("[%s] connected from %s", session.id, ws.client)
    try:
        await session.run()
    finally:
        state["active"] -= 1


# Serve the browser client from the same origin (must be mounted last).
app.mount("/", StaticFiles(directory=settings.client_dir, html=True), name="client")
