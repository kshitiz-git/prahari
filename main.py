"""PRAHARI backend entry point.

Run: uvicorn main:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import asyncio
import contextlib
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app import state
from app.api.routes import router
from app.config import settings

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("prahari")


@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("starting %s on port %s", settings.app_name, settings.port)
    task = asyncio.create_task(state.pipeline.start())
    try:
        yield
    finally:
        state.pipeline.stop()
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        state.graph.flush()
        state.store.close()
        log.info("shutdown complete")


app = FastAPI(title=settings.app_name, version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)


@app.get("/")
async def root():
    return {
        "service": settings.app_name,
        "docs": "/docs",
        "pipeline": state.pipeline.status(),
    }
