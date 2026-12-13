"""HTTP + WebSocket surface. The contract is TDR.md § 7 — do not drift from it."""
from __future__ import annotations

import asyncio
import json
import logging
from typing import List, Optional

import cv2
import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile, WebSocket
from fastapi.responses import StreamingResponse

from app import demo_scenario, state
from app.config import settings
from app.gallery_store import average_embeddings
from app.models_loader import models, resolve_device
from app.schemas import GraphResponse, WatchlistSubject, now_iso

log = logging.getLogger("prahari.api")
router = APIRouter()

MAX_UPLOAD_BYTES = 10 * 1024 * 1024


# --------------------------------------------------------------------- health

@router.get("/health")
async def health():
    status = state.pipeline.status()
    return {
        "status": "ok",
        "gpu": resolve_device() if models.can_run_live else "cpu/none",
        "fps": status["fps"],
        "mode": status["mode"],
        "mode_reason": status["reason"],
        "camera_id": status["camera_id"],
        "models": status["models"],
        "subjects_enrolled": len(state.gallery.entries),
        "ws_clients": state.bus.client_count,
        "timestamp": now_iso(),
    }


# ------------------------------------------------------------------ websocket

@router.websocket("/ws/events")
async def ws_events(websocket: WebSocket):
    await websocket.accept()
    async with state.bus.subscription() as queue:
        try:
            while True:
                message = await queue.get()
                await websocket.send_json(message)
        except Exception:  # noqa: BLE001 — client vanished; drop the subscription
            return


# ---------------------------------------------------------------------- graph

@router.get("/graph", response_model=GraphResponse)
async def get_graph():
    return state.graph.to_response()


# ------------------------------------------------------------------ watchlist

@router.get("/watchlist", response_model=List[WatchlistSubject])
async def list_watchlist():
    return state.gallery.list_subjects()


@router.delete("/watchlist/{subject_id}")
async def delete_subject(subject_id: str):
    if not state.gallery.delete(subject_id):
        raise HTTPException(status_code=404, detail=f"No such subject: {subject_id}")
    state.graph.remove_subject(subject_id)
    return {"status": "deleted", "subject_id": subject_id}


# --------------------------------------------------------------------- enroll

def _parse_associates(raw: str) -> List[str]:
    """Accepts a JSON array or a comma-separated list; both come from the UI."""
    raw = (raw or "").strip()
    if not raw:
        return []
    if raw.startswith("["):
        try:
            parsed = json.loads(raw)
            return [str(x).strip() for x in parsed if str(x).strip()]
        except json.JSONDecodeError:
            pass
    return [part.strip() for part in raw.split(",") if part.strip()]


async def _decode_image(upload: UploadFile) -> np.ndarray:
    content = await upload.read()
    if not content:
        raise HTTPException(status_code=400, detail=f"Empty image: {upload.filename}")
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f"Image too large: {upload.filename}")
    bgr = cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise HTTPException(status_code=400, detail=f"Not a decodable image: {upload.filename}")
    return bgr


@router.post("/enroll")
async def enroll(
    subject_id: str = Form(...),
    name: str = Form(...),
    threat_level: str = Form("low"),
    known_associates: str = Form(""),
    face_images: List[UploadFile] = File(default=[]),
    body_image: Optional[UploadFile] = File(default=None),
):
    """Enrollment (TDR.md § 6) — extract embeddings and write them to the gallery.

    This is what 'training' means in this project. No model is trained here.
    """
    subject_id = subject_id.strip()
    if not subject_id:
        raise HTTPException(status_code=400, detail="subject_id is required")
    if threat_level not in ("low", "medium", "high"):
        raise HTTPException(status_code=400, detail="threat_level must be low, medium or high")

    warnings: List[str] = []
    face_vec = None
    body_vec = None

    usable_faces = [f for f in face_images if f is not None and f.filename]
    if usable_faces:
        if models.face_app is None:
            warnings.append(
                "Face model not loaded - metadata saved without a face embedding "
                f"({models.errors.get('face', 'unavailable')})"
            )
        else:
            embeddings = []
            for upload in usable_faces:
                bgr = await _decode_image(upload)
                faces = await asyncio.to_thread(models.face_app.get, bgr)
                if not faces:
                    warnings.append(f"No face found in {upload.filename}")
                    continue
                largest = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]))
                embeddings.append(np.asarray(largest.normed_embedding))
            face_vec = average_embeddings(embeddings) if embeddings else None
            if face_vec is None and not warnings:
                warnings.append("No usable face embedding extracted")

    if body_image is not None and body_image.filename:
        if models.body_extractor is None:
            warnings.append(
                "Body ReID model not loaded - metadata saved without a body embedding "
                f"({models.errors.get('body', 'unavailable')})"
            )
        else:
            bgr = await _decode_image(body_image)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            try:
                body_vec = await asyncio.to_thread(models.embed_body, rgb)
            except Exception as exc:  # noqa: BLE001
                warnings.append(f"Body embedding failed: {exc}")

    associates = _parse_associates(known_associates)
    subject = state.gallery.upsert(
        subject_id=subject_id,
        name=name.strip() or subject_id,
        threat_level=threat_level,
        known_associates=associates,
        face_vec=face_vec,
        body_vec=body_vec,
    )

    state.graph.seed_subjects([subject])
    for associate in associates:
        state.graph.add_known_associate(subject_id, associate)
        state.graph.add_known_associate(associate, subject_id)
    state.graph.flush()

    return {
        "status": "enrolled",
        "subject_id": subject.subject_id,
        "has_face_vec": subject.has_face_vec,
        "has_body_vec": subject.has_body_vec,
        "known_associates": subject.known_associates,
        "warnings": warnings,
    }


# --------------------------------------------------------------------- stream

@router.get("/stream/{camera_id}")
async def stream(camera_id: str):
    """MJPEG of annotated frames (FRD.md § 3) — drop straight into an <img>."""
    boundary = b"--frame\r\n"
    waiting = cv2.imencode(".jpg", demo_scenario.placeholder("WAITING FOR FEED"))[1].tobytes()

    async def frames():
        last_seq = -1
        idle_ticks = 0
        while True:
            payload = state.pipeline.latest_frame_bytes
            seq = state.pipeline.frame_seq
            if payload and seq != last_seq:
                last_seq = seq
                idle_ticks = 0
            elif payload is None and idle_ticks % 20 == 0:
                payload = waiting  # keep the connection alive and say why it is blank
                idle_ticks += 1
            else:
                idle_ticks += 1
                await asyncio.sleep(0.02)
                continue

            yield boundary + b"Content-Type: image/jpeg\r\nContent-Length: " + str(
                len(payload)
            ).encode() + b"\r\n\r\n" + payload + b"\r\n"
            await asyncio.sleep(1.0 / max(settings.target_fps, 1.0))

    return StreamingResponse(
        frames(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store", "Pragma": "no-cache"},
    )


# -------------------------------------------------------------------- history

@router.get("/events/history")
async def events_history(
    limit: int = Query(50, ge=1, le=500),
    type: Optional[str] = Query(None, pattern="^(detection|alert|stats)$"),
):
    items = await asyncio.to_thread(state.store.fetch_recent, limit, type)
    return {"items": items, "limit": limit, "type": type}
