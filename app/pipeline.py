"""The per-frame pipeline (TDR.md § 2).

capture -> detect -> track -> embed (face, then body) -> match -> emit -> update.

Two modes, one identical event contract:
  live  — real capture + YOLO + InsightFace + OSNet on the GPU
  demo  — the scripted scenario in app/demo_scenario.py, used when there is no
          camera or no weights, so the command center is never a blank screen.

All blocking work (capture, inference, JPEG encode) runs in a worker thread;
the event loop only ever hands out finished events.
"""
from __future__ import annotations

import asyncio
import logging
import time
from collections import defaultdict
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from app import demo_scenario
from app.config import settings
from app.event_bus import EventBus
from app.event_store import EventStore
from app.gallery_store import GalleryStore, l2_normalize
from app.graph_store import GraphStore
from app.models_loader import models, resolve_device
from app.schemas import AlertEvent, DetectionEvent, StatsEvent, now_iso

log = logging.getLogger("prahari.pipeline")

THREAT_COLORS = {"high": (60, 60, 235), "medium": (40, 150, 235), "low": (90, 190, 90)}
UNKNOWN_COLOR = (150, 150, 150)


class Pipeline:
    def __init__(
        self, gallery: GalleryStore, graph: GraphStore, bus: EventBus, store: EventStore
    ) -> None:
        self.gallery = gallery
        self.graph = graph
        self.bus = bus
        self.store = store

        self.running = False
        self.mode: str = "starting"
        self.mode_reason: str = ""
        self.latest_frame_bytes: Optional[bytes] = None
        self.frame_seq: int = 0
        self.fps: float = 0.0

        # identity cache per track: subject_id, confidence, modality, last verified (monotonic)
        self.identity_by_track: Dict[int, Tuple[Optional[str], Optional[float], str, float]] = {}
        self.track_consistency: Dict[int, Tuple[Optional[str], int]] = defaultdict(
            lambda: (None, 0)
        )
        self._alert_sent_at: Dict[Tuple[int, str], float] = {}
        self._alerts_today = 0
        self._alerts_today_checked = 0.0

    # ------------------------------------------------------------------ lifecycle

    async def start(self) -> None:
        self.running = True
        if settings.use_mock_pipeline:
            await self._run_demo("PRAHARI_USE_MOCK is set")
            return

        await asyncio.to_thread(models.load)
        if not models.can_run_live:
            await self._run_demo(f"person detector unavailable ({models.errors.get('detector', 'not loaded')})")
            return

        cap = await asyncio.to_thread(self._open_capture, settings.camera_source)
        if cap is None:
            await self._run_demo(f"camera source '{settings.camera_source}' could not be opened")
            return

        # only webcams get the blank-feed check: a video file may legitimately
        # open on a black fade-in, and rewinding it here would skip frames.
        blocked = not self._source_is_file() and await asyncio.to_thread(self._frames_are_blank, cap)
        if blocked:
            await asyncio.to_thread(cap.release)
            await self._run_demo(
                f"camera source '{settings.camera_source}' opens but returns blank frames "
                "— privacy shutter closed, or the OS camera permission is off"
            )
            return

        try:
            await self._run_live(cap)
        finally:
            await asyncio.to_thread(cap.release)

    def stop(self) -> None:
        self.running = False
        self.graph.flush()

    def status(self) -> Dict:
        return {
            "mode": self.mode,
            "reason": self.mode_reason,
            "fps": round(self.fps, 1),
            "camera_id": settings.camera_id,
            "camera_source": settings.camera_source,
            "frames": self.frame_seq,
            "models": models.status(),
        }

    # ------------------------------------------------------------------ live mode

    def _open_capture(self, source: str):
        src: object = int(source) if str(source).isdigit() else source
        cap = cv2.VideoCapture(src)  # type: ignore[arg-type]
        if not cap.isOpened():
            cap.release()
            return None
        return cap

    @staticmethod
    def _source_is_file() -> bool:
        source = str(settings.camera_source)
        return not source.isdigit() and "://" not in source

    @staticmethod
    def _frames_are_blank(cap, samples: int = 15) -> bool:
        """A blocked webcam still opens and still yields frames — black ones.

        Without this the server reports mode=live and the dashboard looks green
        while nothing can ever be detected. Sample a few frames after
        auto-exposure settles and refuse to call that 'live'.
        """
        frame = None
        for _ in range(samples):
            ok, frame = cap.read()
            if not ok:
                frame = None
        if frame is None:
            return True
        if float(frame.mean()) < 5.0:  # fully black feed
            return True

        # A blocked camera hands out the same placeholder image every time; a
        # real sensor never repeats a frame exactly, even pointing at a wall.
        first = frame.astype(np.int16)
        time.sleep(0.5)
        for _ in range(5):
            ok, frame = cap.read()
        return not ok or frame is None or int(np.abs(frame.astype(np.int16) - first).max()) == 0

    async def _run_live(self, cap) -> None:
        self.mode = "live"
        self.mode_reason = "camera + models ready"
        log.info("pipeline running LIVE on source %s", settings.camera_source)

        frame_budget = 1.0 / max(settings.target_fps, 1.0)
        last_stats = 0.0
        prev_frame_at = 0.0
        failures = 0

        while self.running:
            loop_start = time.monotonic()
            if prev_frame_at:
                self._update_fps(loop_start - prev_frame_at)
            prev_frame_at = loop_start
            ok, frame = await asyncio.to_thread(cap.read)
            if (not ok or frame is None) and self._source_is_file():
                # a video file simply ended — rewind so a rehearsal loops
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = await asyncio.to_thread(cap.read)
            if not ok or frame is None:
                failures += 1
                if failures >= 30:
                    await self._run_demo("camera stopped returning frames")
                    return
                await asyncio.sleep(0.1)
                continue
            failures = 0

            detections, jpeg = await asyncio.to_thread(self._process_frame, frame)
            self.latest_frame_bytes = jpeg
            self.frame_seq += 1

            await self._emit_frame_events(detections)

            now = time.monotonic()
            if now - last_stats >= settings.stats_interval_seconds:
                await self._emit_stats(detections)
                last_stats = now
                self.graph.flush()

            await asyncio.sleep(max(frame_budget - (time.monotonic() - loop_start), 0.001))

    def _process_frame(self, frame) -> Tuple[List[Dict], bytes]:
        """Runs in a worker thread: detect, track, match, annotate, encode."""
        tracked = self._detect_and_track(frame)
        detections: List[Dict] = []

        for track_id, bbox in tracked:
            subject_id, confidence, modality = self._identity_for_track(track_id, frame, bbox)
            confirmed = self._apply_consistency(track_id, subject_id)
            detections.append(
                {
                    "track_id": track_id,
                    "bbox": bbox,
                    "identity": confirmed,
                    "confidence": confidence if confirmed else None,
                    "modality": modality if confirmed else "none",
                    "threat_level": self._threat_level_for(confirmed),
                }
            )

        annotated = self._draw(frame, detections)
        ok, buffer = cv2.imencode(
            ".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), settings.jpeg_quality]
        )
        return detections, buffer.tobytes() if ok else b""

    def _detect_and_track(self, frame) -> List[Tuple[int, Tuple[float, float, float, float]]]:
        if models.detector is None:
            return []
        kwargs = dict(
            persist=True,
            classes=[0],
            conf=settings.detection_conf,
            verbose=False,
            device=resolve_device(),
        )
        if settings.tracker_cfg:
            kwargs["tracker"] = settings.tracker_cfg
        try:
            results = models.detector.track(frame, **kwargs)
        except Exception as exc:  # noqa: BLE001 — a tracker hiccup must not kill the feed
            log.warning("detector failed on a frame: %s", exc)
            return []

        out: List[Tuple[int, Tuple[float, float, float, float]]] = []
        if not results or results[0].boxes is None or results[0].boxes.id is None:
            return out
        boxes = results[0].boxes
        xyxy = boxes.xyxy.cpu().numpy()
        ids = boxes.id.cpu().numpy().astype(int)
        for (x1, y1, x2, y2), tid in zip(xyxy, ids):
            out.append(
                (int(tid), (float(x1), float(y1), float(x2 - x1), float(y2 - y1)))
            )
        return out

    def _identity_for_track(self, track_id: int, frame, bbox):
        """Embedding + matching only for new or stale tracks (TDR.md § 2)."""
        cached = self.identity_by_track.get(track_id)
        now = time.monotonic()
        if cached is not None:
            subject_id, confidence, modality, verified_at = cached
            fresh = now - verified_at < settings.reverify_seconds
            if fresh and subject_id is not None:
                return subject_id, confidence, modality

        subject_id, confidence, modality = self._match_identity(frame, bbox)
        self.identity_by_track[track_id] = (subject_id, confidence, modality, now)
        return subject_id, confidence, modality

    def _match_identity(self, frame, bbox):
        crop = self._crop(frame, bbox)
        if crop is None:
            return None, None, "none"

        # face first — the stronger signal (TDR.md § 5)
        if models.face_app is not None:
            try:
                faces = models.face_app.get(crop)
            except Exception as exc:  # noqa: BLE001
                log.debug("face analysis failed: %s", exc)
                faces = []
            if faces:
                face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]))
                face_px = float(face.bbox[2] - face.bbox[0])
                if face_px >= settings.min_face_px:
                    sid, score = self._cosine_best(face.normed_embedding, "face")
                    if score is not None and score >= settings.face_threshold:
                        return sid, round(float(score), 3), "face"

        # body fallback — used when the face is missing, small or covered
        if models.body_extractor is not None:
            try:
                rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                body_vec = l2_normalize(models.embed_body(rgb))
            except Exception as exc:  # noqa: BLE001
                log.debug("body ReID failed: %s", exc)
                body_vec = None
            if body_vec is not None:
                sid, score = self._cosine_best(body_vec, "body")
                if score is not None and score >= settings.body_threshold:
                    return sid, round(float(score), 3), "body"

        return None, None, "none"

    @staticmethod
    def _crop(frame, bbox):
        x, y, w, h = bbox
        img_h, img_w = frame.shape[:2]
        x1, y1 = max(int(x), 0), max(int(y), 0)
        x2, y2 = min(int(x + w), img_w), min(int(y + h), img_h)
        if x2 - x1 < 8 or y2 - y1 < 8:
            return None
        return frame[y1:y2, x1:x2]

    def _cosine_best(self, probe: np.ndarray, modality: str):
        """Cosine similarity against the whole gallery in one matrix multiply."""
        ids, matrix = self.gallery.matrix(modality)
        if matrix is None:
            return None, None
        vec = l2_normalize(probe)
        if vec is None or vec.shape[0] != matrix.shape[1]:
            return None, None
        scores = matrix @ vec
        best = int(np.argmax(scores))
        return ids[best], float(scores[best])

    def _apply_consistency(self, track_id: int, subject_id: Optional[str]) -> Optional[str]:
        """N consecutive agreeing frames before an identity is claimed (TDR.md § 10)."""
        prev_id, count = self.track_consistency[track_id]
        if subject_id is not None and subject_id == prev_id:
            count += 1
        else:
            prev_id, count = subject_id, 1
        self.track_consistency[track_id] = (prev_id, count)
        if subject_id is not None and count >= settings.consistent_frames:
            return subject_id
        return None

    # ------------------------------------------------------------------ demo mode

    async def _run_demo(self, reason: str) -> None:
        self.mode = "demo"
        self.mode_reason = reason
        log.warning("pipeline running in DEMO mode: %s", reason)

        frame_budget = 1.0 / max(settings.target_fps, 1.0)
        started = time.monotonic()
        last_stats = 0.0
        prev_frame_at = 0.0

        while self.running:
            loop_start = time.monotonic()
            if prev_frame_at:
                self._update_fps(loop_start - prev_frame_at)
            prev_frame_at = loop_start
            t = (loop_start - started) % demo_scenario.LOOP_SECONDS
            subject_ids = self._demo_subject_ids()
            people = demo_scenario.people_at(t, subject_ids)

            detections: List[Dict] = []
            for person in people:
                confirmed = self._apply_consistency(person.track_id, person.subject_id)
                detections.append(
                    {
                        "track_id": person.track_id,
                        "bbox": person.bbox,
                        "identity": confirmed,
                        "confidence": person.confidence if confirmed else None,
                        "modality": person.modality if confirmed else "none",
                        "threat_level": self._threat_level_for(confirmed),
                    }
                )

            frame = await asyncio.to_thread(
                demo_scenario.render, t, people, self._threat_level_for, self.fps
            )
            ok, buffer = cv2.imencode(
                ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), settings.jpeg_quality]
            )
            if ok:
                self.latest_frame_bytes = buffer.tobytes()
                self.frame_seq += 1

            await self._emit_frame_events(detections)

            now = time.monotonic()
            if now - last_stats >= settings.stats_interval_seconds:
                await self._emit_stats(detections)
                last_stats = now
                self.graph.flush()

            await asyncio.sleep(max(frame_budget - (time.monotonic() - loop_start), 0.001))

    def _demo_subject_ids(self) -> List[str]:
        """Prefer the seeded demo subjects, otherwise whoever is enrolled."""
        enrolled = list(self.gallery.entries.keys())
        preferred = [s for s in ("Subject_47", "Subject_12") if s in enrolled]
        for sid in enrolled:
            if sid not in preferred:
                preferred.append(sid)
        return preferred

    # ------------------------------------------------------------------ emitting

    async def _emit_frame_events(self, detections: List[Dict]) -> None:
        identities: List[str] = []
        for det in detections:
            event = DetectionEvent(
                camera_id=settings.camera_id,
                track_id=det["track_id"],
                bbox=det["bbox"],
                identity=det["identity"],
                confidence=det["confidence"],
                modality=det["modality"],
                threat_level=det["threat_level"],
            ).model_dump()
            await self._publish(event)

            if det["identity"]:
                identities.append(det["identity"])
                await self._maybe_alert(det)

        # co-occurrence: everyone identified in this frame is linked to everyone else
        for i in range(len(identities)):
            for j in range(i + 1, len(identities)):
                self.graph.add_seen_together(identities[i], identities[j])

    async def _maybe_alert(self, det: Dict) -> None:
        key = (det["track_id"], det["identity"])
        now = time.monotonic()
        last = self._alert_sent_at.get(key)
        if last is not None and now - last < settings.alert_cooldown_seconds:
            return
        self._alert_sent_at[key] = now

        threat = det["threat_level"] or "low"
        event = AlertEvent(
            camera_id=settings.camera_id,
            track_id=det["track_id"],
            identity=det["identity"],
            subject_id=det["identity"],
            confidence=det["confidence"] or 0.0,
            modality=det["modality"],
            threat_level=threat,
            message=f"Watchlist subject detected at {settings.camera_id}",
        ).model_dump()
        await self._publish(event)
        self._alerts_today += 1

    async def _emit_stats(self, detections: List[Dict]) -> None:
        hits = len([d for d in detections if d["identity"]])
        event = StatsEvent(
            camera_id=settings.camera_id,
            people_in_frame=len(detections),
            watchlist_hits=hits,
            unknown_count=max(len(detections) - hits, 0),
            fps=round(self.fps, 1),
            alerts_today=self._alerts_today_count(),
        ).model_dump()
        await self._publish(event)

    async def _publish(self, event: Dict) -> None:
        await self.bus.broadcast(event)
        await asyncio.to_thread(self.store.log, event)

    def _alerts_today_count(self) -> int:
        """Counted from the event log so a restart does not reset the KPI."""
        now = time.monotonic()
        if now - self._alerts_today_checked > 5.0:
            midnight = datetime.now(timezone.utc).replace(
                hour=0, minute=0, second=0, microsecond=0
            )
            since = midnight.isoformat().replace("+00:00", "Z")
            try:
                self._alerts_today = self.store.count_since("alert", since)
            except Exception as exc:  # noqa: BLE001
                log.debug("alerts_today query failed: %s", exc)
            self._alerts_today_checked = now
        return self._alerts_today

    # ------------------------------------------------------------------ helpers

    def _threat_level_for(self, identity: Optional[str]) -> Optional[str]:
        if not identity:
            return None
        entry = self.gallery.entries.get(identity)
        return entry.subject.threat_level if entry else None

    def _update_fps(self, frame_interval: float) -> None:
        """Wall-clock frames per second — the interval between frame starts, not
        the time spent inside one frame (which would report a wildly optimistic
        number whenever the loop is sleeping to hold the target rate)."""
        instant = 1.0 / max(frame_interval, 1e-6)
        self.fps = instant if self.fps == 0.0 else (self.fps * 0.9 + instant * 0.1)

    def _draw(self, frame, detections: List[Dict]):
        annotated = frame.copy()
        for det in detections:
            x, y, w, h = (int(v) for v in det["bbox"])
            color = THREAT_COLORS.get(det["threat_level"], UNKNOWN_COLOR)
            cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)
            label = f"ID {det['track_id']}"
            if det["identity"] and det["confidence"] is not None:
                label = f"{det['identity']}  {det['confidence']:.2f} {det['modality']}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(annotated, (x, max(y - th - 8, 0)), (x + tw + 8, max(y, th + 8)), color, -1)
            cv2.putText(annotated, label, (x + 4, max(y - 5, th)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (15, 15, 15), 1, cv2.LINE_AA)
        cv2.putText(annotated, now_iso(), (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (200, 200, 200), 1, cv2.LINE_AA)
        return annotated
