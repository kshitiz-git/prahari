"""Scripted demo feed — a fixed rehearsal story, rendered frame by frame.

Why this exists: the demo must survive a missing camera, missing weights and a
dead venue Wi-Fi. This module synthesises the exact story the pitch tells —
normal feed, a watchlist subject appears, the face is covered, body ReID holds
the identity, a second subject joins and the graph links them — so every panel
of the command center has real data flowing through it.

Every frame it renders is stamped "SIMULATED FEED". This is a stand-in for a
camera, never a claim of live inference.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

FRAME_W, FRAME_H = 960, 540
LOOP_SECONDS = 44.0

BG = (26, 22, 18)          # BGR near-black, matches the operator dark theme
GRID = (48, 40, 32)
COLORS = {
    "high": (60, 60, 235),
    "medium": (40, 150, 235),
    "low": (90, 190, 90),
    None: (150, 150, 150),
}


@dataclass
class SimPerson:
    track_id: int
    bbox: Tuple[float, float, float, float]
    subject_id: Optional[str]
    confidence: Optional[float]
    modality: str  # "face" | "body" | "none"
    masked: bool


@dataclass
class _Actor:
    track_id: int
    subject_slot: Optional[int]   # index into the resolved watchlist ids, None = unknown
    enter: float
    leave: float
    x0: float
    x1: float
    y: float
    w: float
    h: float
    mask_from: Optional[float] = None
    face_conf: float = 0.0
    body_conf: float = 0.0


# The story. Times are seconds inside one 44 s loop.
_SCRIPT: List[_Actor] = [
    # a patrol that is always in frame and never matches anyone — the "normal feed"
    _Actor(track_id=51, subject_slot=None, enter=0.0, leave=44.0,
           x0=60, x1=820, y=250, w=78, h=210),
    # the watchlist subject: face match, then covers up and body ReID holds it
    _Actor(track_id=42, subject_slot=0, enter=8.0, leave=41.0,
           x0=780, x1=300, y=210, w=92, h=250,
           mask_from=20.0, face_conf=0.83, body_conf=0.74),
    # the associate: arrives while the first subject is still in frame
    _Actor(track_id=63, subject_slot=1, enter=27.0, leave=41.0,
           x0=120, x1=470, y=235, w=86, h=228,
           face_conf=0.71, body_conf=0.68),
    # a third subject who is NOT a declared associate of anyone — this is what
    # makes a live seen_together edge appear in the graph during the demo
    _Actor(track_id=77, subject_slot=2, enter=33.0, leave=44.0,
           x0=900, x1=640, y=280, w=70, h=190,
           face_conf=0.66, body_conf=0.64),
]

_CAPTIONS: List[Tuple[float, str]] = [
    (0.0, "Normal feed - detecting and counting only"),
    (8.0, "Subject entering choke point - running face recognition"),
    (13.0, "WATCHLIST MATCH on face"),
    (20.0, "Face covered - falling back to body re-identification"),
    (27.0, "Second watchlist subject in frame - link recorded"),
    (33.0, "Third subject joins - new seen-together link on the network graph"),
    (41.0, "Frame clear"),
]


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * max(0.0, min(1.0, t))


def _jitter(seed: float, amount: float = 2.5) -> float:
    return math.sin(seed * 7.3) * amount


def caption_at(t: float) -> str:
    text = _CAPTIONS[0][1]
    for start, value in _CAPTIONS:
        if t >= start:
            text = value
    return text


def people_at(t: float, subject_ids: List[str]) -> List[SimPerson]:
    """Who is in frame at loop-time t, and what the matcher would say about them."""
    people: List[SimPerson] = []
    for actor in _SCRIPT:
        if not (actor.enter <= t < actor.leave):
            continue
        progress = (t - actor.enter) / max(actor.leave - actor.enter, 0.001)
        x = _lerp(actor.x0, actor.x1, progress) + _jitter(t + actor.track_id)
        y = actor.y + _jitter(t * 0.7 + actor.track_id, 4.0)

        subject_id = None
        if actor.subject_slot is not None and actor.subject_slot < len(subject_ids):
            subject_id = subject_ids[actor.subject_slot]

        masked = actor.mask_from is not None and t >= actor.mask_from
        confidence: Optional[float] = None
        modality = "none"
        if subject_id:
            if masked:
                modality = "body"
                confidence = round(actor.body_conf + _jitter(t + actor.track_id, 0.015), 3)
            else:
                modality = "face"
                confidence = round(actor.face_conf + _jitter(t + actor.track_id, 0.02), 3)

        people.append(
            SimPerson(
                track_id=actor.track_id,
                bbox=(round(x, 1), round(y, 1), float(actor.w), float(actor.h)),
                subject_id=subject_id,
                confidence=confidence,
                modality=modality,
                masked=masked,
            )
        )
    return people


def _draw_background(frame: np.ndarray) -> None:
    frame[:] = BG
    cv2.line(frame, (0, 200), (FRAME_W, 200), GRID, 1)
    for i in range(0, FRAME_W, 80):
        cv2.line(frame, (i, 200), (int(i * 1.35) - 220, FRAME_H), GRID, 1)
    cv2.rectangle(frame, (0, 0), (FRAME_W, 200), (34, 29, 24), -1)


def _draw_person(frame: np.ndarray, person: SimPerson) -> None:
    x, y, w, h = (int(v) for v in person.bbox)
    body_top = y + int(h * 0.22)
    cv2.rectangle(frame, (x + 8, body_top), (x + w - 8, y + h), (78, 70, 62), -1)
    head_c = (x + w // 2, y + int(h * 0.12))
    cv2.circle(frame, head_c, max(int(h * 0.10), 6), (96, 88, 80), -1)
    if person.masked:
        cv2.rectangle(
            frame,
            (head_c[0] - int(h * 0.10), head_c[1] - 2),
            (head_c[0] + int(h * 0.10), head_c[1] + int(h * 0.09)),
            (40, 36, 32),
            -1,
        )


def render(t: float, people: List[SimPerson], threat_of, fps: float) -> np.ndarray:
    """Draw the simulated scene plus the same annotation the live path draws."""
    frame = np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)
    _draw_background(frame)

    for person in people:
        threat = threat_of(person.subject_id) if person.subject_id else None
        color = COLORS.get(threat, COLORS[None])
        _draw_person(frame, person)
        x, y, w, h = (int(v) for v in person.bbox)
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        label = f"ID {person.track_id}"
        if person.subject_id and person.confidence is not None:
            label = f"{person.subject_id}  {person.confidence:.2f} {person.modality}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(frame, (x, y - th - 8), (x + tw + 8, y), color, -1)
        cv2.putText(frame, label, (x + 4, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (15, 15, 15), 1,
                    cv2.LINE_AA)

    cv2.rectangle(frame, (0, 0), (FRAME_W, 30), (20, 17, 14), -1)
    cv2.putText(frame, "SIMULATED FEED - no camera attached", (12, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (70, 170, 250), 1, cv2.LINE_AA)
    cv2.putText(frame, f"{fps:.1f} FPS   t={t:04.1f}s", (FRAME_W - 190, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (170, 170, 170), 1, cv2.LINE_AA)

    cv2.rectangle(frame, (0, FRAME_H - 34), (FRAME_W, FRAME_H), (20, 17, 14), -1)
    cv2.putText(frame, caption_at(t), (12, FRAME_H - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (225, 225, 225), 1, cv2.LINE_AA)
    return frame


def placeholder(message: str) -> np.ndarray:
    """Shown on /stream before the first real frame exists."""
    frame = np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)
    frame[:] = BG
    (tw, _), _ = cv2.getTextSize(message, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
    cv2.putText(frame, message, ((FRAME_W - tw) // 2, FRAME_H // 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (120, 120, 120), 2, cv2.LINE_AA)
    return frame
