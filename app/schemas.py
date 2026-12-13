from __future__ import annotations

from datetime import datetime, timezone
from typing import List, Literal, Optional, Tuple

from pydantic import BaseModel, Field


BBox = Tuple[float, float, float, float]  # x, y, w, h
ThreatLevel = Literal["low", "medium", "high"]
Modality = Literal["face", "body", "none"]


def now_iso() -> str:
    """UTC timestamp in the exact format of the TDR contract: 2026-08-22T15:52:26Z."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


class DetectionEvent(BaseModel):
    """TDR.md § 7.2 — emitted per tracked person per update."""

    type: Literal["detection"] = "detection"
    camera_id: str
    track_id: int
    bbox: BBox
    identity: Optional[str] = None
    confidence: Optional[float] = None
    modality: Modality = "none"
    threat_level: Optional[ThreatLevel] = None
    timestamp: str = Field(default_factory=now_iso)


class AlertEvent(BaseModel):
    """TDR.md § 7.2 — emitted when a watchlist subject is matched."""

    type: Literal["alert"] = "alert"
    camera_id: str
    track_id: int
    identity: str
    confidence: float
    threat_level: ThreatLevel
    message: str
    # additive (not in the contract, but never breaks a contract-only client)
    subject_id: Optional[str] = None
    modality: Modality = "none"
    timestamp: str = Field(default_factory=now_iso)


class StatsEvent(BaseModel):
    """TDR.md § 7.2 — emitted every second for the KPI cards."""

    type: Literal["stats"] = "stats"
    camera_id: str
    people_in_frame: int
    watchlist_hits: int
    unknown_count: int
    fps: float
    # additive: the FRD asks for an "Alerts today" KPI card
    alerts_today: int = 0
    timestamp: str = Field(default_factory=now_iso)


class GraphNode(BaseModel):
    id: str
    label: str
    threat_level: ThreatLevel = "low"


class GraphEdge(BaseModel):
    from_id: str = Field(..., alias="from")
    to_id: str = Field(..., alias="to")
    relation: Literal["known_associate", "seen_together"] = "known_associate"

    model_config = {"populate_by_name": True}


class GraphResponse(BaseModel):
    nodes: List[GraphNode]
    edges: List[GraphEdge]


class WatchlistSubject(BaseModel):
    subject_id: str
    name: str
    threat_level: ThreatLevel = "low"
    known_associates: List[str] = []
    has_face_vec: bool = False
    has_body_vec: bool = False
    enrolled_at: Optional[str] = None
