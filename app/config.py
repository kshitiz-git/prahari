"""Runtime configuration for PRAHARI backend.

Values come from environment variables; sane defaults provided for local dev.
Every knob is prefixed PRAHARI_ so nothing collides with system env vars.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


def _flag(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class Settings:
    app_name: str = "PRAHARI Backend"
    host: str = os.getenv("PRAHARI_HOST", "0.0.0.0")
    port: int = int(os.getenv("PRAHARI_PORT", "8000"))

    # capture
    camera_source: str = os.getenv("PRAHARI_CAMERA", "0")  # webcam index, file path or RTSP URL
    camera_id: str = os.getenv("PRAHARI_CAMERA_ID", "cam1")
    target_fps: float = float(os.getenv("PRAHARI_TARGET_FPS", "12"))
    jpeg_quality: int = int(os.getenv("PRAHARI_JPEG_QUALITY", "70"))

    # cadence
    stats_interval_seconds: float = float(os.getenv("PRAHARI_STATS_INTERVAL", "1"))
    alert_cooldown_seconds: float = float(os.getenv("PRAHARI_ALERT_COOLDOWN", "10"))

    # matching (TDR.md § 5 — tune on validation)
    detection_conf: float = float(os.getenv("PRAHARI_DET_CONF", "0.40"))
    face_threshold: float = float(os.getenv("PRAHARI_FACE_THRESHOLD", "0.55"))
    body_threshold: float = float(os.getenv("PRAHARI_BODY_THRESHOLD", "0.70"))
    consistent_frames: int = int(os.getenv("PRAHARI_CONSISTENT_FRAMES", "3"))
    min_face_px: int = int(os.getenv("PRAHARI_MIN_FACE_PX", "80"))
    reverify_seconds: float = float(os.getenv("PRAHARI_REVERIFY_SECONDS", "5"))

    # storage
    data_dir: Path = Path(os.getenv("PRAHARI_DATA_DIR", "data"))
    gallery_file: Path = Path(os.getenv("PRAHARI_GALLERY_FILE", "data/gallery.npz"))
    gallery_meta_file: Path = Path(os.getenv("PRAHARI_GALLERY_META", "data/gallery_meta.json"))
    graph_state_file: Path = Path(os.getenv("PRAHARI_GRAPH_STATE", "data/graph_state.json"))
    metadata_db: Path = Path(os.getenv("PRAHARI_METADATA_DB", "data/events.db"))
    watchlist_photos_dir: Path = Path(os.getenv("PRAHARI_WATCHLIST_DIR", "data/watchlist"))

    # models
    use_mock_pipeline: bool = _flag("PRAHARI_USE_MOCK", False)
    enable_body_reid: bool = _flag("PRAHARI_ENABLE_BODY_REID", True)
    enable_face: bool = _flag("PRAHARI_ENABLE_FACE", True)
    yolo_weights: str = os.getenv("PRAHARI_YOLO_WEIGHTS", "weights/yolo11n.pt")
    tracker_cfg: Optional[str] = os.getenv("PRAHARI_TRACKER_CFG", "bytetrack.yaml")
    insightface_pack: str = os.getenv("PRAHARI_INSIGHT_PACK", "buffalo_l")
    osnet_weights: Optional[str] = os.getenv(
        "PRAHARI_OSNET_WEIGHTS", "weights/osnet_ain_x1_0_msmt17.pt"
    )
    device: str = os.getenv("PRAHARI_DEVICE", "auto")  # auto | cuda | cpu

    cors_origins: str = os.getenv(
        "PRAHARI_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
    )

    def origins(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


settings = Settings()
settings.data_dir.mkdir(parents=True, exist_ok=True)
settings.gallery_file.parent.mkdir(parents=True, exist_ok=True)
settings.metadata_db.parent.mkdir(parents=True, exist_ok=True)
