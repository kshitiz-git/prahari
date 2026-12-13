"""Loads the three pre-trained model families (TDR.md § 4).

Nothing here is trained. Every load is optional and failure-tolerant: if a
package or weight file is missing the bundle records *why* and the pipeline
falls back to demo mode instead of the server refusing to start.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Optional

if TYPE_CHECKING:  # numpy is only needed for the annotation
    import numpy as np

from app.config import settings

log = logging.getLogger("prahari.models")


def resolve_device() -> str:
    """'cuda' only when a CUDA-enabled torch actually sees a GPU.

    A CPU-only torch wheel with PRAHARI_DEVICE=cuda makes every torch model
    fail to load; auto-detection keeps the body ReID stage alive on such a box.
    """
    if settings.device != "auto":
        return settings.device
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception as exc:  # noqa: BLE001 - torch is optional
        log.warning("torch unavailable, falling back to CPU: %s", exc)
        return "cpu"


class ModelBundle:
    def __init__(self) -> None:
        self.detector: Optional[Any] = None
        self.face_app: Optional[Any] = None
        self.body_extractor: Optional[Any] = None
        self.errors: Dict[str, str] = {}
        self.loaded = False

    # ---------- individual loaders ----------

    def _load_detector(self) -> None:
        from ultralytics import YOLO  # heavy import, kept local

        self.detector = YOLO(settings.yolo_weights)

    def _load_face(self) -> None:
        try:
            # onnxruntime finds CUDA/cuDNN only after this: the DLLs live inside
            # torch's nvidia-* packages, not on PATH. Silently no-op on CPU.
            import onnxruntime

            onnxruntime.preload_dlls()
        except Exception as exc:  # noqa: BLE001 - CPU inference still works
            log.debug("onnxruntime CUDA preload skipped: %s", exc)

        from insightface.app import FaceAnalysis

        app = FaceAnalysis(
            name=settings.insightface_pack,
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        )
        app.prepare(ctx_id=0 if resolve_device() == "cuda" else -1, det_size=(640, 640))
        self.face_app = app

    def _load_body(self) -> None:
        try:  # torchreid on PyPI (>=0.2) nests everything under .reid
            from torchreid.reid.utils import FeatureExtractor
        except ImportError:  # deep-person-reid installed from source
            from torchreid.utils import FeatureExtractor

        path = settings.osnet_weights or ""
        if path and not Path(path).exists():
            # ImageNet features still work but match far worse than the ReID
            # checkpoint — say so instead of silently degrading accuracy.
            log.warning("OSNet ReID weights missing at %s — using ImageNet weights", path)
            path = ""

        self.body_extractor = FeatureExtractor(
            model_name="osnet_ain_x1_0",
            model_path=path,
            device=resolve_device(),
        )

    # ---------- public ----------

    def load(self) -> None:
        """Load everything that can be loaded. Never raises."""
        if self.loaded:
            return
        self.loaded = True

        for name, loader, enabled in (
            ("detector", self._load_detector, True),
            ("face", self._load_face, settings.enable_face),
            ("body", self._load_body, settings.enable_body_reid),
        ):
            if not enabled:
                self.errors[name] = "disabled by config"
                continue
            try:
                loader()
                log.info("model loaded: %s", name)
            except Exception as exc:  # noqa: BLE001 - any failure degrades, never crashes
                self.errors[name] = f"{type(exc).__name__}: {exc}"
                log.warning("model NOT loaded (%s): %s", name, exc)

    def embed_body(self, rgb) -> Optional["np.ndarray"]:
        """One OSNet vector as numpy — on GPU the extractor hands back a CUDA
        tensor, and numpy refuses to convert that. Every caller goes through
        here so the device never leaks into the callers."""
        if self.body_extractor is None:
            return None
        return self.body_extractor([rgb])[0].detach().cpu().numpy()

    @property
    def can_run_live(self) -> bool:
        """Live inference needs at least the person detector."""
        return self.detector is not None

    def status(self) -> Dict[str, Any]:
        return {
            "detector": self.detector is not None,
            "face": self.face_app is not None,
            "body_reid": self.body_extractor is not None,
            "errors": self.errors,
        }


models = ModelBundle()
