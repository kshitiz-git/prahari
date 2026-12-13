"""Pre-download every model weight — run this on the venue Wi-Fi's better days.

    python scripts/download_weights.py

Each step is independent: a failure prints why and the script moves on, so a
missing torchreid does not stop you from getting the YOLO weights.
"""
from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEIGHTS_DIR = ROOT / "weights"
WEIGHTS_DIR.mkdir(exist_ok=True)

YOLO_URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt"
INSIGHTFACE_PACK = "buffalo_l"
OSNET_URL = "https://drive.google.com/uc?id=1SigwBE6mPdqiJMqhuIY4aqC7--5CsMal"


def download(url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  already there: {dest}")
        return dest
    print(f"  downloading {url}")
    urllib.request.urlretrieve(url, dest)
    print(f"  saved: {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
    return dest


def step_yolo() -> None:
    print("[1/3] YOLOv11n (person detection + tracking)")
    download(YOLO_URL, WEIGHTS_DIR / "yolo11n.pt")


def step_insightface() -> None:
    print(f"[2/3] InsightFace pack '{INSIGHTFACE_PACK}' (face detect + ArcFace embedding)")
    from insightface.app import FaceAnalysis

    app = FaceAnalysis(
        name=INSIGHTFACE_PACK, providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
    )
    app.prepare(ctx_id=0, det_size=(640, 640))
    print("  ready (cached under ~/.insightface)")


def step_osnet() -> None:
    print("[3/3] OSNet osnet_ain_x1_0 (body re-identification)")
    ckpt = WEIGHTS_DIR / "osnet_ain_x1_0_msmt17.pt"
    if ckpt.exists() and ckpt.stat().st_size > 0:
        print(f"  already there: {ckpt}")
        return
    # MSMT17-trained ReID weights. Without these torchreid silently falls back
    # to ImageNet features, which are useless for person matching.
    import gdown

    gdown.download(OSNET_URL, str(ckpt), quiet=False)
    print(f"  saved: {ckpt} ({ckpt.stat().st_size / 1e6:.1f} MB)")


def main() -> int:
    failures = []
    for step in (step_yolo, step_insightface, step_osnet):
        try:
            step()
        except Exception as exc:  # noqa: BLE001
            failures.append((step.__name__, f"{type(exc).__name__}: {exc}"))
            print(f"  FAILED: {exc}")
        print()

    if failures:
        print("incomplete — these still need weights:")
        for name, reason in failures:
            print(f"  {name}: {reason}")
        print("\nThe backend still runs: whatever is missing is reported by GET /health")
        print("and the pipeline falls back to the scripted demo feed.")
        return 1

    print(f"all weights ready under {WEIGHTS_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
