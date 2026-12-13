"""Enrol a subject straight from the webcam, then re-seed the gallery.

    python scripts/enroll_from_camera.py --subject-id Subject_47 --name "Subject 47" --threat-level high

Stand in front of the camera and stay still. The script keeps only frames that
actually contain a face, writes them to data/watchlist/<subject_id>/ (plus one
person crop under body/), adds the subject to manifest.json and then runs the
normal seed step, so enrollment goes through exactly the same code path as
scripts/seed_demo.py.

The backend holds the camera while it runs — stop it before using this.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import cv2  # noqa: E402

from app.config import settings  # noqa: E402
from app.models_loader import models  # noqa: E402


def open_camera() -> cv2.VideoCapture:
    source = settings.camera_source
    cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
    if not cap.isOpened():
        raise SystemExit(
            f"camera '{source}' will not open. The backend grabs it exclusively — "
            "stop uvicorn and try again."
        )
    return cap


def capture(subject_dir: Path, shots: int, gap: float) -> list[Path]:
    subject_dir.mkdir(parents=True, exist_ok=True)
    (subject_dir / "body").mkdir(exist_ok=True)

    cap = open_camera()
    saved: list[Path] = []
    try:
        for _ in range(10):  # let auto-exposure settle
            cap.read()

        print(f"\nlook at the camera. taking {shots} shots, {gap:.1f}s apart\n")
        attempts = 0
        while len(saved) < shots and attempts < shots * 4:
            attempts += 1
            ok, frame = cap.read()
            if not ok:
                print("  camera returned no frame, retrying")
                time.sleep(gap)
                continue

            faces = models.face_app.get(frame) if models.face_app else []
            if not faces:
                print("  no face in this frame — move closer / more light")
                time.sleep(gap)
                continue

            index = len(saved) + 1
            path = subject_dir / f"cam_{index}.jpg"
            cv2.imwrite(str(path), frame)
            saved.append(path)
            print(f"  [{index}/{shots}] saved {path.name}")

            if index == 1:
                _save_body_crop(frame, subject_dir / "body" / "cam_1.jpg")
            time.sleep(gap)
    finally:
        cap.release()
    return saved


def _save_body_crop(frame, dest: Path) -> None:
    """Full-body crop for the ReID vector; the whole frame would embed the room."""
    if models.detector is None:
        return
    result = models.detector.predict(frame, classes=[0], conf=settings.detection_conf, verbose=False)[0]
    if result.boxes is None or len(result.boxes) == 0:
        print("      (no person box — skipping the body shot)")
        return
    x1, y1, x2, y2 = max(result.boxes.xyxy.cpu().numpy(), key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
    crop = frame[int(y1):int(y2), int(x1):int(x2)]
    if crop.size:
        cv2.imwrite(str(dest), crop)
        print(f"      body crop -> {dest.name}")


def update_manifest(subject_id: str, name: str, threat_level: str, associates: list[str]) -> None:
    path = settings.watchlist_photos_dir / "manifest.json"
    manifest = json.loads(path.read_text()) if path.exists() else []
    for item in manifest:
        if item["subject_id"] == subject_id:
            item.update(name=name, threat_level=threat_level)
            if associates:
                item["known_associates"] = associates
            break
    else:
        manifest.append(
            {
                "subject_id": subject_id,
                "name": name,
                "threat_level": threat_level,
                "known_associates": associates,
            }
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2))
    print(f"\nmanifest updated -> {path}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Enrol a subject from the webcam")
    parser.add_argument("--subject-id", required=True)
    parser.add_argument("--name", default=None)
    parser.add_argument("--threat-level", default="high", choices=["low", "medium", "high"])
    parser.add_argument("--associates", default="", help="comma-separated subject ids")
    parser.add_argument("--shots", type=int, default=5)
    parser.add_argument("--gap", type=float, default=1.2, help="seconds between shots")
    args = parser.parse_args()

    print("loading models…")
    models.load()
    if models.face_app is None:
        raise SystemExit(f"face model unavailable: {models.errors.get('face', 'not loaded')}")

    subject_dir = settings.watchlist_photos_dir / args.subject_id
    saved = capture(subject_dir, args.shots, args.gap)
    if not saved:
        raise SystemExit("captured nothing with a face in it — nothing enrolled")

    associates = [a.strip() for a in args.associates.split(",") if a.strip()]
    update_manifest(args.subject_id, args.name or args.subject_id, args.threat_level, associates)

    import seed_demo  # same enrollment path as the manual flow

    sys.argv = ["seed_demo.py"]
    return seed_demo.main()


if __name__ == "__main__":
    raise SystemExit(main())
