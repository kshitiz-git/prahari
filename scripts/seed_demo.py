"""Seed / re-seed the PRAHARI watchlist gallery.

    python scripts/seed_demo.py                 # enrol everything under data/watchlist/
    python scripts/seed_demo.py --list          # show what is enrolled right now

Drop photos in:  data/watchlist/<subject_id>/*.jpg   (1-5 clear frontal shots)
Optional body shot: data/watchlist/<subject_id>/body/*.jpg

Metadata (names, threat levels, associates) comes from
data/watchlist/manifest.json — this script writes a starter manifest if none
exists. Enrollment is an UPSERT: it never deletes a subject and never wipes an
embedding it could not recompute.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from app.config import settings  # noqa: E402
from app.gallery_store import GalleryStore, average_embeddings  # noqa: E402
from app.graph_store import GraphStore  # noqa: E402
from app.models_loader import models  # noqa: E402

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

STARTER_MANIFEST = [
    {
        "subject_id": "Subject_47",
        "name": "Subject 47",
        "threat_level": "high",
        "known_associates": ["Subject_12"],
    },
    {
        "subject_id": "Subject_12",
        "name": "Subject 12",
        "threat_level": "medium",
        "known_associates": ["Subject_47"],
    },
    {
        "subject_id": "Subject_99",
        "name": "Subject 99",
        "threat_level": "low",
        "known_associates": [],
    },
]


def load_manifest(watchlist_dir: Path) -> List[dict]:
    manifest_path = watchlist_dir / "manifest.json"
    if manifest_path.exists():
        return json.loads(manifest_path.read_text())
    watchlist_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(STARTER_MANIFEST, indent=2))
    print(f"wrote starter manifest -> {manifest_path}")
    return STARTER_MANIFEST


def images_in(directory: Path) -> List[Path]:
    if not directory.is_dir():
        return []
    return sorted(p for p in directory.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)


def face_embedding(paths: List[Path]) -> tuple[Optional[np.ndarray], List[str]]:
    import cv2

    notes: List[str] = []
    if not paths:
        return None, notes
    if models.face_app is None:
        return None, [f"face model unavailable ({models.errors.get('face', 'not loaded')})"]

    vectors = []
    for path in paths:
        bgr = cv2.imread(str(path))
        if bgr is None:
            notes.append(f"unreadable: {path.name}")
            continue
        faces = models.face_app.get(bgr)
        if not faces:
            notes.append(f"no face detected: {path.name}")
            continue
        largest = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]))
        vectors.append(np.asarray(largest.normed_embedding))
    return average_embeddings(vectors), notes


def body_embedding(paths: List[Path]) -> tuple[Optional[np.ndarray], List[str]]:
    import cv2

    if not paths:
        return None, []
    if models.body_extractor is None:
        return None, [f"body model unavailable ({models.errors.get('body', 'not loaded')})"]

    vectors = []
    notes: List[str] = []
    for path in paths:
        bgr = cv2.imread(str(path))
        if bgr is None:
            notes.append(f"unreadable: {path.name}")
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        vectors.append(models.embed_body(rgb))
    return average_embeddings(vectors), notes


def main() -> int:
    parser = argparse.ArgumentParser(description="Seed the PRAHARI watchlist gallery")
    parser.add_argument("--list", action="store_true", help="list the current gallery and exit")
    parser.add_argument(
        "--no-models", action="store_true", help="metadata only, skip embedding extraction"
    )
    args = parser.parse_args()

    gallery = GalleryStore(vec_path=settings.gallery_file, meta_path=settings.gallery_meta_file)
    graph = GraphStore(state_path=settings.graph_state_file)

    if args.list:
        if not gallery.entries:
            print("gallery is empty")
            return 0
        print(f"{'subject_id':<16}{'name':<20}{'threat':<10}{'face':<6}{'body':<6}associates")
        for subject in gallery.list_subjects():
            print(
                f"{subject.subject_id:<16}{subject.name:<20}{subject.threat_level:<10}"
                f"{'yes' if subject.has_face_vec else '-':<6}"
                f"{'yes' if subject.has_body_vec else '-':<6}"
                f"{', '.join(subject.known_associates)}"
            )
        return 0

    watchlist_dir = settings.watchlist_photos_dir
    manifest = load_manifest(watchlist_dir)

    if not args.no_models:
        models.load()

    print(f"\nenrolling {len(manifest)} subjects from {watchlist_dir}\n")
    without_face = []

    for item in manifest:
        subject_id = item["subject_id"]
        subject_dir = watchlist_dir / subject_id
        face_paths = images_in(subject_dir)
        body_paths = images_in(subject_dir / "body")

        face_vec, face_notes = (None, []) if args.no_models else face_embedding(face_paths)
        body_vec, body_notes = (None, []) if args.no_models else body_embedding(body_paths)

        subject = gallery.upsert(
            subject_id=subject_id,
            name=item.get("name", subject_id),
            threat_level=item.get("threat_level", "low"),
            known_associates=item.get("known_associates", []),
            face_vec=face_vec,
            body_vec=body_vec,
        )
        graph.seed_subjects([subject])
        for associate in subject.known_associates:
            graph.add_known_associate(subject_id, associate)
            graph.add_known_associate(associate, subject_id)

        state = "face+body" if subject.has_body_vec and subject.has_face_vec else (
            "face" if subject.has_face_vec else ("body" if subject.has_body_vec else "METADATA ONLY")
        )
        print(f"  {subject_id:<16} photos={len(face_paths):<3} -> {state}")
        for note in face_notes + body_notes:
            print(f"      ! {note}")
        if not subject.has_face_vec:
            without_face.append(subject_id)

    graph.flush()
    print(f"\ngallery: {len(gallery.entries)} subjects -> {settings.gallery_file}")

    if without_face:
        print(
            "\nWARNING: no face embedding for: "
            + ", ".join(without_face)
            + "\n  These subjects can NEVER be matched by the live pipeline. Put 1-5 clear\n"
            f"  frontal photos in {watchlist_dir}/<subject_id>/ and re-run this script."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
