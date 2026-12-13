"""The gallery: enrolled subjects + their embeddings (TDR.md § 6, § 8).

"Enrollment" is all that "training" means here — it is a database
write, not gradient descent. Vectors are L2-normalized on the way in so a match
is a plain dot product.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np

from app.schemas import WatchlistSubject, now_iso

log = logging.getLogger("prahari.gallery")


def l2_normalize(vec: Optional[np.ndarray]) -> Optional[np.ndarray]:
    if vec is None:
        return None
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm == 0.0:
        return None
    return arr / norm


def average_embeddings(vectors: Iterable[np.ndarray]) -> Optional[np.ndarray]:
    """Average several shots of the same subject into one stable vector."""
    normed = [v for v in (l2_normalize(v) for v in vectors) if v is not None]
    if not normed:
        return None
    return l2_normalize(np.mean(np.stack(normed), axis=0))


@dataclass
class GalleryEntry:
    subject: WatchlistSubject
    face_vec: Optional[np.ndarray]
    body_vec: Optional[np.ndarray]


class GalleryStore:
    """In-memory gallery with on-disk persistence (npz vectors without pickle + json metadata)."""

    def __init__(self, vec_path: Path, meta_path: Path) -> None:
        self.vec_path = vec_path
        self.meta_path = meta_path
        self.entries: Dict[str, GalleryEntry] = {}
        self._load()

    # ---------- persistence ----------

    def _load(self) -> None:
        meta: Dict = {}
        if self.meta_path.exists():
            try:
                meta = json.loads(self.meta_path.read_text())
            except Exception as exc:  # noqa: BLE001
                log.warning("gallery metadata unreadable (%s); starting empty", exc)
                meta = {}

        vecs: Dict = {}
        if self.vec_path.exists():
            try:
                vecs = self._read_vectors(self.vec_path)
            except Exception as exc:  # noqa: BLE001
                log.warning("gallery vectors unreadable (%s); metadata only", exc)
                vecs = {}
        legacy = self.vec_path.with_suffix(".npy")
        if not vecs and legacy.exists() and legacy != self.vec_path:
            log.warning("ignoring %s: the old pickle-based gallery format is no longer loaded; re-enroll subjects", legacy)
        if not isinstance(vecs, dict):
            vecs = {}

        for subject_id, item in meta.items():
            try:
                subject = WatchlistSubject(**item["subject"])
            except Exception as exc:  # noqa: BLE001
                log.warning("skipping bad gallery row %s: %s", subject_id, exc)
                continue
            row = vecs.get(subject_id, {}) if isinstance(vecs.get(subject_id), dict) else {}
            face_vec = l2_normalize(row.get("face_vec"))
            body_vec = l2_normalize(row.get("body_vec"))
            subject.has_face_vec = face_vec is not None
            subject.has_body_vec = body_vec is not None
            self.entries[subject_id] = GalleryEntry(subject, face_vec, body_vec)

        # vectors that lost their metadata row still deserve to load
        for subject_id, row in vecs.items():
            if subject_id in self.entries or not isinstance(row, dict):
                continue
            face_vec = l2_normalize(row.get("face_vec"))
            body_vec = l2_normalize(row.get("body_vec"))
            self.entries[subject_id] = GalleryEntry(
                WatchlistSubject(
                    subject_id=subject_id,
                    name=row.get("name", subject_id),
                    threat_level=row.get("threat_level", "low"),
                    known_associates=row.get("associates", []),
                    has_face_vec=face_vec is not None,
                    has_body_vec=body_vec is not None,
                ),
                face_vec,
                body_vec,
            )
        if self.entries:
            log.info("gallery loaded: %d subjects", len(self.entries))

    def _persist(self) -> None:
        meta = {sid: {"subject": e.subject.model_dump()} for sid, e in self.entries.items()}
        vecs = {
            sid: {
                "face_vec": e.face_vec,
                "body_vec": e.body_vec,
                "name": e.subject.name,
                "threat_level": e.subject.threat_level,
                "associates": e.subject.known_associates,
            }
            for sid, e in self.entries.items()
        }
        self.meta_path.parent.mkdir(parents=True, exist_ok=True)
        self.meta_path.write_text(json.dumps(meta, indent=2))
        self._write_vectors(self.vec_path, vecs)

    # Vectors are stored as plain float32 arrays in an .npz, never as a pickled object: np.load with
    # allow_pickle=True runs code from the file, so a tampered gallery file could take over the server.
    # Names, threat levels and associates live in the JSON metadata file.

    @staticmethod
    def _write_vectors(path: Path, vecs: Dict) -> None:
        ids = list(vecs)
        arrays = {"ids": np.array(ids, dtype=str)}
        for i, sid in enumerate(ids):
            for key, short in (("face_vec", "face"), ("body_vec", "body")):
                if vecs[sid].get(key) is not None:
                    arrays[f"{short}_{i}"] = np.asarray(vecs[sid][key], dtype=np.float32)
        tmp = path.with_name(path.stem + ".tmp.npz")
        np.savez(tmp, **arrays)
        tmp.replace(path)

    @staticmethod
    def _read_vectors(path: Path) -> Dict:
        with np.load(path, allow_pickle=False) as z:
            ids = [str(x) for x in z["ids"]]
            return {
                sid: {
                    "face_vec": z[f"face_{i}"] if f"face_{i}" in z.files else None,
                    "body_vec": z[f"body_{i}"] if f"body_{i}" in z.files else None,
                }
                for i, sid in enumerate(ids)
            }

    # ---------- mutations ----------

    def upsert(
        self,
        subject_id: str,
        name: str,
        threat_level: str,
        known_associates: List[str],
        face_vec: Optional[np.ndarray] = None,
        body_vec: Optional[np.ndarray] = None,
    ) -> WatchlistSubject:
        """Insert or update. A None vector KEEPS whatever was already enrolled —
        re-running enrollment for metadata must never wipe existing embeddings."""
        existing = self.entries.get(subject_id)
        face = l2_normalize(face_vec) if face_vec is not None else (existing.face_vec if existing else None)
        body = l2_normalize(body_vec) if body_vec is not None else (existing.body_vec if existing else None)

        subject = WatchlistSubject(
            subject_id=subject_id,
            name=name,
            threat_level=threat_level,  # type: ignore[arg-type]
            known_associates=known_associates,
            has_face_vec=face is not None,
            has_body_vec=body is not None,
            enrolled_at=existing.subject.enrolled_at if existing and existing.subject.enrolled_at else now_iso(),
        )
        self.entries[subject_id] = GalleryEntry(subject, face, body)
        self._persist()
        return subject

    def delete(self, subject_id: str) -> bool:
        if subject_id not in self.entries:
            return False
        del self.entries[subject_id]
        self._persist()
        return True

    # ---------- reads ----------

    def list_subjects(self) -> List[WatchlistSubject]:
        return [e.subject for e in self.entries.values()]

    def get_vectors(self) -> Dict[str, GalleryEntry]:
        return self.entries

    def matrix(self, key: str) -> tuple[List[str], Optional[np.ndarray]]:
        """Stacked gallery matrix for one modality -> (subject_ids, MxD matrix)."""
        ids: List[str] = []
        rows: List[np.ndarray] = []
        for sid, entry in self.entries.items():
            vec = entry.face_vec if key == "face" else entry.body_vec
            if vec is None:
                continue
            ids.append(sid)
            rows.append(vec)
        if not rows:
            return [], None
        return ids, np.stack(rows)
