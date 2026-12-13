"""Process-wide singletons.

They live here rather than in main.py so the API routes can import them without
depending on the name of the entry module (and without a circular import).
"""
from __future__ import annotations

import logging

from app.config import settings
from app.event_bus import EventBus
from app.event_store import EventStore
from app.gallery_store import GalleryStore
from app.graph_store import GraphStore
from app.pipeline import Pipeline

log = logging.getLogger("prahari.state")

# The demo watchlist. Metadata only — no embeddings, so nothing can silently
# "match" a subject nobody enrolled. Run scripts/seed_demo.py with real photos
# to attach face vectors.
DEFAULT_WATCHLIST = [
    ("Subject_47", "Subject 47", "high", ["Subject_12"]),
    ("Subject_12", "Subject 12", "medium", ["Subject_47"]),
    ("Subject_99", "Subject 99", "low", []),
]

bus = EventBus()
gallery = GalleryStore(vec_path=settings.gallery_file, meta_path=settings.gallery_meta_file)
store = EventStore(settings.metadata_db)
graph = GraphStore(state_path=settings.graph_state_file)


def seed_default_watchlist() -> None:
    if gallery.entries:
        return
    for subject_id, name, threat, associates in DEFAULT_WATCHLIST:
        gallery.upsert(subject_id, name, threat, associates)
    log.info("seeded %d placeholder watchlist subjects (no embeddings)", len(DEFAULT_WATCHLIST))


seed_default_watchlist()
graph.seed_subjects(gallery.list_subjects())

pipeline = Pipeline(gallery=gallery, graph=graph, bus=bus, store=store)
