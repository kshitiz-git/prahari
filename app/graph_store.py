"""Relationship graph (TDR.md § 7.3).

Two edge sources:
  known_associate — declared at enrollment
  seen_together   — co-occurrence, both people in the same frame window
"""
from __future__ import annotations

import json
import logging
import time
from collections import defaultdict
from pathlib import Path
from typing import DefaultDict, Dict, Iterable, List, Optional, Tuple

from app.schemas import GraphEdge, GraphNode, GraphResponse, WatchlistSubject

log = logging.getLogger("prahari.graph")

PERSIST_DEBOUNCE_SECONDS = 2.0


class GraphStore:
    def __init__(self, state_path: Optional[Path] = None) -> None:
        self.known_assoc: DefaultDict[str, List[str]] = defaultdict(list)
        self.seen_together: DefaultDict[Tuple[str, str], int] = defaultdict(int)
        self.subjects: Dict[str, WatchlistSubject] = {}
        self.state_path = state_path
        self._dirty = False
        self._last_persist = 0.0
        self._load_state()

    # ---------- mutations ----------

    def seed_subjects(self, subjects: Iterable[WatchlistSubject]) -> None:
        for subj in subjects:
            self.subjects[subj.subject_id] = subj
            for assoc in subj.known_associates:
                self.add_known_associate(subj.subject_id, assoc)
        self.flush()

    def add_known_associate(self, subject_id: str, associate_id: str) -> None:
        if not subject_id or not associate_id or subject_id == associate_id:
            return
        if associate_id not in self.known_assoc[subject_id]:
            self.known_assoc[subject_id].append(associate_id)
            self._mark_dirty()

    def remove_subject(self, subject_id: str) -> None:
        self.subjects.pop(subject_id, None)
        self.known_assoc.pop(subject_id, None)
        for src in list(self.known_assoc):
            self.known_assoc[src] = [a for a in self.known_assoc[src] if a != subject_id]
        for key in [k for k in self.seen_together if subject_id in k]:
            del self.seen_together[key]
        self._mark_dirty()
        self.flush()

    def add_seen_together(self, subject_a: str, subject_b: str) -> None:
        if not subject_a or not subject_b or subject_a == subject_b:
            return
        key = (subject_a, subject_b) if subject_a < subject_b else (subject_b, subject_a)
        self.seen_together[key] += 1
        self._mark_dirty()

    # ---------- reads ----------

    def to_response(self) -> GraphResponse:
        edges: List[GraphEdge] = []
        seen_pairs: set[Tuple[str, str]] = set()

        for src, assoc_list in self.known_assoc.items():
            for dst in assoc_list:
                pair = (src, dst) if src < dst else (dst, src)
                if pair in seen_pairs:  # associate links are mutual; draw one edge
                    continue
                seen_pairs.add(pair)
                edges.append(GraphEdge(**{"from": src, "to": dst, "relation": "known_associate"}))

        for (a, b), _count in self.seen_together.items():
            if (a, b) in seen_pairs:  # a declared association outranks co-occurrence
                continue
            seen_pairs.add((a, b))
            edges.append(GraphEdge(**{"from": a, "to": b, "relation": "seen_together"}))

        # every edge endpoint needs a node, or vis-network drops the edge
        nodes: Dict[str, GraphNode] = {
            subj.subject_id: GraphNode(
                id=subj.subject_id, label=subj.name, threat_level=subj.threat_level
            )
            for subj in self.subjects.values()
        }
        for edge in edges:
            for endpoint in (edge.from_id, edge.to_id):
                if endpoint not in nodes:
                    nodes[endpoint] = GraphNode(id=endpoint, label=endpoint, threat_level="low")

        return GraphResponse(nodes=list(nodes.values()), edges=edges)

    # ---------- persistence ----------

    def _mark_dirty(self) -> None:
        self._dirty = True
        # co-occurrence fires per frame; writing the file that often would thrash the disk
        if time.monotonic() - self._last_persist >= PERSIST_DEBOUNCE_SECONDS:
            self.flush()

    def flush(self) -> None:
        if not self._dirty or not self.state_path:
            return
        payload = {
            "seen_together": [
                {"a": a, "b": b, "count": count} for (a, b), count in self.seen_together.items()
            ],
            "known_assoc": {k: v for k, v in self.known_assoc.items() if v},
        }
        try:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            self.state_path.write_text(json.dumps(payload, indent=2))
            self._dirty = False
            self._last_persist = time.monotonic()
        except Exception as exc:  # noqa: BLE001
            log.warning("graph state not persisted: %s", exc)

    def _load_state(self) -> None:
        if not self.state_path or not self.state_path.exists():
            return
        try:
            data = json.loads(self.state_path.read_text())
        except Exception as exc:  # noqa: BLE001
            log.warning("graph state unreadable (%s); starting empty", exc)
            return
        for item in data.get("seen_together", []):
            a, b = item.get("a"), item.get("b")
            if not a or not b:
                continue
            key = (a, b) if a < b else (b, a)
            self.seen_together[key] = int(item.get("count", 0))
        for subject_id, assoc_list in data.get("known_assoc", {}).items():
            for assoc in assoc_list:
                if assoc not in self.known_assoc[subject_id]:
                    self.known_assoc[subject_id].append(assoc)
