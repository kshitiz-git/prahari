# TDR — Technical Design Report (Project PRAHARI)

---

## 1. System Overview

PRAHARI is a single Python process that reads a video stream, runs a
per-frame inference pipeline on the local GPU, and pushes results to a React
frontend over HTTP and WebSocket. No component leaves localhost.

```
                         ┌─────────────────────────────────────────────┐
   Camera / video file ─►│  BACKEND (Python + FastAPI, RTX 4060)         │
                         │                                              │
                         │  1 Capture ─► 2 Detect ─► 3 Track ─►          │
                         │  4 Embed (face + body) ─► 5 Match ─►          │
                         │  6 Emit event ─► 7 Update graph/log           │
                         │                                              │
                         │  Serves: WebSocket /ws/events                 │
                         │          MJPEG    /stream/{camera_id}         │
                         │          REST     /enroll /watchlist /graph   │
                         └───────────────┬──────────────────────────────┘
                                         │  ws + http (localhost)
                         ┌───────────────▼──────────────────────────────┐
                         │  FRONTEND (React + Vite, browser)             │
                         │  Live feed · Detections · Alerts · Graph      │
                         └──────────────────────────────────────────────┘
```

---

## 2. Per-Frame Pipeline

Runs on every processed frame. Target: process at 10–15 FPS on the 4060 (we do
not need 30 FPS for a surveillance demo; drop frames if needed).

1. **Capture** — `cv2.VideoCapture` on an RTSP URL, a video file, or a webcam.
   Read one frame.
2. **Detect** — YOLOv8n/v11n, `person` class only, confidence ≥ 0.40. Returns
   person bounding boxes.
3. **Track** — Ultralytics `model.track(..., persist=True)` with ByteTrack or
   BoT-SORT. Assigns a stable `track_id` per person across frames.
4. **Embed** — for each tracked person crop:
   - **Face:** run InsightFace on the crop. If a face ≥ ~80 px is found,
     extract a 512-d ArcFace embedding.
   - **Body:** run OSNet on the full person crop to extract a body embedding.
     Always available; used as fallback when the face is missing or small.
5. **Match** — compare the probe embedding(s) against the gallery with cosine
   similarity (§ 5). Face match is preferred; body match is the fallback.
6. **Emit event** — build the event object (§ 7.2) and push it over
   `/ws/events`.
7. **Update** — append to the event log; update the relationship graph with
   co-occurrence edges (people seen together in the same frame window).

To keep latency down, run embedding + matching only on **new or unconfirmed**
track IDs, not on every track every frame. Once a track is confidently matched,
cache the identity on the `track_id` and re-verify every N seconds.

---

## 3. Two-Layer Camera Design

Face recognition needs roughly **80–100 px of face width**. A wide crowd shot
gives 15–20 px per face, so identification there is physically impossible — no
model fixes missing pixels. Design around it:

- **Layer 1 — Wide camera:** detect + count + track only. Output: "47 subjects,
  3 flagged by movement." No identity claims.
- **Layer 2 — Choke-point camera:** close-range, one or two people in frame.
  This is where face recognition and body ReID run for identification.

State this in the pitch. A pitch that claims "we identify 400 faces at once"
loses credibility with any domain-aware judge.

---

## 4. Models (summary — full detail in `MODELS.md`)

| Stage | Model | Package | Output |
|---|---|---|---|
| Person detect | YOLOv8n / v11n | `ultralytics` | person bboxes |
| Track | ByteTrack / BoT-SORT | `ultralytics` (built in) | `track_id` per person |
| Face detect + embed | InsightFace `buffalo_l` | `insightface` | 512-d face embedding |
| Body embed (ReID) | OSNet `osnet_ain_x1_0` | `torchreid` | body embedding |

All pre-trained. Nothing is trained here.

---

## 5. Matching Logic

The gallery holds enrolled embeddings. A probe is an embedding from the live
feed. Match = highest cosine similarity above a threshold.

```python
# cosine similarity, both vectors L2-normalized
score = probe_vec @ gallery_vec        # dot product of unit vectors
```

Starting thresholds (*tune on validation*):

| Modality | Threshold | Notes |
|---|---|---|
| Face (ArcFace 512-d) | **≥ 0.50–0.60** | Strong signal. Above this = confident match. |
| Body (OSNet) | **≥ 0.70** | Weaker signal. Raise the bar to avoid false matches. |

Rules:

- Prefer a face match. Use a body match only when no face is available.
- Report the score to the operator every time. Never show a bare "MATCH"
  without the number.
- Below threshold → "Unknown subject," still tracked and counted.
- Body ReID degrades if the subject fully changes clothes. It is reliable for
  the demo case (face covered by mask/hood, same outfit), not for outfit
  changes. Say this honestly.

For a watchlist of tens to a few hundred subjects, **numpy cosine over the
gallery matrix is enough** — no index needed. Use FAISS only if the gallery
grows large, or Qdrant if you want persistence + metadata filtering + a "real
database" story for the pitch.

---

## 6. Enrollment (what "training" means here)

Enrollment builds the gallery. It runs the **same models** used at inference —
there is no separate training step.

Per subject:

1. Collect 1–5 watchlist photos (frontal, clear face). Optionally a short walk
   clip for the body embedding.
2. Run InsightFace on each photo → face embedding. Average the embeddings into
   one gallery vector (more stable than a single shot).
3. *(Optional)* Run OSNet on the walk clip → body embedding.
4. L2-normalize and store the vector(s) with metadata:
   `{subject_id, name, threat_level, known_associates[], enrolled_at}`.

That is the whole "training." It is a database insert. No gradient descent, no
epochs, no fine-tuning. If accuracy is poor, fix enrollment quality (better
photos, more angles), not "more training."

---

## 7. API Contract (backend ↔ frontend)

This is the integration boundary. The backend and the dashboard are built against it separately, then
wire together. Base URL: `http://localhost:8000`.

### 7.1 Endpoints

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Liveness check. Returns `{status, gpu, fps}`. |
| `GET` | `/stream/{camera_id}` | MJPEG stream of annotated frames (boxes drawn server-side). Use in an `<img>` tag. |
| `WS` | `/ws/events` | Real-time event stream (detections, matches, alerts). |
| `POST` | `/enroll` | Enroll a subject. Body: photos + metadata. |
| `GET` | `/watchlist` | List enrolled subjects + metadata. |
| `GET` | `/graph` | Current relationship graph: `{nodes[], edges[]}`. |
| `GET` | `/events/history?limit=N` | Recent events for the timeline. |

### 7.2 WebSocket event schema (`/ws/events`)

The frontend renders off these messages. Every message has a `type`.

```json
// type: "detection" — emitted per tracked person per update
{
  "type": "detection",
  "camera_id": "cam1",
  "track_id": 42,
  "bbox": [x, y, w, h],
  "identity": "Subject_47",      // or null if unknown
  "confidence": 0.83,             // cosine score, 0..1
  "modality": "face",             // "face" | "body" | "none"
  "threat_level": "high",         // from watchlist metadata, or null
  "timestamp": "2026-08-22T15:52:26Z"
}
```

```json
// type: "alert" — emitted when a watchlist subject is matched
{
  "type": "alert",
  "camera_id": "cam1",
  "track_id": 42,
  "identity": "Subject_47",
  "confidence": 0.83,
  "threat_level": "high",
  "message": "Watchlist subject detected at cam1",
  "timestamp": "2026-08-22T15:52:26Z"
}
```

```json
// type: "stats" — emitted every second for the KPI cards
{
  "type": "stats",
  "camera_id": "cam1",
  "people_in_frame": 6,
  "watchlist_hits": 1,
  "unknown_count": 5,
  "fps": 12.4,
  "timestamp": "2026-08-22T15:52:26Z"
}
```

### 7.3 Graph schema (`GET /graph`)

```json
{
  "nodes": [
    { "id": "Subject_47", "label": "Subject 47", "threat_level": "high" },
    { "id": "Subject_12", "label": "Subject 12", "threat_level": "medium" }
  ],
  "edges": [
    { "from": "Subject_47", "to": "Subject_12", "relation": "known_associate" },
    { "from": "Subject_47", "to": "Unknown_88",  "relation": "seen_together" }
  ]
}
```

Edges come from two sources: `known_associate` (enrolled manually with the
subject) and `seen_together` (co-occurrence — both appeared in the same frame
window during the session).

---

## 8. Storage

- **Gallery vectors:** in-memory numpy array at runtime; persisted to disk
  (`.npy` + a SQLite metadata table), or Qdrant if used.
- **Event log:** SQLite table, or Qdrant payloads. Enough for the timeline and
  the co-occurrence graph.
- **Media:** watchlist photos on local disk. No cloud storage.

Keep it simple. SQLite + numpy covers the whole demo. Qdrant is a pitch upgrade,
not a requirement.

---

## 9. Performance Budget (RTX 4060, 8 GB)

| Component | VRAM | Latency (GPU) |
|---|---|---|
| YOLOv8n/v11n | ~1–2 GB | ~5 ms/frame |
| InsightFace `buffalo_l` | ~1–1.5 GB | ~15 ms/face |
| OSNet `osnet_ain_x1_0` | ~0.5–1 GB | ~10 ms/crop |
| **Total** | **~3–4 GB** | fits 10–15 FPS with a few people in frame |

VRAM is not the constraint. The constraint is running embedding on too many
crops per frame — mitigate with the "match new/unconfirmed tracks only" rule
in § 2.

---

## 10. Failure Modes and Mitigations

| Failure | Cause | Mitigation |
|---|---|---|
| No face match at distance | Face < 80 px | Fall back to body ReID; identify only at the choke-point camera |
| False match | Threshold too low | Raise the threshold; require N consistent frames before alerting |
| Body ReID wrong after outfit change | Appearance model limitation | Scope the demo to "face covered, same outfit"; state the limit |
| FPS drops with a crowd | Embedding every track every frame | Match only new/unconfirmed tracks; cache identity on `track_id` |
| Demo Wi-Fi drops | Any network dependency | Keep camera, inference, and UI on localhost |
| Model weights won't download on venue Wi-Fi | Weights fetched at first run | Pre-download all weights the night before; cache locally |

---

## 11. Backend Package List

```
python >= 3.10
ultralytics            # YOLOv8/v11 + ByteTrack/BoT-SORT
insightface            # buffalo_l: SCRFD detector + ArcFace r50
onnxruntime-gpu        # InsightFace runtime
torch, torchvision     # CUDA build matching the driver
torchreid              # OSNet body ReID   (repo: KaiyangZhou/deep-person-reid)
opencv-python
numpy
fastapi
uvicorn[standard]
faiss-cpu              # optional; faiss-gpu if you want it on GPU
qdrant-client          # optional, only if using Qdrant
```

Verify the exact InsightFace model-zoo names and the OSNet weight tag at install
time — model zoo identifiers occasionally change. See `MODELS.md` for the
current names and download commands.
