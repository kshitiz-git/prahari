# RUNBOOK — running PRAHARI

---

## 0. Two modes — know which one you are in

| Mode | When | What you get |
|---|---|---|
| **live** | camera opens AND the YOLO detector loads | real inference on real frames |
| **demo** | no camera, or weights/packages missing, or `PRAHARI_USE_MOCK=true` | the scripted rehearsal in `app/demo_scenario.py` § 5, rendered as a video feed |

The backend **never refuses to start** because a model is missing — it drops to
demo mode and says why. Check which mode you are in:

```bash
curl http://localhost:8000/health
# -> {"mode":"live"|"demo", "mode_reason":"...", "models":{...}}
```

The UI states it too: a **SIMULATED FEED** badge in the top bar plus a banner,
and every simulated frame is stamped "SIMULATED FEED — no camera attached".
Never present demo mode as live inference.

---

## 1. Setup

### Backend — core (works on any machine, no GPU)

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows;  source .venv/bin/activate on Linux
pip install -r requirements.txt
```

That alone gives you a running server, the full API, and the demo feed.

### Backend — model stack (the RTX 4060 laptop only)

```bash
pip install -r requirements-ml.txt

# GPU build of torch — the plain wheel is CPU-only and caps you at ~10 fps.
# Stay on a cu12x channel; onnxruntime-gpu 1.22 links against CUDA 12 + cuDNN 9.
pip install "torch==2.13.0+cu126" "torchvision==0.28.0+cu126" \
    --index-url https://download.pytorch.org/whl/cu126

python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
python -c "from torchvision.ops import nms; import torch; b=torch.rand(4,4).cuda(); b[:,2:]+=b[:,:2]; print('nms ok', nms(b, torch.rand(4).cuda(), .5).shape)"
```

**Verified on Python 3.13.14** (Windows, 2026-08-23): insightface 1.0.1 and
torchreid 0.2.5 both have 3.13 wheels now, so the earlier 3.10–3.12 restriction
is gone.

Two traps that cost a full session — both fail *silently* into a green-looking
dashboard:

- **`torch` and `torchvision` must come from the same CUDA channel.** A CPU
  torchvision next to a CUDA torch makes `torchvision::nms` unavailable on the
  GPU, so the detector throws on **every frame** while `/health` still says
  `mode: live`. The second command above is the check.
- **Never let plain `onnxruntime` sit next to `onnxruntime-gpu`.** It shadows the
  GPU DLLs and InsightFace quietly runs on CPU. `pip uninstall onnxruntime` and
  reinstall `onnxruntime-gpu==1.22.0`.

### Frontend

```bash
cd web
npm install
```

---

## 2. Download the weights (do this the night before, not at the venue)

```bash
python scripts/download_weights.py
```

- `weights/yolo11n.pt` — person detection + tracking
- InsightFace `buffalo_l` — cached under `~/.insightface`
- `weights/osnet_ain_x1_0_msmt17.pt` — body ReID, **MSMT17-trained**. Without
  this file torchreid falls back to ImageNet features, which do not identify
  people; the loader logs a warning when that happens.

Each step is independent; a failure prints why and the script continues.

---

## 3. Enroll the watchlist ("training")

Three ways in, all writing to the same gallery:

**a) Photos on disk** — 1–5 clear frontal shots per subject in
`data/watchlist/<subject_id>/`, optional full-body shot in
`data/watchlist/<subject_id>/body/`:

```bash
python scripts/seed_demo.py          # enroll everything found
python scripts/seed_demo.py --list   # show what is in the gallery
```

**b) Straight from the webcam** — stop the backend first (it holds both the
camera and the GPU), then:

```bash
python scripts/enroll_from_camera.py --subject-id Subject_47 --name "Subject 47" \
       --threat-level high --associates Subject_12 --shots 5
```

It keeps only frames that actually contain a face, saves a body crop, updates
`manifest.json` and re-seeds — one command, no manual steps.

**c) The dashboard's enroll form** (Watchlist panel, bottom) — subject id, name,
threat level, associates, several face images and one body image. This runs
inside the backend process, so it works while the system is live.

Names, threat levels and known associates come from
`data/watchlist/manifest.json` (the script writes a starter one on first run).
Enrollment is an **upsert** — re-running it never deletes a subject and never
wipes an embedding it could not recompute.

> A subject with `face ✗` in the watchlist panel has **no embedding** and can
> never be matched. Metadata alone is not enrollment.

---

## 4. Run it

```bash
# terminal 1 — backend
uvicorn main:app --host 127.0.0.1 --port 8000

# terminal 2 — frontend
cd web && npm run dev        # http://localhost:5173
```

### Run it on a recorded video instead of the camera

`PRAHARI_CAMERA` takes a file path or an RTSP URL, not just a webcam index:

```bash
# Windows CMD
set PRAHARI_CAMERA=data\samples\people-walking.mp4
uvicorn main:app --host 127.0.0.1 --port 8000
```

No clip ships with the repo (`data/` is git-ignored) — drop any mp4 of people
walking into `data/samples/` and point the variable at it. The file **loops** —
when it ends the pipeline rewinds to frame 0, so a rehearsal clip runs forever. The blank-feed guard is skipped for files, so a
video that opens on a black frame is fine. Unset the variable to go back to the
webcam.

CORS already allows `http://localhost:5173` and `http://127.0.0.1:5173`.
Point the UI at a different backend with `web/.env`:
`VITE_API_BASE=http://192.168.1.20:8000`.

---

## 5. Prove it works (run this before every demo)

```bash
pip install -r requirements-dev.txt
python scripts/verify_api.py
```

20 checks against the contract in `TDR.md` § 7: every endpoint, the MJPEG
stream, an enroll → watchlist → graph → delete round trip, and the field names
of all three WebSocket message types. It prints which mode the pipeline is in.

Last run on this machine (2026-08-23): **20/20 passed in LIVE mode** — real
webcam, GPU inference, a real face match on `Subject_47` at 0.92 confidence.
Read the mode line the script prints: a pass in demo mode proves the contract,
not the inference.

The `alert` check needs a watchlist subject to be **in front of the camera
during the 8-second listen window**. If nobody is, that one check fails while
everything else passes — look at `/events/history?type=alert` before blaming the
pipeline.

---

## 6. Endpoints

| Method | Path | Notes |
|---|---|---|
| `GET` | `/health` | mode, fps, per-model load status, enrolled count |
| `GET` | `/stream/{camera_id}` | MJPEG, annotated server-side; drop into an `<img>` |
| `WS` | `/ws/events` | `detection` / `alert` / `stats` per `TDR.md` § 7.2 |
| `GET` | `/graph` | `{nodes, edges}`; every edge endpoint is guaranteed a node |
| `GET` | `/watchlist` | enrolled subjects + whether each has vectors |
| `DELETE` | `/watchlist/{subject_id}` | remove a subject and its edges |
| `POST` | `/enroll` | multipart: `subject_id`, `name`, `threat_level`, `known_associates`, `face_images[]`, `body_image` |
| `GET` | `/events/history?limit=N&type=` | recent rows from the SQLite log |
| — | `/docs` | live OpenAPI page |

---

## 7. Configuration (all optional)

| Env var | Default | What it does |
|---|---|---|
| `PRAHARI_CAMERA` | `0` | webcam index, video file path, or RTSP URL |
| `PRAHARI_CAMERA_ID` | `cam1` | id reported in every event |
| `PRAHARI_USE_MOCK` | `false` | force the demo feed even with a working camera |
| `PRAHARI_TARGET_FPS` | `12` | processing rate cap |
| `PRAHARI_FACE_THRESHOLD` | `0.55` | ArcFace cosine cut-off (`TDR.md` § 5) |
| `PRAHARI_BODY_THRESHOLD` | `0.70` | OSNet cosine cut-off |
| `PRAHARI_CONSISTENT_FRAMES` | `3` | agreeing frames before an identity is claimed |
| `PRAHARI_MIN_FACE_PX` | `80` | ignore faces smaller than this (`TDR.md` § 3) |
| `PRAHARI_REVERIFY_SECONDS` | `5` | how often a confirmed track is re-matched |
| `PRAHARI_ALERT_COOLDOWN` | `10` | seconds before the same track alerts again |
| `PRAHARI_YOLO_WEIGHTS` | `weights/yolo11n.pt` | detector weights |
| `PRAHARI_OSNET_WEIGHTS` | `weights/osnet_ain_x1_0_msmt17.pt` | ReID checkpoint; missing file = ImageNet fallback + a warning |
| `PRAHARI_DEVICE` | `auto` | `auto` uses the GPU only when a CUDA torch actually sees one; force with `cuda` / `cpu` |
| `PRAHARI_CORS_ORIGINS` | `localhost:5173,127.0.0.1:5173` | comma-separated |

Data lives in `data/`: `gallery.npz`, `gallery_meta.json`, `events.db`,
`graph_state.json`. All of it survives a restart. Delete the folder to reset.

---

## 8. Demo-day sequence

1. Start the backend, confirm `/health` says `"mode":"live"`.
2. Start the frontend, confirm the top bar shows **LIVE** and **LIVE INFERENCE**.
3. Run `python scripts/verify_api.py` — expect 20/20.
4. Walk the story (in demo mode it plays automatically on a 44-second loop):
   normal feed → subject enters → face match with a visible score → face
   covered → **body ReID holds the identity** → second subject → the graph
   gains a `seen_together` link.
5. Record a clean run as the fallback. Never demo live without a backup video.

---

## 9. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| Banner "Simulated feed: person detector unavailable" | `ultralytics` missing or weights not found | `pip install -r requirements-ml.txt`, `python scripts/download_weights.py` |
| Banner "camera source '0' could not be opened" | no webcam / index wrong / device busy | set `PRAHARI_CAMERA` to a file path to test |
| Banner "opens but returns blank frames" | privacy shutter closed, laptop camera F-key toggle, or Windows Settings → Privacy & security → Camera turned off | turn the camera on, then restart the backend |
| `torchvision::nms ... CUDA backend` in the log | torch and torchvision from different CUDA channels | reinstall both from the same `--index-url` (§ 1) |
| Enrollment says "no face in this frame" | camera blocked, subject too far, or too dark | check the feed first; the face box must be ≥ `PRAHARI_MIN_FACE_PX` wide |
| Feed panel says "No video from the backend" | backend down or CORS blocked | check `/health`, check `PRAHARI_CORS_ORIGINS` |
| Top bar shows OFFLINE | WebSocket dropped | it auto-reconnects; if not, the backend died — check its log |
| Alerts fire but confidence looks low | thresholds too loose | raise `PRAHARI_FACE_THRESHOLD`, `PRAHARI_CONSISTENT_FRAMES` |
| A subject never matches | no face embedding | `scripts/seed_demo.py --list`; look for `face ✗` |
| FPS in single digits with a crowd | embedding too many crops | raise `PRAHARI_REVERIFY_SECONDS`, lower `PRAHARI_TARGET_FPS` |

---

## 10. Known gaps — stated honestly

- **The live path is proven** (2026-08-23) on the RTX 4060: real webcam, all
  three models on `cuda`, a real face match at 0.92, and 20/20 contract checks
  in live mode. Body ReID was also proven on a recorded video at 0.75.
- **Only `Subject_47` has embeddings.** `Subject_12` and `Subject_99` are
  metadata only and can never match until photos are enrolled for them.
- **Two model processes do not fit at once.** An enrollment script started while
  the backend is running dies with `LLVM ERROR: out of memory`. Stop the backend
  first, or enroll through the dashboard form.
- Body ReID degrades if a subject changes clothes. It is reliable for the demo
  case — face covered, same outfit. Say so in the pitch.
- One camera at a time. `camera_id` is carried through every event, but a
  second capture source would need a second pipeline instance.
- The natural-language query stretch goal (`FRD.md` § 6) is not built.
- Detection rows are written to SQLite at frame rate. Fine for a demo; a long
  deployment would want batching or a retention policy.
