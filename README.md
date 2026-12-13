# PRAHARI

Real-time AI video analytics for border surveillance. Built for Smart India Hackathon 2026, problem statement SIH26187 (Ministry of Home Affairs), where it placed **runner-up in the internal round**.

PRAHARI watches a camera feed, tracks every person in it, matches faces against a watchlist, and keeps following a person by body shape when the face is covered. It also draws a graph of who was seen with whom. Everything runs on one laptop: no cloud, no external API.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-WebSocket-009688?logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-TypeScript-61DAFB?logo=react&logoColor=black)
![YOLO](https://img.shields.io/badge/YOLOv11-detection-111111)
![InsightFace](https://img.shields.io/badge/InsightFace-face%20match-555555)

![PRAHARI command center](dashboard-preview.png)

## How it works

```mermaid
flowchart LR
  cam[Camera or video file] --> det[YOLOv11<br/>person detection]
  det --> trk[Tracker<br/>stable track IDs]
  trk --> face[InsightFace<br/>face embedding]
  trk --> body[OSNet<br/>body embedding]
  face --> match{Watchlist match}
  body --> match
  match --> bus[Event bus]
  bus --> ws[FastAPI WebSocket]
  bus --> graph[Relationship graph]
  ws --> ui[React command center]
  graph --> ui
```

- **Detection and tracking:** YOLOv11 finds people, and each one keeps a track ID across frames.
- **Face match:** InsightFace (`buffalo_l`) turns each visible face into an embedding and compares it with the enrolled watchlist.
- **Body re-identification:** when the face is hidden, OSNet compares body embeddings, so a person in a mask or hood keeps their identity.
- **Relationship graph:** people seen together are linked, and known associates come from the watchlist.
- **Command center:** a React dashboard shows the annotated feed, live detections, alerts and the graph, pushed over a WebSocket.

No model is trained. A subject is enrolled: their face and body embeddings are written to a gallery, from the webcam, from photos, or from the dashboard form.

## Results

Measured on an RTX 4060 laptop on 23 Aug 2026 with a real webcam:

| Check | Result |
|---|---|
| Speed, 640x480 webcam | about 9 to 10 fps with all three models on the GPU |
| Face match on an enrolled person | 0.92 confidence |
| API contract checks (`scripts/verify_api.py`) | 20 of 20 pass in live mode |

## Run it

Needs **Python 3.10+** and **Node 18+**. Without a GPU or model weights it runs a scripted demo feed and says so on screen.

```bash
git clone https://github.com/kshitiz-git/prahari.git
cd prahari

# backend (Windows: .venv\Scripts\activate)
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --host 127.0.0.1 --port 8000

# frontend, in a second terminal
cd web && npm install && npm run dev
```

Open http://localhost:5173. `GET /health` reports whether the pipeline is in `live` or `demo` mode, and why.

Check the whole API contract in one command:

```bash
pip install -r requirements-dev.txt
python scripts/verify_api.py
```

### Live inference on an NVIDIA GPU

```bash
pip install -r requirements-ml.txt
pip install "torch==2.13.0+cu126" "torchvision==0.28.0+cu126" \
    --index-url https://download.pytorch.org/whl/cu126
python scripts/download_weights.py      # YOLOv11, buffalo_l, OSNet
uvicorn main:app --host 127.0.0.1 --port 8000
```

Enroll someone from the webcam (stop the backend first, it holds the camera):

```bash
python scripts/enroll_from_camera.py --subject-id Subject_47 --name "Subject 47" --threat-level high
```

To run on a recorded video, point `PRAHARI_CAMERA` at an mp4 file; it loops.

## Project layout

| Path | What it holds |
|---|---|
| `main.py` | FastAPI entry point |
| `app/pipeline.py` | capture, detect, track, embed, match, emit |
| `app/gallery_store.py` | enrolled subjects and their embeddings |
| `app/graph_store.py` | the relationship graph |
| `app/api/routes.py` | HTTP and WebSocket endpoints |
| `app/demo_scenario.py` | the scripted feed used when no camera or model is available |
| `web/src/` | React command center |
| `scripts/` | weight download, watchlist seeding, enrollment, contract check |

| Document | Read it for |
|---|---|
| `TDR.md` | architecture, matching logic, the API contract |
| `FRD.md` | dashboard panels, data sources and design rules |
| `MODELS.md` | each model, how to install it, how enrollment works |
| `RUNBOOK.md` | running, verifying and troubleshooting |

## Security notes

The API has no login: anyone who can reach port 8000 can enroll or delete watchlist subjects and watch the feed. Every command here binds to `127.0.0.1`, so only your own machine can reach it. To show it on another device, bind to your LAN address only on a network you trust, and put a login in front of it before any real use. The watchlist gallery (`data/`) holds face and body embeddings of real people: keep it out of git and delete it when you are done.

## Limits

A face needs about 80 to 100 pixels of width to be identified, so a wide crowd shot tracks people while a close choke point identifies them. Body re-identification survives a mask or hood in the same clothes, not a change of clothes. This is a hackathon prototype built in two days: it has been proven on one laptop with one enrolled subject, not deployed on a real border camera.

---

Built by [Kshitiz Saxena](https://kshitizsaxena.dev).
