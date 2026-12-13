# FRD — Frontend Requirements & Design (Project PRAHARI)

---

## 1. Purpose

One screen: a border-surveillance command center. An operator glances at it and
immediately sees the live feed, who is flagged, how many people are in frame,
and how flagged subjects connect to each other. Everything updates in real time
from a single WebSocket.

Gradio was rejected: it is a single-column ML demo tool and cannot express a
multi-panel operator console. React gives us the layout control and the "real
product" impression that carries a surveillance pitch.

---

## 2. Screen Layout

One dense dashboard, dark theme, split into panels:

```
┌───────────────────────────────────────────────────────────────────────┐
│  PRAHARI · Border Surveillance Command Center        ● LIVE   FPS 12.4  │  top bar
├──────────────────────────────────┬────────────────────────────────────┤
│                                  │  STAT CARDS (Tremor)               │
│        LIVE VIDEO FEED           │  [In frame: 6] [Watchlist: 1]      │
│     (annotated, boxes + IDs)     │  [Unknown: 5]  [Alerts today: 3]   │
│                                  ├────────────────────────────────────┤
│                                  │  WATCHLIST ALERTS  (live feed)     │
│                                  │  🔴 Subject_47  83%  high  cam1     │
├──────────────────────────────────┤  🟠 Subject_12  71%  med   cam1     │
│  ACTIVE DETECTIONS (table)       │                                    │
│  track | identity | conf | mode  ├────────────────────────────────────┤
│  42    | Subject_47 | 83% | face │  CRIMINAL NETWORK GRAPH            │
│  51    | Unknown    | –   | –     │  (vis-network: nodes = subjects,   │
│  …                               │   edges = associate / seen-together)│
└──────────────────────────────────┴────────────────────────────────────┘
```

Responsive is not required for the demo — target a single 1080p laptop/projector
resolution.

---

## 3. Panels and Components

| Panel | Component | Data source (from `TDR.md` § 7) |
|---|---|---|
| **Live Video Feed** | `<img src="http://localhost:8000/stream/cam1">` (MJPEG). Boxes + IDs are drawn server-side. | `GET /stream/{camera_id}` |
| **Stat Cards** | Tremor `Card` / `Metric` — people in frame, watchlist hits, unknowns, FPS | `stats` WS messages |
| **Watchlist Alerts** | Scrolling alert list, newest on top, color by `threat_level` | `alert` WS messages |
| **Active Detections** | Table: track_id, identity, confidence, modality | `detection` WS messages |
| **Criminal Network Graph** | vis-network canvas; nodes = subjects, edges = relations | `GET /graph` (refresh every few seconds) |
| **Top Bar** | Live indicator + FPS | `stats` WS messages |

### Live video: two rendering options

- **MVP (build this first):** MJPEG in an `<img>`. The backend draws bounding
  boxes and IDs onto the frame. Zero client-side vision code. Guaranteed to work
  on stage.
- **Upgrade (only if time remains):** the backend sends raw frames plus a
  separate `detection` channel; the frontend draws boxes on a `<canvas>` overlay
  aligned to the video. Cleaner and more impressive, but more integration risk.
  Do not attempt this on Day 1.

---

## 4. Tech Stack

| Concern | Choice | Repo |
|---|---|---|
| Framework | React + Vite + TypeScript | — |
| UI kit | shadcn/ui + Tailwind CSS | https://github.com/marmelab/shadcn-admin-kit |
| Scaffold | TailAdmin (free React + Tailwind) | https://github.com/TailAdmin/free-react-tailwind-admin-dashboard |
| KPI cards + charts | Tremor | https://github.com/tremorlabs/tremor |
| Network graph | vis-network | https://github.com/visjs/vis-network |
| Network graph (if centrality needed) | Cytoscape.js | https://github.com/cytoscape/cytoscape.js |
| Realtime | native `WebSocket` API | — |

Scaffold from TailAdmin or a shadcn dashboard starter, then delete what you do
not need. Do not hand-build the shell — the sidebar, dark theme, and card
layout come free.

---

## 5. Real-Time Data Flow

One WebSocket drives the whole screen.

```ts
const ws = new WebSocket("ws://localhost:8000/ws/events");

ws.onmessage = (e) => {
  const msg = JSON.parse(e.data);
  switch (msg.type) {
    case "detection": upsertDetection(msg); break;  // update table row by track_id
    case "alert":     pushAlert(msg);        break;  // prepend to alerts list
    case "stats":     setStats(msg);         break;  // update KPI cards + FPS
  }
};
```

- Keep detections keyed by `track_id` so a moving person updates their row
  instead of duplicating it.
- Cap the alerts and detections lists (e.g. last 50) so the DOM stays light.
- Fetch `GET /graph` on an interval (every 3–5 s) rather than over the socket —
  the graph changes slowly.

---

## 6. Scope for 2 Days

**MVP (must have, Day 1–2):**

- Live MJPEG feed panel.
- Stat cards fed by `stats`.
- Watchlist alerts list fed by `alert`.
- Active detections table fed by `detection`.
- vis-network graph fed by `GET /graph`.

**Stretch (only if MVP is solid):**

- Canvas overlay instead of MJPEG.
- Event timeline from `GET /events/history`.
- Cytoscape centrality view ("who is the hub of this network").
- Natural-language query box over the event log (needs the backend LLM-RAG
  stretch layer; skip unless backend ships it).

Build the MVP against **mocked data first** (a local array shaped like the WS
schema), then swap in the real WebSocket at integration. This lets the frontend
progress before the backend API is live.

---

## 7. Design Guidance

- **Dark theme.** Operator consoles are dark. Use a near-black background with
  one accent color for alerts (red = high, amber = medium).
- **Density over whitespace.** This is a monitoring tool; pack information, keep
  it legible.
- **Confidence is always visible.** Every identity shows its score. Never a bare
  "MATCH."
- **Color-code threat level** consistently across the alerts list, the table,
  and the graph nodes.
- **No animations that distract.** A subtle pulse on a new alert is fine; avoid
  anything that pulls the eye away from the feed.

---

## 8. Integration Checklist (with the backend)

Confirm these against the backend before wiring:

- [ ] Backend runs on `http://localhost:8000` (agreed port).
- [ ] `GET /stream/cam1` returns a viewable MJPEG stream.
- [ ] `ws://localhost:8000/ws/events` sends `detection`, `alert`, `stats`
      messages matching `TDR.md` § 7.2.
- [ ] `GET /graph` returns `{nodes, edges}` matching `TDR.md` § 7.3.
- [ ] CORS allows the Vite dev origin (e.g. `http://localhost:5173`).

