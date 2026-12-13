"""End-to-end contract check against a running backend.

    python scripts/verify_api.py                      # against http://localhost:8000
    python scripts/verify_api.py --base http://host:8000

Every assertion below comes from TDR.md § 7. If this passes, the frontend can be
wired without guessing. Needs: pip install -r requirements-dev.txt
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from typing import Dict, List

import httpx
import websockets

PASS, FAIL = "PASS", "FAIL"
results: List[tuple[str, str, str]] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    results.append((PASS if ok else FAIL, name, detail))
    print(f"  [{PASS if ok else FAIL}] {name}" + (f" — {detail}" if detail else ""))
    return ok


def require_keys(payload: Dict, keys: List[str]) -> str:
    missing = [k for k in keys if k not in payload]
    return "" if not missing else f"missing {missing}"


async def check_http(base: str) -> Dict:
    print("\nHTTP endpoints")
    async with httpx.AsyncClient(base_url=base, timeout=10.0) as client:
        health = (await client.get("/health")).json()
        check("GET /health returns status/gpu/fps", not require_keys(health, ["status", "gpu", "fps"]),
              f"mode={health.get('mode')} reason={health.get('mode_reason')}")

        watchlist = (await client.get("/watchlist")).json()
        check("GET /watchlist returns a list", isinstance(watchlist, list),
              f"{len(watchlist)} subjects")
        if watchlist:
            check("watchlist rows carry id/name/threat_level",
                  not require_keys(watchlist[0], ["subject_id", "name", "threat_level"]))

        graph = (await client.get("/graph")).json()
        check("GET /graph returns {nodes, edges}", not require_keys(graph, ["nodes", "edges"]),
              f"{len(graph.get('nodes', []))} nodes, {len(graph.get('edges', []))} edges")
        if graph.get("edges"):
            edge = graph["edges"][0]
            check("edges use the contract keys from/to/relation",
                  not require_keys(edge, ["from", "to", "relation"]), json.dumps(edge))
            node_ids = {n["id"] for n in graph["nodes"]}
            dangling = [e for e in graph["edges"] if e["from"] not in node_ids or e["to"] not in node_ids]
            check("every edge endpoint has a node", not dangling, f"{len(dangling)} dangling")

        history = (await client.get("/events/history", params={"limit": 5})).json()
        check("GET /events/history returns items", isinstance(history.get("items"), list),
              f"{len(history.get('items', []))} rows")

        # enrollment round trip: create -> appears in watchlist + graph -> delete
        form = {
            "subject_id": "_verify_tmp",
            "name": "Verify Temp",
            "threat_level": "medium",
            "known_associates": "Subject_47",
        }
        enrolled = (await client.post("/enroll", data=form)).json()
        check("POST /enroll accepts multipart form", enrolled.get("status") == "enrolled",
              json.dumps(enrolled.get("warnings", [])))

        after = (await client.get("/watchlist")).json()
        check("enrolled subject appears in /watchlist",
              any(s["subject_id"] == "_verify_tmp" for s in after))
        graph_after = (await client.get("/graph")).json()
        check("enrollment created a known_associate edge",
              any(
                  e["relation"] == "known_associate"
                  and "_verify_tmp" in (e["from"], e["to"])
                  for e in graph_after["edges"]
              ))

        deleted = (await client.delete("/watchlist/_verify_tmp")).json()
        check("DELETE /watchlist/{id} removes it", deleted.get("status") == "deleted")
        final = (await client.get("/watchlist")).json()
        check("subject gone after delete",
              not any(s["subject_id"] == "_verify_tmp" for s in final))

        # MJPEG: read enough of the stream to see two complete JPEG frames
        frames, buffer = 0, b""
        async with client.stream("GET", "/stream/cam1") as response:
            check("GET /stream/cam1 is multipart/x-mixed-replace",
                  "multipart/x-mixed-replace" in response.headers.get("content-type", ""),
                  response.headers.get("content-type", ""))
            async for chunk in response.aiter_bytes():
                buffer += chunk
                frames = buffer.count(b"\xff\xd8\xff")  # JPEG start-of-image markers
                if frames >= 2 or len(buffer) > 4_000_000:
                    break
        check("stream delivers JPEG frames", frames >= 2, f"{frames} frames, {len(buffer)} bytes")
        return health


async def check_ws(base: str, seconds: float) -> None:
    print(f"\nWebSocket /ws/events (listening {seconds:.0f}s)")
    url = base.replace("http://", "ws://").replace("https://", "wss://") + "/ws/events"
    seen: Dict[str, Dict] = {}
    try:
        async with websockets.connect(url) as ws:
            end = asyncio.get_event_loop().time() + seconds
            while asyncio.get_event_loop().time() < end:
                timeout = end - asyncio.get_event_loop().time()
                if timeout <= 0:
                    break
                try:
                    raw = await asyncio.wait_for(ws.recv(), timeout=timeout)
                except asyncio.TimeoutError:
                    break
                msg = json.loads(raw)
                seen.setdefault(msg.get("type", "?"), msg)
    except Exception as exc:  # noqa: BLE001
        check("websocket connects", False, str(exc))
        return

    check("websocket connects and streams", bool(seen), f"types: {sorted(seen)}")

    contract = {
        "detection": ["type", "camera_id", "track_id", "bbox", "identity", "confidence",
                      "modality", "threat_level", "timestamp"],
        "alert": ["type", "camera_id", "track_id", "identity", "confidence", "threat_level",
                  "message", "timestamp"],
        "stats": ["type", "camera_id", "people_in_frame", "watchlist_hits", "unknown_count",
                  "fps", "timestamp"],
    }
    for event_type, keys in contract.items():
        msg = seen.get(event_type)
        if msg is None:
            check(f"'{event_type}' event received", False, "never arrived")
            continue
        check(f"'{event_type}' matches TDR § 7.2", not require_keys(msg, keys),
              require_keys(msg, keys) or json.dumps(msg)[:110])

    detection = seen.get("detection")
    if detection:
        check("detection.bbox is [x, y, w, h]",
              isinstance(detection["bbox"], list) and len(detection["bbox"]) == 4,
              str(detection["bbox"]))
        check("detection.timestamp is ISO-8601 Z",
              isinstance(detection["timestamp"], str) and detection["timestamp"].endswith("Z"),
              str(detection["timestamp"]))


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="http://localhost:8000")
    parser.add_argument("--ws-seconds", type=float, default=8.0)
    args = parser.parse_args()

    print(f"PRAHARI contract check against {args.base}")
    try:
        health = await check_http(args.base)
    except httpx.ConnectError:
        print(f"\nCannot reach {args.base} — start the backend first:\n"
              "  uvicorn main:app --host 0.0.0.0 --port 8000")
        return 2
    await check_ws(args.base, args.ws_seconds)

    failed = [r for r in results if r[0] == FAIL]
    print(f"\n{len(results) - len(failed)}/{len(results)} checks passed")
    if health.get("mode") == "demo":
        print(f"NOTE: pipeline is in DEMO mode ({health.get('mode_reason')}) — "
              "events are scripted, not live inference.")
    if failed:
        print("\nfailed:")
        for _, name, detail in failed:
            print(f"  - {name}: {detail}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
