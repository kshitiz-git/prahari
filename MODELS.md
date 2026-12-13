# MODELS — Model Catalog (Project PRAHARI)

---

## 1. No Training — Read This Once

PRAHARI trains nothing. Every model below ships pre-trained on millions of
images. We use them to turn a face or body into an embedding (a list of
numbers), then we compare embeddings.

- "Training the model" here means **enrolling a subject** = extracting an
  embedding from a known photo and saving it. It is a database write.
- HuggingFace-style training is not used, not needed, and would make accuracy
  worse — we have no labeled dataset at the scale training requires.
- If matching is poor, the fix is better enrollment (clearer photos, more
  angles) or a threshold change (§ 6), never "more training."

Optional, out of scope for the 2-day build: OSNet can be fine-tuned on a custom
domain via torchreid. Do not do this for the hackathon.

---

## 2. Model Summary

| # | Task | Model | Package | When it runs | Output |
|---|---|---|---|---|---|
| 1 | Person detection | YOLOv8n / YOLOv11n | `ultralytics` | Every frame | Person bounding boxes |
| 2 | Tracking | ByteTrack / BoT-SORT | `ultralytics` (built in) | Every frame | Stable `track_id` per person |
| 3 | Face detect + recognize | InsightFace `buffalo_l` (SCRFD + ArcFace r50) | `insightface` | On person crops with a visible face | 512-d face embedding |
| 4 | Body ReID | OSNet `osnet_ain_x1_0` | `torchreid` | On person crops (fallback when face is unusable) | Body embedding |

Matching (numpy cosine / FAISS / Qdrant) is not a model — it is a comparison
step. See § 6 and `TDR.md` § 5.

---

## 3. YOLOv8n / YOLOv11n — Person Detection + Tracking

- **Repo:** https://github.com/ultralytics/ultralytics (AGPL-3.0)
- **Why:** fast, accurate on the COCO `person` class, and tracking is one line.
- **Install:** `pip install ultralytics`
- **Weights:** `yolov8n.pt` or `yolo11n.pt` download on first use. Pre-download
  before the venue.
- **Usage:**
  ```python
  from ultralytics import YOLO
  model = YOLO("yolo11n.pt")
  # detection + tracking in one call; persist keeps IDs across frames
  results = model.track(frame, persist=True, classes=[0], conf=0.40)
  # classes=[0] = person only
  ```
- **Tracker:** ByteTrack by default; BoT-SORT via `tracker="botsort.yaml"`.
  BoT-SORT holds IDs slightly better through occlusion; ByteTrack is lighter.
  Start with ByteTrack.
- **VRAM:** ~1–2 GB. **Latency:** ~5 ms/frame on the 4060.

---

## 4. InsightFace `buffalo_l` — Face Detection + Recognition

- **Repo:** https://github.com/deepinsight/insightface (MIT code; verify weight
  license before any non-academic use)
- **What `buffalo_l` bundles:** SCRFD face detector + ArcFace r50 recognizer.
  Detection and the 512-d embedding come from one package.
- **Install:** `pip install insightface onnxruntime-gpu`
- **Usage:**
  ```python
  from insightface.app import FaceAnalysis
  app = FaceAnalysis(name="buffalo_l")          # verify pack name at install
  app.prepare(ctx_id=0, det_size=(640, 640))    # ctx_id=0 = GPU
  faces = app.get(crop)                          # list of faces
  emb = faces[0].normed_embedding                # 512-d, L2-normalized
  ```
- **Face size floor:** needs ~80–100 px of face width to be reliable. Below
  that, skip face and use body ReID.
- **VRAM:** ~1–1.5 GB. **Latency:** ~15 ms/face.
- ⚠️ **Name check:** confirm `buffalo_l` is the current pack name in the
  InsightFace model zoo when you install — pack names have changed in the past.

---

## 5. OSNet `osnet_ain_x1_0` — Body Re-Identification

- **Repo:** https://github.com/KaiyangZhou/deep-person-reid (torchreid, MIT)
- **Weights:** the `osnet_ain_x1_0` variant. The `ain` (adaptive instance
  normalization) variant generalizes better across cameras/domains than the
  plain `osnet_x1_0` — use `ain`.
- **Why:** when the face is covered (mask, hood) or too small, match the person
  by body appearance — build, posture, clothing, silhouette — all encoded in one
  embedding.
- **Install:** follow torchreid's install; it pulls `torch`/`torchvision`.
- **Usage:**
  ```python
  from torchreid.utils import FeatureExtractor
  extractor = FeatureExtractor(
      model_name="osnet_ain_x1_0",
      model_path="osnet_ain_x1_0_weights.pth",   # download from torchreid model zoo
      device="cuda"
  )
  body_emb = extractor([person_crop])[0]         # body embedding
  ```
- **Limitation (state it honestly):** appearance ReID weakens if the subject
  changes clothes. Reliable for "face covered, same outfit." Not reliable for
  full outfit changes. Scope the demo accordingly.
- **VRAM:** ~0.5–1 GB. **Latency:** ~10 ms/crop.

---

## 6. Matching and Thresholds

Not a model — a comparison. Both vectors are L2-normalized, so cosine similarity
is a dot product.

| Modality | Start threshold | Notes |
|---|---|---|
| Face (ArcFace) | **≥ 0.50–0.60** | Strong. Above this = confident match. |
| Body (OSNet) | **≥ 0.70** | Weaker. Higher bar to avoid false matches. |

- **Gallery size tens–hundreds → numpy cosine over the gallery matrix.** No
  index needed.
- **FAISS** only if the gallery gets large.
- **Qdrant** if you want persistence + metadata filtering + a "real database" in
  the pitch. Repo: https://github.com/qdrant/qdrant (Apache-2.0).
- Require the same identity across N consecutive frames before raising an alert,
  to suppress single-frame false matches.

---

## 7. Enrollment (the "training" step)

Runs the same models above. Builds the gallery. No training loop.

```python
# Enroll one subject
def enroll(subject_id, name, threat_level, photos, walk_clip=None, associates=[]):
    face_vecs = []
    for img in photos:
        faces = app.get(img)                     # InsightFace
        if faces:
            face_vecs.append(faces[0].normed_embedding)
    face_gallery_vec = normalize(np.mean(face_vecs, axis=0))  # average of shots

    body_gallery_vec = None
    if walk_clip is not None:
        crops = person_crops_from(walk_clip)     # YOLO on the clip
        body_vecs = [extractor([c])[0] for c in crops]
        body_gallery_vec = normalize(np.mean(body_vecs, axis=0))

    gallery.add({
        "subject_id": subject_id,
        "name": name,
        "threat_level": threat_level,
        "known_associates": associates,
        "face_vec": face_gallery_vec,
        "body_vec": body_gallery_vec,
    })
```

Averaging several photos into one vector is more stable than a single shot. If a
subject is missed at inference, add more/clearer enrollment photos — do not
reach for training.

---

## 8. Model Load Order and Init

Load once at backend startup, keep in memory:

1. YOLO (`YOLO("yolo11n.pt")`).
2. InsightFace (`FaceAnalysis(name="buffalo_l").prepare(ctx_id=0)`).
3. OSNet (`FeatureExtractor(model_name="osnet_ain_x1_0", device="cuda")`).
4. Load the gallery (`.npy` + SQLite, or Qdrant).

All three model families coexist in ~3–4 GB of the 8 GB VRAM.

---

## 9. Pre-Venue Checklist

- [ ] `pip install` all packages and confirm they import.
- [ ] Pre-download **every** weight file: `yolo11n.pt`, `buffalo_l`,
      `osnet_ain_x1_0`. Do not rely on venue Wi-Fi to fetch them.
- [ ] Confirm `ctx_id=0` / `device="cuda"` actually uses the GPU
      (`nvidia-smi` shows the process).
- [ ] Run the full pipeline on a sample clip and record real FPS + VRAM.
- [ ] Enroll 3–5 test subjects and verify matches + scores.
