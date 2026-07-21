# Street View Face Blur

A minimal Street View-style privacy blurring demo: upload a photo, it detects
faces and blurs them, and shows before/after side by side.

Built for a hackathon-scale demo, not production. No model training and no
license plate detection (see "Scope" below) — this is the "detect + blur"
core loop from the Street View blurring system design, without the batch
pipeline, NMS, hard-negative mining, or fairness evaluation a real system
would need at scale.

## Scope

- **Faces only.** License plate detection was left out: there's no
  well-supported, zero-download pretrained plate detector the way there is
  for faces, so it didn't fit a fast hackathon build. Adding it later means
  swapping in a fine-tuned plate detector (e.g. from Roboflow Universe) and
  running it alongside the face detector.
- **Face detector: OpenCV Haar cascades**, not a deep model. These ship
  inside `opencv-python-headless` itself (`cv2.data.haarcascades`) with zero
  runtime downloads, so the demo works fully offline / behind restrictive
  networks. Trade-off: lower accuracy than a modern detector, especially on
  small, angled, or poorly lit faces. `app.py` runs the frontal cascade plus
  the profile cascade (in both left/right orientations) to catch more
  angles, but this is still meaningfully weaker than a DNN-based detector.

## How it works

- `app.py` is a FastAPI server. `/api/blur` accepts an uploaded image, runs
  Haar cascade face detection, Gaussian-blurs each detected region (padded
  by 20% so blur fully covers the face), and streams back the blurred JPEG.
- `static/index.html` is a single-page vanilla JS/HTML frontend: file
  upload + side-by-side original/blurred comparison.

## Setup

```
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

## Run

```
.venv\Scripts\uvicorn app:app --reload
```

Then open http://127.0.0.1:8000 and upload a photo with visible faces.

## Scaling this up (if you have more hackathon time)

- Swap the Haar cascades for a modern face detector (e.g. a YOLOv8-face
  checkpoint) for meaningfully better accuracy, especially on small/angled
  faces — the trade-off is you'd need to bundle or download model weights.
- Add license plate detection with a fine-tuned model.
- Batch processing over a folder of images instead of one-at-a-time upload,
  closer to the real system's offline batch prediction pipeline.
