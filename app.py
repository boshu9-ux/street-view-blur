"""FastAPI backend for the Street View-style face blurring demo."""
import io

import truststore

truststore.inject_into_ssl()  # use the Windows cert store (fixes corporate SSL-inspection proxies)

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from PIL import Image

app = FastAPI(title="Street View Face Blur")

# Haar cascades ship inside the opencv-python package itself (cv2.data.haarcascades),
# so detection works fully offline with no model download at request time.
frontal_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
profile_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_profileface.xml"
)

BLUR_PADDING = 0.2  # expand each detected box by this fraction on every side
IOU_MERGE_THRESHOLD = 0.3  # de-dupe overlapping boxes from the two cascades


def _box_iou(a, b):
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2, bx2, by2 = ax1 + aw, ay1 + ah, bx1 + bw, by1 + bh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def _detect_faces(gray: np.ndarray) -> list[tuple[int, int, int, int]]:
    boxes = list(frontal_detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)))
    for box in profile_detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)):
        if all(_box_iou(box, b) < IOU_MERGE_THRESHOLD for b in boxes):
            boxes.append(box)
    # Mirrored pass catches faces looking the other way (the cascade is trained on one profile direction).
    flipped_gray = cv2.flip(gray, 1)
    width = gray.shape[1]
    for fx, fy, fw, fh in profile_detector.detectMultiScale(
        flipped_gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
    ):
        box = (width - fx - fw, fy, fw, fh)
        if all(_box_iou(box, b) < IOU_MERGE_THRESHOLD for b in boxes):
            boxes.append(box)
    return boxes


def blur_faces(image_bgr: np.ndarray) -> tuple[np.ndarray, int]:
    height, width = image_bgr.shape[:2]
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    boxes = _detect_faces(gray)

    if not boxes:
        return image_bgr, 0

    output = image_bgr.copy()
    for x, y, w, h in boxes:
        pad_x, pad_y = w * BLUR_PADDING, h * BLUR_PADDING
        x1 = max(0, int(x - pad_x))
        y1 = max(0, int(y - pad_y))
        x2 = min(width, int(x + w + pad_x))
        y2 = min(height, int(y + h + pad_y))
        if x2 <= x1 or y2 <= y1:
            continue

        region = output[y1:y2, x1:x2]
        # Kernel size must scale with, and stay odd relative to, the face region.
        k = max(15, (min(region.shape[0], region.shape[1]) // 2) | 1)
        output[y1:y2, x1:x2] = cv2.GaussianBlur(region, (k, k), 0)

    return output, len(boxes)


@app.post("/api/blur")
async def blur(file: UploadFile = File(...)):
    contents = await file.read()
    try:
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception:
        raise HTTPException(400, "Could not read uploaded file as an image.")

    image_bgr = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    blurred_bgr, face_count = blur_faces(image_bgr)

    ok, encoded = cv2.imencode(".jpg", blurred_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise HTTPException(500, "Failed to encode output image.")

    return Response(
        content=encoded.tobytes(),
        media_type="image/jpeg",
        headers={"X-Faces-Found": str(face_count)},
    )


app.mount("/", StaticFiles(directory="static", html=True), name="static")
