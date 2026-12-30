"""
OpenCV face detection and LBPH recognition engine.
Uses Haar Cascade for fast offline face detection and LBPH for recognition.
Trained model bytes are persisted directly inside SQLite (and cached to disk).
"""

from __future__ import annotations

import base64
import os
import threading
from typing import Any

import cv2
import numpy as np

import database as db

FACE_SIZE = (160, 160)
# Lower LBPH distance = better match. Typical good matches are < 65-75.
DEFAULT_DISTANCE_THRESHOLD = 75.0


def decode_base64_image(data_url: str) -> np.ndarray | None:
    """Decode a base64 data URL or raw base64 string into an OpenCV BGR image."""
    if not data_url:
        return None
    if "," in data_url:
        data_url = data_url.split(",", 1)[1]
    try:
        img_bytes = base64.b64decode(data_url)
    except Exception:
        return None
    return decode_image_bytes(img_bytes)


def decode_image_bytes(img_bytes: bytes) -> np.ndarray | None:
    """Decode raw image bytes into an OpenCV BGR image."""
    if not img_bytes:
        return None
    arr = np.frombuffer(img_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return img


def encode_gray_face(face_gray: np.ndarray) -> bytes:
    """Encode a normalized grayscale face crop as PNG bytes for DB storage."""
    ok, buf = cv2.imencode(".png", face_gray)
    if not ok:
        raise ValueError("Failed to encode face image.")
    return buf.tobytes()


class FaceEngine:
    def __init__(self, threshold: float = DEFAULT_DISTANCE_THRESHOLD) -> None:
        self.threshold = threshold
        self._lock = threading.Lock()
        cascade_path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
        self.detector = cv2.CascadeClassifier(cascade_path)
        self.recognizer = None
        self.is_trained = False
        self.load_model()

    def _create_recognizer(self):
        return cv2.face.LBPHFaceRecognizer_create(radius=1, neighbors=8, grid_x=8, grid_y=8)

    def detect_faces(self, bgr_image: np.ndarray) -> tuple[list[tuple[int, int, int, int]], np.ndarray]:
        """Return bounding boxes (x, y, w, h) sorted largest-first and the grayscale frame."""
        gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
        equalized = cv2.equalizeHist(gray)
        faces = self.detector.detectMultiScale(
            equalized,
            scaleFactor=1.15,
            minNeighbors=5,
            minSize=(60, 60),
        )
        if len(faces) == 0:
            return [], gray
        boxes = [tuple(map(int, b)) for b in faces]
        boxes.sort(key=lambda b: b[2] * b[3], reverse=True)
        return boxes, gray

    def extract_largest_face(self, bgr_image: np.ndarray) -> tuple[np.ndarray | None, tuple[int, int, int, int] | None]:
        """Detect the largest face in an image and return a normalized 160x160 grayscale crop."""
        boxes, gray = self.detect_faces(bgr_image)
        if not boxes:
            return None, None
        x, y, w, h = boxes[0]
        crop = gray[y : y + h, x : x + w]
        crop = cv2.resize(crop, FACE_SIZE)
        crop = cv2.equalizeHist(crop)
        return crop, (x, y, w, h)

    def load_model(self) -> bool:
        """Load the trained LBPH model from disk cache or SQLite blob."""
        with self._lock:
            db.ensure_data_dir()
            if not os.path.exists(db.MODEL_PATH):
                blob = db.get_model_blob()
                if blob:
                    with open(db.MODEL_PATH, "wb") as f:
                        f.write(blob)

            if os.path.exists(db.MODEL_PATH) and os.path.getsize(db.MODEL_PATH) > 0:
                try:
                    rec = self._create_recognizer()
                    rec.read(db.MODEL_PATH)
                    self.recognizer = rec
                    self.is_trained = True
                    return True
                except Exception:
                    self.recognizer = None
                    self.is_trained = False
                    return False

            self.recognizer = None
            self.is_trained = False
            return False

    def train(self) -> dict[str, Any]:
        """Train the LBPH model from all face samples stored in SQLite."""
        samples = db.get_all_face_samples()
        faces: list[np.ndarray] = []
        labels: list[int] = []
        people_ids: set[int] = set()

        for row in samples:
            arr = np.frombuffer(row["image_blob"], dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            if img.shape != FACE_SIZE:
                img = cv2.resize(img, FACE_SIZE)
            img = cv2.equalizeHist(img)
            faces.append(img)
            labels.append(int(row["person_id"]))
            people_ids.add(int(row["person_id"]))

        with self._lock:
            if not faces:
                self.recognizer = None
                self.is_trained = False
                if os.path.exists(db.MODEL_PATH):
                    os.remove(db.MODEL_PATH)
                db.clear_trained_model()
                return {
                    "trained": False,
                    "sample_count": 0,
                    "people_count": 0,
                    "message": "No face samples available to train.",
                }

            rec = self._create_recognizer()
            rec.train(faces, np.array(labels, dtype=np.int32))
            db.ensure_data_dir()
            rec.write(db.MODEL_PATH)

            with open(db.MODEL_PATH, "rb") as f:
                model_blob = f.read()

            db.save_trained_model(model_blob, len(faces), len(people_ids))
            self.recognizer = rec
            self.is_trained = True

            return {
                "trained": True,
                "sample_count": len(faces),
                "people_count": len(people_ids),
                "message": f"Model trained on {len(faces)} samples across {len(people_ids)} person(s).",
            }

    def recognize(self, bgr_image: np.ndarray) -> list[dict[str, Any]]:
        """
        Detect all faces in a BGR image and attempt to recognize each one.
        Returns list of detections with box coordinates, matched person info, and confidence.
        """
        boxes, gray = self.detect_faces(bgr_image)
        if not boxes:
            return []

        results: list[dict[str, Any]] = []
        with self._lock:
            model_ready = self.is_trained and self.recognizer is not None
            rec = self.recognizer

        for x, y, w, h in boxes:
            crop = gray[y : y + h, x : x + w]
            crop = cv2.resize(crop, FACE_SIZE)
            crop = cv2.equalizeHist(crop)

            detection: dict[str, Any] = {
                "box": {"x": x, "y": y, "w": w, "h": h},
                "recognized": False,
                "person_id": None,
                "distance": None,
                "confidence_pct": 0.0,
            }

            if model_ready and rec is not None:
                label, distance = rec.predict(crop)
                distance = float(distance)
                # Convert LBPH distance to an intuitive 0-100% score
                confidence_pct = max(0.0, min(100.0, round(100.0 - (distance / 1.2), 1)))
                detection["distance"] = round(distance, 2)
                detection["confidence_pct"] = confidence_pct
                if distance <= self.threshold:
                    detection["recognized"] = True
                    detection["person_id"] = int(label)

            results.append(detection)

        return results
