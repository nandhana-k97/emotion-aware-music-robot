from dataclasses import dataclass
from pathlib import Path
import cv2
import numpy as np
import tensorflow as tf

LABELS = ("angry", "disgust", "fear", "happy", "neutral", "sad", "surprise")

@dataclass
class EmotionResult:
    label: str
    confidence: float
    bbox: tuple[int, int, int, int] | None

class EmotionRecognizer:
    def __init__(self, model_path: str):
        if not Path(model_path).exists():
            raise FileNotFoundError(f"Model not found: {model_path}. Run training first.")
        self.model = tf.keras.models.load_model(model_path)
        self.detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    def predict(self, frame_bgr: np.ndarray) -> EmotionResult | None:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        faces = self.detector.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(80, 80))
        if len(faces) == 0:
            return None
        x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
        face = cv2.cvtColor(frame_bgr[y:y+h, x:x+w], cv2.COLOR_BGR2RGB)
        face = cv2.resize(face, (224, 224)).astype("float32")
        probs = self.model.predict(np.expand_dims(face, axis=0), verbose=0)[0]
        index = int(np.argmax(probs))
        return EmotionResult(LABELS[index], float(probs[index]), (int(x), int(y), int(w), int(h)))
