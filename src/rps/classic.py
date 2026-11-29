from pathlib import Path

import cv2
import joblib
import numpy as np
from skimage.exposure import rescale_intensity
from skimage.feature import hog

from src.core.base import Prediction, Recognizer
from src.rps.preprocess import SIZE, preprocess

MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "rps_classic.joblib"
CELL = 16
BINS = 9

hog_descriptor = cv2.HOGDescriptor(SIZE, (2 * CELL, 2 * CELL), (CELL, CELL), (CELL, CELL), BINS)


def extract_features(gray: np.ndarray) -> np.ndarray:
    return hog_descriptor.compute(np.ascontiguousarray(gray)).ravel()


def hog_image(gray: np.ndarray) -> np.ndarray:
    _, image = hog(gray, BINS, (CELL, CELL), (2, 2), visualize=True)
    image = np.sqrt(rescale_intensity(image, out_range=(0, 1)))
    return (image * 255).astype(np.uint8)


class RPSClassic(Recognizer):
    name = "HOG + SVM"

    def __init__(self, classes: list[str], model_path=MODEL_PATH):
        if not Path(model_path).exists():
            raise FileNotFoundError(f"model not found: {model_path}")
        super().__init__(classes)
        self.model = joblib.load(model_path)

    def _predict(self, image: np.ndarray) -> Prediction:
        gray = preprocess(image)
        probs = self.model.predict_proba([extract_features(gray)])[0]
        best = int(np.argmax(probs))

        pred = Prediction(label=str(self.model.classes_[best]), confidence=float(probs[best]))
        if self.save_steps:
            pred.steps["Grayscale 160x96"] = gray
            pred.steps["HOG"] = hog_image(gray)
        return pred
