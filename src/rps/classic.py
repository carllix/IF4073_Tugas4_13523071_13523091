from pathlib import Path

import joblib
import numpy as np
from skimage.exposure import rescale_intensity
from skimage.feature import hog

from src.core.base import Prediction, Recognizer
from src.rps.preprocess import preprocess

MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "rps_classic.joblib"
HOG_PARAMS = {"orientations": 12, "pixels_per_cell": (16, 16), "cells_per_block": (2, 2)}


def extract_features(gray: np.ndarray) -> np.ndarray:
    return hog(gray, **HOG_PARAMS)


class RPSClassic(Recognizer):
    name = "HOG + SVM"

    def __init__(self, classes: list[str], model_path=MODEL_PATH):
        if not Path(model_path).exists():
            raise FileNotFoundError(f"model not found: {model_path}")
        super().__init__(classes)
        self.model = joblib.load(model_path)

    def _predict(self, image: np.ndarray) -> Prediction:
        gray = preprocess(image)
        if self.save_steps:
            features, hog_image = hog(gray, visualize=True, **HOG_PARAMS)
        else:
            features = extract_features(gray)

        probs = self.model.predict_proba([features])[0]
        best = int(np.argmax(probs))

        pred = Prediction(label=str(self.model.classes_[best]), confidence=float(probs[best]))
        if self.save_steps:
            pred.steps["Grayscale 160x96"] = gray
            hog_image = np.sqrt(rescale_intensity(hog_image, out_range=(0, 1)))
            pred.steps["HOG"] = (hog_image * 255).astype(np.uint8)
        return pred
