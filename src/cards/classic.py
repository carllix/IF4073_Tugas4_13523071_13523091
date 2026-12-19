from pathlib import Path

import cv2
import joblib
import numpy as np
from skimage.exposure import rescale_intensity
from skimage.feature import hog

from src.cards.preprocess import CARD_SIZE, locate, resize, warp_card
from src.core.base import Prediction, Recognizer

MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "cards_classic.joblib"
HOG_SIZE = (64, 96)  # width, height
CELL = 16
BINS = 9
# chosen on train, checked on valid
MASK_PARAMS = {"sat_max": 80, "val_min": 130, "std_max": 3.0, "close": 13, "open_": 21}

hog_descriptor = cv2.HOGDescriptor(HOG_SIZE, (2 * CELL, 2 * CELL), (CELL, CELL), (CELL, CELL), BINS)


def card_gray(card: np.ndarray) -> np.ndarray:
    small = cv2.resize(card, HOG_SIZE, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)


def extract_features(card: np.ndarray) -> np.ndarray:
    # coarse hog of the whole card: index, pips and court art in one vector
    return hog_descriptor.compute(card_gray(card)).ravel()


def hog_image(gray: np.ndarray) -> np.ndarray:
    _, image = hog(gray, BINS, (CELL, CELL), (2, 2), visualize=True)
    image = np.sqrt(rescale_intensity(image, out_range=(0, 1)))
    return (image * 255).astype(np.uint8)


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max())
    return e / e.sum()


class CardsClassic(Recognizer):
    name = "Contour + HOG + SVM"

    def __init__(self, classes: list[str], model_path=MODEL_PATH):
        if not Path(model_path).exists():
            raise FileNotFoundError(f"model not found: {model_path}")
        super().__init__(classes)
        self.model = joblib.load(model_path)
        self.mask_params = dict(MASK_PARAMS)

    def _predict(self, image: np.ndarray) -> Prediction:
        small, scale = resize(image)
        mask, corners = locate(small, **self.mask_params)
        if corners is None:
            # no card found, classify the whole image
            card = cv2.resize(small, CARD_SIZE, interpolation=cv2.INTER_AREA)
        else:
            card = warp_card(small, corners)

        scores = self.model.decision_function([extract_features(card)])[0]
        best = int(np.argmax(scores))
        pred = Prediction(label=str(self.model.classes_[best]), confidence=float(softmax(scores)[best]))
        if corners is not None:
            x, y, w, h = cv2.boundingRect(np.round(corners / scale).astype(np.int32))
            pred.bbox = (x, y, x + w, y + h)

        if self.save_steps:
            pred.steps["Card mask"] = mask
            pred.steps["Detected card"] = self.draw_card(small, corners)
            pred.steps["Warped card"] = card
            gray = card_gray(card)
            pred.steps["Grayscale 64x96"] = gray
            pred.steps["HOG"] = hog_image(gray)
        return pred

    @staticmethod
    def draw_card(image: np.ndarray, corners: np.ndarray | None) -> np.ndarray:
        out = image.copy()
        if corners is not None:
            t = max(2, round(max(out.shape[:2]) / 200))
            cv2.polylines(out, [np.round(corners).astype(np.int32)], True, (0, 220, 0), t)
            for x, y in corners:
                cv2.circle(out, (round(x), round(y)), 2 * t, (107, 51, 200), -1)
        return out
