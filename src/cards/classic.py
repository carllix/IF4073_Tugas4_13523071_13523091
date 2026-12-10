from pathlib import Path

import cv2
import joblib
import numpy as np
from skimage.exposure import rescale_intensity
from skimage.feature import hog

from src.cards.preprocess import CARD_SIZE, corner_crops, locate, resize, warp_card
from src.core.base import Prediction, Recognizer

MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "cards_classic.joblib"
INDEX_SIZE = (32, 80)  # width, height
CARD_HOG_SIZE = (64, 96)
CELL = 8
CARD_CELL = 16
BINS = 9
# chosen on train, checked on valid
MASK_PARAMS = {"sat_max": 15, "val_min": 130, "std_max": 3.0, "close": 9, "open_": 21}

hog_descriptor = cv2.HOGDescriptor(INDEX_SIZE, (2 * CELL, 2 * CELL), (CELL, CELL), (CELL, CELL), BINS)
card_hog = cv2.HOGDescriptor(
    CARD_HOG_SIZE, (2 * CARD_CELL, 2 * CARD_CELL), (CARD_CELL, CARD_CELL), (CARD_CELL, CARD_CELL), BINS
)


def index_gray(crop: np.ndarray) -> np.ndarray:
    small = cv2.resize(crop, INDEX_SIZE, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)


def color_features(crop: np.ndarray) -> np.ndarray:
    # red vs dark ink, hog is grayscale only
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    red = ((hsv[..., 0] < 10) | (hsv[..., 0] > 170)) & (hsv[..., 1] > 80)
    dark = (hsv[..., 2] < 200) & ~red
    return np.array([red.mean(), dark.mean()], np.float32) * 10


def extract_features(crop: np.ndarray, card: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(cv2.resize(card, CARD_HOG_SIZE, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    return np.concatenate([
        hog_descriptor.compute(index_gray(crop)).ravel(),
        color_features(crop),
        card_hog.compute(gray).ravel(),
    ])


def card_features(card: np.ndarray) -> np.ndarray:
    # one row per corner, the card is turned so that corner is top-left
    turned = cv2.rotate(card, cv2.ROTATE_180)
    return np.stack([extract_features(crop, view) for crop, view in zip(corner_crops(card), (card, turned))])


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

        # both corners vote
        scores = self.model.decision_function(card_features(card)).sum(0)
        best = int(np.argmax(scores))
        pred = Prediction(label=str(self.model.classes_[best]), confidence=float(softmax(scores)[best]))
        if corners is not None:
            x, y, w, h = cv2.boundingRect(np.round(corners / scale).astype(np.int32))
            pred.bbox = (x, y, x + w, y + h)

        if self.save_steps:
            pred.steps["Card mask"] = mask
            pred.steps["Detected card"] = self.draw_card(small, corners)
            pred.steps["Warped card"] = card
            top, bottom = corner_crops(card)
            gap = np.full((top.shape[0], 4, 3), 255, np.uint8)
            pred.steps["Index corners"] = np.hstack([top, gap, bottom])
            pred.steps["HOG (index)"] = hog_image(index_gray(top))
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
