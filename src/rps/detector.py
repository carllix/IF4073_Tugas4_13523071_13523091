from pathlib import Path

import cv2
import joblib
import numpy as np
from skimage.exposure import rescale_intensity
from skimage.feature import hog

from src.core.base import Prediction, Recognizer

MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "rps_detector.joblib"
MAX_SIDE = 480
WIN = 64
CELL = 8
SIDES = [56, 80, 112, 150, 200]
ASPECTS = [0.5, 0.75, 1.0, 1.4, 2.0, 2.8]  # width / height
TOP_K = 60
BACKGROUND = "background"

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
hog_descriptor = cv2.HOGDescriptor((WIN, WIN), (2 * CELL, 2 * CELL), (CELL, CELL), (CELL, CELL), 9)


def resize(image: np.ndarray) -> np.ndarray:
    h, w = image.shape[:2]
    scale = MAX_SIDE / max(h, w)
    return cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)


def skin_mask(image: np.ndarray) -> np.ndarray:
    ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
    return cv2.inRange(ycrcb, (0, 135, 85), (255, 180, 135)).astype(np.float32) / 255


def find_face(gray: np.ndarray) -> np.ndarray | None:
    faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(24, 24))
    if len(faces) == 0:
        return None
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    return np.array([x, y, x + w, y + h])


def box_iou(boxes: np.ndarray, box) -> np.ndarray:
    iw = (np.minimum(boxes[:, 2], box[2]) - np.maximum(boxes[:, 0], box[0])).clip(0)
    ih = (np.minimum(boxes[:, 3], box[3]) - np.maximum(boxes[:, 1], box[1])).clip(0)
    inter = iw * ih
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / (area + (box[2] - box[0]) * (box[3] - box[1]) - inter)


def sliding_windows(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    integral = cv2.integral(skin_mask(image))
    H, W = gray.shape
    all_boxes, all_feats = [], []

    for side in SIDES:
        for aspect in ASPECTS:
            bw, bh = side * np.sqrt(aspect), side / np.sqrt(aspect)
            if bw > W or bh > H:
                continue
            sx, sy = WIN / bw, WIN / bh
            level = cv2.resize(gray, (int(W * sx), int(H * sy)), interpolation=cv2.INTER_AREA)
            if level.shape[0] < WIN or level.shape[1] < WIN:
                continue

            feats = hog_descriptor.compute(level, (CELL, CELL)).reshape(-1, hog_descriptor.getDescriptorSize())
            nx = (level.shape[1] - WIN) // CELL + 1
            ny = (level.shape[0] - WIN) // CELL + 1
            ys, xs = np.mgrid[0:ny, 0:nx]
            x1, y1 = xs.ravel() * CELL / sx, ys.ravel() * CELL / sy
            boxes = np.stack([x1, y1, np.minimum(x1 + bw, W), np.minimum(y1 + bh, H)], 1).astype(int)

            x1, y1, x2, y2 = boxes.T
            skin = integral[y2, x2] - integral[y1, x2] - integral[y2, x1] + integral[y1, x1]
            skin = skin / ((x2 - x1) * (y2 - y1)).clip(1)
            all_boxes.append(boxes)
            all_feats.append(np.hstack([feats, skin[:, None]]).astype(np.float32))

    return np.vstack(all_boxes), np.vstack(all_feats)


def patch_features(image: np.ndarray, box) -> np.ndarray:
    x1, y1, x2, y2 = map(int, box)
    patch = image[y1:y2, x1:x2]
    gray = cv2.resize(cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY), (WIN, WIN), interpolation=cv2.INTER_AREA)
    return np.hstack([hog_descriptor.compute(gray).ravel(), [skin_mask(patch).mean()]]).astype(np.float32)


def face_prior(boxes: np.ndarray, face: np.ndarray) -> np.ndarray:
    face_size = np.sqrt((face[2] - face[0]) * (face[3] - face[1]))
    face_centre = (face[:2] + face[2:]) / 2
    size = np.sqrt((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])) / face_size
    centre = ((boxes[:, :2] + boxes[:, 2:]) / 2 - face_centre) / face_size
    return np.column_stack([size, centre])


def hand_score(model, feats: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    scores = model.decision_function(feats)
    classes = list(model.classes_)
    bg = classes.index(BACKGROUND)
    hand = [i for i in range(len(classes)) if i != bg]
    return scores[:, hand].max(1) - scores[:, bg], np.array(classes)[hand][scores[:, hand].argmax(1)]


def candidates(model: dict, image: np.ndarray, face) -> tuple[np.ndarray, np.ndarray]:
    boxes, feats = sliding_windows(image)
    score, _ = hand_score(model["linear"], feats)
    keep = np.ones(len(boxes), bool)
    if face is not None:
        rel = face_prior(boxes, face)
        lo, hi = model["prior"]
        keep = np.all((rel >= lo) & (rel <= hi), 1) & (box_iou(boxes, face) < 0.3)
        if keep.sum() < 5:
            keep[:] = True
    idx = np.where(keep)[0]
    idx = idx[np.argsort(-score[idx])][:TOP_K]
    return boxes[idx], feats[idx]


class RPSDetector(Recognizer):
    name = "HOG-SVM sliding window detector"

    def __init__(self, classes: list[str], model_path=MODEL_PATH):
        if not Path(model_path).exists():
            raise FileNotFoundError(f"model not found: {model_path}")
        super().__init__(classes)
        self.model = joblib.load(model_path)

    def _predict(self, image: np.ndarray) -> Prediction:
        small = resize(image)
        face = find_face(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
        boxes, feats = candidates(self.model, small, face)
        score, labels = hand_score(self.model["rescorer"], feats)
        best = int(score.argmax())

        scale = image.shape[1] / small.shape[1]
        box = boxes[best]
        pred = Prediction(
            label=str(labels[best]),
            confidence=float(1 / (1 + np.exp(-score[best]))),
            bbox=tuple(int(v * scale) for v in box),
        )
        if self.save_steps:
            pred.steps.update(self.draw_steps(small, face, boxes, box))
        return pred

    def draw_steps(self, small, face, boxes, box) -> dict[str, np.ndarray]:
        search = small.copy()
        for b in boxes[:15]:
            cv2.rectangle(search, tuple(b[:2]), tuple(b[2:]), (0, 200, 255), 1)
        if face is not None:
            cv2.rectangle(search, tuple(face[:2]), tuple(face[2:]), (255, 120, 0), 2)

        result = small.copy()
        cv2.rectangle(result, tuple(box[:2]), tuple(box[2:]), (0, 220, 0), 2)

        x1, y1, x2, y2 = box
        crop = cv2.resize(cv2.cvtColor(small[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY), (WIN * 2, WIN * 2))
        _, hog_image = hog(crop, 9, (CELL * 2, CELL * 2), (2, 2), visualize=True)
        hog_image = (np.sqrt(rescale_intensity(hog_image, out_range=(0, 1))) * 255).astype(np.uint8)

        return {
            "Face and candidates": search,
            "Detected hand": result,
            "Hand crop": crop,
            "HOG of hand": hog_image,
        }
