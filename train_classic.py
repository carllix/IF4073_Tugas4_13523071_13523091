import argparse
import time

import cv2
import joblib
import numpy as np
from joblib import Parallel, delayed
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

from src.cards import classic as cards
from src.cards.preprocess import CARD_SIZE, locate, warp_card
from src.core.dataset import load_classes, load_split
from src.core.metrics import compute_metrics
from src.rps import detector
from src.rps.classic import MODEL_PATH, extract_features
from src.rps.preprocess import preprocess

rng = np.random.default_rng(0)


def rps_features(samples, flip: bool = False) -> tuple[np.ndarray, list[str]]:
    X, y = [], []
    for s in samples:
        gray = preprocess(s.load_image())
        X.append(extract_features(gray))
        y.append(s.label)
        if flip:
            X.append(extract_features(gray[:, ::-1]))
            y.append(s.label)
    return np.array(X), y


def train_rps(C: float):
    X_train, y_train = rps_features(load_split("rps", "train"), flip=True)
    X_valid, y_valid = rps_features(load_split("rps", "valid"))
    print(f"train {X_train.shape}, valid {X_valid.shape}")

    svm = CalibratedClassifierCV(SVC(C=C), ensemble=False)
    model = make_pipeline(StandardScaler(), svm)
    model.fit(X_train, y_train)

    m = compute_metrics(y_valid, list(model.predict(X_valid)), load_classes("rps"))
    print(f"valid accuracy {m['accuracy']:.3f}, macro F1 {m['macro_f1']:.3f}")

    joblib.dump(model, MODEL_PATH)
    print(f"saved {MODEL_PATH}")


def load_small(samples):
    images, boxes = [], []
    for s in samples:
        image = detector.resize(s.load_image())
        h, w = image.shape[:2]
        images.append(image)
        boxes.append(np.array(s.bbox(w, h)))
    return images, boxes, [s.label for s in samples]


def jitter(box, image, n: int, sd: float = 0.06) -> list:
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    H, W = image.shape[:2]
    out = [box]
    for _ in range(n):
        dx, dy = rng.normal(0, sd, 2) * (w, h)
        s = np.exp(rng.normal(0, 0.08))
        cx, cy = (x1 + x2) / 2 + dx, (y1 + y2) / 2 + dy
        out.append((max(0, cx - w * s / 2), max(0, cy - h * s / 2), min(W, cx + w * s / 2), min(H, cy + h * s / 2)))
    return out


def image_patches(image, boxes) -> list:
    return [detector.patch_features(image, b) for b in boxes]


def hand_patches(run, images, boxes, labels, n_jitter: int):
    jobs, y = [], []
    for image, box, label in zip(images, boxes, labels):
        W = image.shape[1]
        flipped = (image[:, ::-1].copy(), (W - box[2], box[1], W - box[0], box[3]))
        for img, b in [(image, box), flipped]:
            jobs.append((img, jitter(b, img, n_jitter)))
            y += [label] * (n_jitter + 1)
    feats = run(delayed(image_patches)(img, jb) for img, jb in jobs)
    return [f for fs in feats for f in fs], y


def random_negatives(image, box, n: int, seed: int):
    boxes, feats = detector.sliding_windows(image)
    far = np.where(detector.box_iou(boxes, box) < 0.3)[0]
    return feats[np.random.default_rng(seed).choice(far, n, replace=False)]


def hard_negatives(model, image, box, n: int):
    boxes, feats = detector.sliding_windows(image)
    score, _ = detector.hand_score(model, feats)
    far = np.where(detector.box_iou(boxes, box) < 0.3)[0]
    return feats[far[np.argsort(-score[far])][:n]]


def candidate_negatives(model, image, box, face, n: int):
    boxes, feats = detector.candidates(model, image, face)
    return feats[detector.box_iou(boxes, box) < 0.3][:n]


def linear_svm(X, y):
    return make_pipeline(StandardScaler(), LinearSVC(C=0.05, class_weight="balanced", max_iter=4000)).fit(X, y)


def train_rps_detector(C: float, jobs: int):
    start = time.time()
    run = Parallel(n_jobs=jobs)
    images, boxes, labels = load_small(load_split("rps", "train"))

    X, y = hand_patches(run, images, boxes, labels, n_jitter=3)
    neg = run(delayed(random_negatives)(im, b, 30, i) for i, (im, b) in enumerate(zip(images, boxes)))
    X, y = np.vstack([X, *neg]), y + [detector.BACKGROUND] * sum(len(n) for n in neg)
    linear = linear_svm(X, y)
    print(f"linear: {len(y)} samples, {time.time() - start:.0f}s")

    for i in range(2):
        hard = run(delayed(hard_negatives)(linear, im, b, 15) for im, b in zip(images, boxes))
        X, y = np.vstack([X, *hard]), y + [detector.BACKGROUND] * sum(len(h) for h in hard)
        linear = linear_svm(X, y)
        print(f"hard negative round {i + 1}: {len(y)} samples, {time.time() - start:.0f}s")

    faces = [detector.find_face(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)) for im in images]
    rel = np.vstack([detector.face_prior(b[None], f) for b, f in zip(boxes, faces) if f is not None])
    model = {"linear": linear, "prior": (np.percentile(rel, 1, 0), np.percentile(rel, 99, 0))}
    print(f"faces found {len(rel)}/{len(images)}, prior {model['prior']}")

    X, y = hand_patches(run, images, boxes, labels, n_jitter=2)
    neg = run(delayed(candidate_negatives)(model, im, b, f, 12) for im, b, f in zip(images, boxes, faces))
    X, y = np.vstack([X, *neg]), y + [detector.BACKGROUND] * sum(len(n) for n in neg)
    rescorer = make_pipeline(StandardScaler(), PCA(200, random_state=0), SVC(C=C, class_weight="balanced"))
    model["rescorer"] = rescorer.fit(X, y)
    print(f"rescorer: {len(y)} samples, {time.time() - start:.0f}s")

    joblib.dump(model, detector.MODEL_PATH)
    print(f"saved {detector.MODEL_PATH}")

    recognizer = detector.RPSDetector(load_classes("rps"))
    recognizer.save_steps = False
    valid = load_split("rps", "valid")
    preds, hits = [], []
    for s in valid:
        image = s.load_image()
        pred = recognizer.predict(image)
        h, w = image.shape[:2]
        preds.append(pred.label)
        hits.append(detector.box_iou(np.array([pred.bbox]), s.bbox(w, h))[0] >= 0.5)
    m = compute_metrics([s.label for s in valid], preds, load_classes("rps"))
    print(f"valid accuracy {m['accuracy']:.3f}, macro F1 {m['macro_f1']:.3f}, hand IoU>=0.5 {np.mean(hits):.2f}")


def card_sample(sample) -> tuple[np.ndarray, bool]:
    image = sample.load_image()
    _, corners = locate(image, **cards.MASK_PARAMS)
    if corners is None:
        return cv2.resize(image, CARD_SIZE, interpolation=cv2.INTER_AREA), False
    return warp_card(image, corners), True


def train_cards(C: float, pca: int, jobs: int):
    start = time.time()
    run = Parallel(n_jobs=jobs)
    train = run(delayed(card_sample)(s) for s in load_split("cards", "train"))
    print(f"train cards localized {np.mean([found for _, found in train]):.3f}, {time.time() - start:.0f}s")

    # a warped card can come out upside down, so the 180 degree turn is added as a second sample
    cards_train = [view for card, _ in train for view in (card, cv2.rotate(card, cv2.ROTATE_180))]
    X = np.array(run(delayed(cards.extract_features)(card) for card in cards_train))
    y = np.repeat([s.label for s in load_split("cards", "train")], 2)
    model = make_pipeline(StandardScaler(), PCA(pca, random_state=0), SVC(C=C))
    model.fit(X, y)
    print(f"fit {X.shape}, {time.time() - start:.0f}s")

    joblib.dump(model, cards.MODEL_PATH)
    print(f"saved {cards.MODEL_PATH}")

    recognizer = cards.CardsClassic(load_classes("cards"))
    recognizer.save_steps = False
    valid = load_split("cards", "valid")
    preds = run(delayed(recognizer.predict)(s.load_image()) for s in valid)
    m = compute_metrics([s.label for s in valid], [p.label for p in preds], load_classes("cards"))
    print(f"valid accuracy {m['accuracy']:.3f}, macro F1 {m['macro_f1']:.3f}, {time.time() - start:.0f}s")


def main():
    parser = argparse.ArgumentParser(description="Train a classical recognizer on the train split")
    parser.add_argument("--task", choices=["rps", "cards"], required=True)
    parser.add_argument("--variant", choices=["global", "detector"], default="global")
    parser.add_argument("--C", type=float, help="SVM regularization, default 10 for rps and 1 for cards")
    parser.add_argument("--pca", type=int, default=50, help="PCA components, cards only")
    parser.add_argument("--jobs", type=int, default=4, help="parallel workers for the detector and cards")
    args = parser.parse_args()

    if args.task == "cards":
        train_cards(args.C or 1, args.pca, args.jobs)
    elif args.variant == "detector":
        train_rps_detector(args.C or 10, args.jobs)
    else:
        train_rps(args.C or 10)


if __name__ == "__main__":
    main()
