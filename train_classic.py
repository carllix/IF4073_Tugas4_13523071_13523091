import argparse

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.core.dataset import load_classes, load_split
from src.core.metrics import compute_metrics
from src.rps.classic import MODEL_PATH, extract_features
from src.rps.preprocess import preprocess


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


def main():
    parser = argparse.ArgumentParser(description="Train a classical recognizer on the train split")
    parser.add_argument("--task", choices=["rps"], required=True)
    parser.add_argument("--C", type=float, default=10, help="SVM regularization")
    args = parser.parse_args()

    if args.task == "rps":
        train_rps(args.C)


if __name__ == "__main__":
    main()
