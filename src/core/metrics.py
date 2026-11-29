import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

NONE = "none"  # failed recognition


def compute_metrics(y_true: list[str], y_pred: list[str | None], classes: list[str]) -> dict:
    y_pred = [p if isinstance(p, str) else NONE for p in y_pred]
    cm = confusion_matrix(y_true, y_pred, labels=classes + [NONE])[: len(classes)]
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, labels=classes, average="macro", zero_division=0),
        "failed": y_pred.count(NONE),
        "confusion_matrix": cm,
    }


def plot_confusion_matrix(cm: np.ndarray, classes: list[str], title: str, path):
    cols = classes + [NONE] if cm[:, -1].any() else classes
    cm = cm[:, : len(cols)]

    size = max(5, len(classes) * 0.3)
    fig, ax = plt.subplots(figsize=(size + 1, size))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046)

    ax.set_xticks(range(len(cols)), cols, rotation=90)
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)

    if len(classes) <= 10:
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                color = "white" if cm[i, j] > cm.max() / 2 else "black"
                ax.text(j, i, cm[i, j], ha="center", va="center", color=color)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
