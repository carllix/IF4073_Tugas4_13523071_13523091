from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml

DATASET_DIR = Path(__file__).resolve().parents[2] / "dataset"
TASKS = {"rps": "rock-paper-scissors", "cards": "playing-cards"}
SPLITS = ("train", "valid", "test")


@dataclass
class Sample:
    image_path: Path
    label: str
    box: tuple[float, float, float, float] | None = None  # cx, cy, w, h (normalized)

    def load_image(self) -> np.ndarray:
        return cv2.imread(str(self.image_path))

    def bbox(self, width: int, height: int) -> tuple[int, int, int, int]:
        cx, cy, w, h = self.box
        x1 = round((cx - w / 2) * width)
        y1 = round((cy - h / 2) * height)
        x2 = round((cx + w / 2) * width)
        y2 = round((cy + h / 2) * height)
        return max(x1, 0), max(y1, 0), min(x2, width), min(y2, height)


def task_dir(task: str) -> Path:
    if task not in TASKS:
        raise ValueError(f"unknown task '{task}', choose from {list(TASKS)}")
    return DATASET_DIR / TASKS[task]


def data_yaml(task: str) -> Path:
    return task_dir(task) / "data.yaml"


def load_classes(task: str) -> list[str]:
    with open(data_yaml(task)) as f:
        return yaml.safe_load(f)["names"]


def load_folder(task: str, folder: Path) -> list[Sample]:
    classes = load_classes(task)
    samples = []
    for image_path in sorted(Path(folder).iterdir()):
        if image_path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        label = image_path.stem.split("_")[0]
        if label not in classes:
            raise ValueError(f"{image_path.name}: '{label}' is not a {task} class")
        samples.append(Sample(image_path, label))
    return samples


def load_split(task: str, split: str) -> list[Sample]:
    if split not in SPLITS:
        raise ValueError(f"unknown split '{split}', choose from {SPLITS}")

    classes = load_classes(task)
    image_dir = task_dir(task) / split / "images"
    label_dir = task_dir(task) / split / "labels"

    samples = []
    for image_path in sorted(image_dir.iterdir()):
        if image_path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        line = (label_dir / f"{image_path.stem}.txt").read_text().split("\n")[0]
        class_id, *box = line.split()
        samples.append(Sample(image_path, classes[int(class_id)], tuple(map(float, box))))
    return samples
