import time
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Prediction:
    label: str | None = None
    confidence: float | None = None
    bbox: tuple[int, int, int, int] | None = None  # x1, y1, x2, y2
    steps: dict[str, np.ndarray] = field(default_factory=dict)
    time_ms: float = 0.0


class Recognizer:
    name = "base"

    def __init__(self, classes: list[str]):
        self.classes = classes
        self.save_steps = True

    def predict(self, image: np.ndarray) -> Prediction:
        start = time.perf_counter()
        pred = self._predict(image)
        pred.time_ms = (time.perf_counter() - start) * 1000
        return pred

    def _predict(self, image: np.ndarray) -> Prediction:
        raise NotImplementedError
