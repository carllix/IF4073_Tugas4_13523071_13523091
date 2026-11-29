import numpy as np

from src.core.base import Prediction, Recognizer


class CardsClassic(Recognizer):
    name = "Not implemented yet"

    def __init__(self, classes: list[str]):
        super().__init__(classes)

    def _predict(self, image: np.ndarray) -> Prediction:
        return Prediction()
