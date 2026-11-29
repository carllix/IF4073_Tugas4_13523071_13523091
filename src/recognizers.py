from pathlib import Path

from src.cards.classic import CardsClassic
from src.core.base import Recognizer
from src.core.dataset import load_classes
from src.rps.classic import RPSClassic
from src.yolo import YoloRecognizer

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"
METHODS = ("classic", "yolo")


def load_recognizer(task: str, method: str, **kwargs) -> Recognizer:
    if method == "yolo":
        weights = kwargs.pop("weights", None) or MODELS_DIR / f"yolo_{task}.pt"
        return YoloRecognizer(weights, **kwargs)

    if method == "classic":
        if task == "rps":
            return RPSClassic(load_classes("rps"), **kwargs)
        if task == "cards":
            return CardsClassic(load_classes("cards"), **kwargs)

    raise ValueError(f"unknown task/method: {task}/{method}")
