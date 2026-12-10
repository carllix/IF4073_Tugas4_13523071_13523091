import json
from pathlib import Path

from src.cards.classic import CardsClassic
from src.core.base import Recognizer
from src.core.dataset import load_classes
from src.rps.classic import RPSClassic
from src.rps.detector import RPSDetector

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"
METHODS = ("classic", "yolo")
VARIANTS = {"rps": ("global", "detector")}
CONFIG_PATH = MODELS_DIR / "config.json"


def yolo_config(task: str) -> dict:
    if not CONFIG_PATH.exists():
        return {}
    return json.loads(CONFIG_PATH.read_text()).get(task, {})


def load_recognizer(task: str, method: str, variant: str | None = None, **kwargs) -> Recognizer:
    if method == "yolo":
        from src.yolo import YoloRecognizer  # ultralytics is slow to import

        weights = kwargs.pop("weights", None) or MODELS_DIR / f"yolo_{task}.pt"
        return YoloRecognizer(weights, **{**yolo_config(task), **kwargs})

    if method == "classic":
        if task == "rps" and variant in (None, "global"):
            return RPSClassic(load_classes("rps"), **kwargs)
        if task == "rps" and variant == "detector":
            return RPSDetector(load_classes("rps"), **kwargs)
        if task == "cards" and variant is None:
            return CardsClassic(load_classes("cards"), **kwargs)

    raise ValueError(f"unknown task/method/variant: {task}/{method}/{variant}")
