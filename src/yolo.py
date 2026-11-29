from pathlib import Path

import numpy as np
from ultralytics import YOLO

from src.core.base import Prediction, Recognizer


class YoloRecognizer(Recognizer):
    name = "YOLO"

    def __init__(self, weights, conf: float = 0.25, iou: float = 0.7, imgsz: int = 640, device: str = "cpu"):
        if not Path(weights).exists():
            raise FileNotFoundError(f"weights not found: {weights}")
        self.model = YOLO(str(weights))
        super().__init__(list(self.model.names.values()))
        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz
        self.device = device
        self.num_detections = 0

    def _predict(self, image: np.ndarray) -> Prediction:
        result = self.model.predict(
            image, conf=self.conf, iou=self.iou, imgsz=self.imgsz, device=self.device, verbose=False
        )[0]
        self.num_detections = len(result.boxes)
        if len(result.boxes) == 0:
            return Prediction()

        best = result.boxes[int(result.boxes.conf.argmax())]
        pred = Prediction(
            label=self.classes[int(best.cls)],
            confidence=float(best.conf),
            bbox=tuple(int(v) for v in best.xyxy[0].tolist()),
        )
        if self.save_steps:
            pred.steps["Detections"] = result.plot()
        return pred
