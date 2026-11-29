import time

import cv2
from PySide6.QtCore import QThread, Signal

from src.core.base import Recognizer


class CameraWorker(QThread):
    frame_ready = Signal(object, object, float)
    failed = Signal(str)

    def __init__(self, recognizer: Recognizer, source=0):
        super().__init__()
        self.recognizer = recognizer
        self.source = source
        self.running = False

    def run(self):
        cap = cv2.VideoCapture(self.source)
        if not cap.isOpened():
            self.failed.emit(
                "Couldn't open the webcam. Close other apps using it and allow camera access "
                "for your terminal in System Settings > Privacy & Security > Camera."
            )
            return

        self.running = True
        self.recognizer.save_steps = True
        fps = 0.0
        last = time.perf_counter()
        try:
            while self.running:
                ok, frame = cap.read()
                if not ok:
                    self.failed.emit("The webcam stopped sending frames.")
                    break

                pred = self.recognizer.predict(frame)
                shown = pred.steps.get("Detections", frame)

                now = time.perf_counter()
                current = 1 / max(now - last, 1e-6)
                fps = current if fps == 0 else 0.9 * fps + 0.1 * current
                last = now
                self.frame_ready.emit(shown, pred, fps)
        finally:
            cap.release()

    def stop(self):
        self.running = False
        self.wait()
