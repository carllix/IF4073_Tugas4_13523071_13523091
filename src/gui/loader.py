import numpy as np
from PySide6.QtCore import QThread, Signal


class ModelLoader(QThread):
    progress = Signal(str)
    loaded = Signal(object, object)  # key, recognizer
    missing = Signal(object, str)  # key, file name

    def __init__(self, keys: list[tuple]):
        super().__init__()
        self.keys = keys

    def run(self):
        from src.recognizers import load_recognizer

        for i, key in enumerate(self.keys):
            self.progress.emit(f"Loading models {i + 1}/{len(self.keys)}…")
            try:
                recognizer = load_recognizer(*key)
            except FileNotFoundError as e:
                self.missing.emit(key, str(e).split(": ", 1)[-1].rsplit("/", 1)[-1])
                continue
            # warm-up, keeps lazy init out of the processing time
            recognizer.save_steps = False
            recognizer.predict(np.zeros((480, 640, 3), np.uint8))
            self.loaded.emit(key, recognizer)
