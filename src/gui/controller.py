import random
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtWidgets import QFileDialog

from src.core.base import Prediction, Recognizer
from src.core.dataset import TASKS, load_classes, task_dir
from src.gui.webcam import CameraWorker
from src.gui.window import MainWindow
from src.recognizers import METHODS, VARIANTS, load_recognizer

TASK_NAMES = {"rps": "rock paper scissors", "cards": "cards"}
METHOD_NAMES = {"classic": "classical", "yolo": "YOLO"}
VARIANT_NAMES = {"global": "global HOG", "detector": "HOG detector"}


class DummyRecognizer(Recognizer):
    name = "Placeholder (no model file)"

    def _predict(self, image: np.ndarray) -> Prediction:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        steps = {}
        if self.save_steps:
            steps = {"Grayscale": gray, "Canny edges": cv2.Canny(gray, 100, 200)}
        return Prediction(label=random.choice(self.classes), confidence=random.random(), steps=steps)


class Controller:
    def __init__(self, window: MainWindow):
        self.window = window
        self.problem = "rps"
        self.method = "classic"
        self.variant = VARIANTS["rps"][0]
        self.source = "image"
        self.image = None
        self.camera = None
        self.recognizers, missing = self.load_recognizers()

        if missing:
            self.ready_status = (f"Missing model: {', '.join(missing)}", False)
        else:
            self.ready_status = ("Models ready", True)
        window.set_status(*self.ready_status)

        for key, button in window.problem_buttons.items():
            button.clicked.connect(lambda _, k=key: self.set_problem(k))
        for key, button in window.method_buttons.items():
            button.clicked.connect(lambda _, k=key: self.set_method(k))
        for key, button in window.variant_buttons.items():
            button.clicked.connect(lambda _, k=key: self.set_variant(k))
        for key, button in window.source_buttons.items():
            button.clicked.connect(lambda _, k=key: self.set_source(k))
        window.choose_button.clicked.connect(self.choose_image)
        window.process_button.clicked.connect(self.process)
        window.conf_slider.valueChanged.connect(self.apply_thresholds)
        window.iou_slider.valueChanged.connect(self.apply_thresholds)
        self.update_view()

    def load_recognizers(self) -> tuple[dict, list[str]]:
        recognizers, missing = {}, []
        for task in TASKS:
            for method in METHODS:
                variants = VARIANTS.get(task, [None]) if method == "classic" else [None]
                for variant in variants:
                    try:
                        recognizers[task, method, variant] = load_recognizer(task, method, variant)
                    except FileNotFoundError:
                        recognizers[task, method, variant] = DummyRecognizer(load_classes(task))
                        name = VARIANT_NAMES.get(variant, METHOD_NAMES[method])
                        missing.append(f"{name} for {TASK_NAMES[task]}")
        return recognizers, missing

    def has_variants(self, method: str) -> bool:
        return method == "classic" and self.problem in VARIANTS

    def get_recognizer(self, method: str) -> Recognizer:
        variant = self.variant if self.has_variants(method) else None
        return self.recognizers[self.problem, method, variant]

    @property
    def recognizer(self) -> Recognizer:
        return self.get_recognizer(self.method)

    def apply_thresholds(self):
        yolo = self.get_recognizer("yolo")
        if hasattr(yolo, "conf"):
            yolo.conf = self.window.conf_slider.value() / 100
            yolo.iou = self.window.iou_slider.value() / 100

    def update_view(self):
        yolo = self.get_recognizer("yolo")
        if hasattr(yolo, "conf"):
            self.window.set_thresholds(yolo.conf, yolo.iou)
        self.window.show_variants(self.has_variants(self.method))
        self.window.set_mode(self.method, self.source)
        self.window.clear_result()

    def set_problem(self, problem: str):
        self.stop_camera()
        self.problem = problem
        self.image = None
        self.window.show_input(None)
        self.update_view()

    def set_method(self, method: str):
        self.stop_camera()
        self.method = method
        if method == "classic" and self.source == "webcam":
            self.source = "image"
            self.window.source_buttons["image"].setChecked(True)
        self.update_view()

    def set_variant(self, variant: str):
        self.variant = variant
        self.update_view()

    def set_source(self, source: str):
        self.stop_camera()
        self.source = source
        self.update_view()

    def choose_image(self):
        start = task_dir(self.problem) / "test" / "images"
        path, _ = QFileDialog.getOpenFileName(
            self.window, "Open image", str(start if start.exists() else Path.home()), "Images (*.jpg *.jpeg *.png *.bmp)"
        )
        if not path:
            return
        image = cv2.imread(path)
        if image is None:
            self.window.set_status("Couldn't read that file. Pick a JPG or PNG image.", ok=False)
            return
        self.image = image
        self.window.set_file_name(Path(path).name)
        self.window.show_input(image)
        self.window.clear_result()

    def process(self):
        if self.source == "webcam":
            self.toggle_camera()
            return
        if self.image is None:
            self.window.set_status("Open an image first.", ok=False)
            return

        recognizer = self.recognizer
        recognizer.save_steps = True
        try:
            pred = recognizer.predict(self.image)
        except Exception as e:
            self.window.set_status(f"Recognition failed: {e}", ok=False)
            return
        self.window.set_status(*self.ready_status)
        self.window.show_prediction(pred, recognizer.name)

    def toggle_camera(self):
        if self.camera is not None:
            self.stop_camera()
            return
        recognizer = self.recognizer
        self.camera = CameraWorker(recognizer)
        self.camera.frame_ready.connect(self.window.show_camera_frame)
        self.camera.failed.connect(self.camera_failed)
        self.camera.start()
        self.window.set_camera_running(True)
        self.window.set_status(*self.ready_status)
        self.window.stat_values["pipeline"].setText(recognizer.name)

    def camera_failed(self, message: str):
        self.stop_camera()
        self.window.set_status(message, ok=False)

    def stop_camera(self):
        if self.camera is None:
            return
        self.camera.frame_ready.disconnect()
        self.camera.failed.disconnect()
        self.camera.stop()
        self.camera = None
        self.window.set_camera_running(False)
