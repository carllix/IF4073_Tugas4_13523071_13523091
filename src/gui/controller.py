from pathlib import Path

import cv2
from PySide6.QtWidgets import QFileDialog

from src.cards.classic import MASK_PARAMS
from src.core.base import Prediction, Recognizer
from src.core.dataset import task_dir
from src.gui.loader import ModelLoader
from src.gui.webcam import CameraWorker
from src.gui.window import MODES, MainWindow, Mode, Param
from src.recognizers import yolo_config

YOLO_PARAMS = [
    Param("conf", "Confidence", 0.01, 1.0, 0.05, 2),
    Param("iou", "IoU (NMS)", 0.05, 1.0, 0.05, 2),
    Param("imgsz", "Image size", 320, 1920, 32),
]
CAMERA_PARAMS = [*YOLO_PARAMS, Param("camera", "Camera index", 0, 9, 1)]
CARDS_PARAMS = [
    Param("sat_max", "Max saturation", 0, 255, 1),
    Param("val_min", "Min brightness", 0, 255, 5),
    Param("std_max", "Max local std", 0.5, 30.0, 0.5, 1),
    Param("close", "Closing kernel", 1, 31, 2),
    Param("open_", "Opening kernel", 1, 61, 2),
]

PIPELINES = {
    "rps_global": "Grayscale, resize to 160×96, HOG over the whole image, RBF SVM.",
    "rps_detector": "Viola-Jones face, sliding-window HOG + linear SVM for hand windows, "
    "face-based filter, RBF SVM rescoring.",
    "rps_yolo": "YOLO11n fine-tuned on the train split. Highest-confidence box is the prediction.",
    "cards_classic": "White + flat HSV mask, morphology, largest card contour, perspective warp, HOG + ink colour "
    "of both index corners and a coarse HOG of the card, PCA, RBF SVM.",
    "cards_yolo": "YOLO11n fine-tuned on the train split. Highest-confidence box is the prediction.",
    "live_rps": "YOLO on every webcam frame. Thresholds apply immediately, the camera index on the next start.",
    "live_cards": "YOLO on every webcam frame. Thresholds apply immediately, the camera index on the next start.",
}


def mode_params(mode: Mode) -> list[Param]:
    if mode.source == "webcam":
        return CAMERA_PARAMS
    if mode.method == "yolo":
        return YOLO_PARAMS
    if mode.problem == "cards":
        return CARDS_PARAMS
    return []


def preset(mode: Mode) -> dict[str, float]:
    if mode.method == "yolo":
        values = {"conf": 0.25, "iou": 0.7, "imgsz": 640, **yolo_config(mode.problem)}
        if mode.source == "webcam":
            # cards fill less of a webcam frame than of a dataset image
            values.update(camera=0, imgsz=1280 if mode.problem == "cards" else 640)
        return values
    if mode.problem == "cards":
        return dict(MASK_PARAMS)
    return {}


class Controller:
    def __init__(self, window: MainWindow):
        self.window = window
        self.modes = {m.key: m for m in MODES}
        self.mode = MODES[0]
        self.image = None
        self.image_name = None
        self.last_pred: Prediction | None = None
        self.last_frame = None
        self.camera = None
        self.recognizers: dict[tuple, Recognizer] = {}
        self.missing: dict[tuple, str] = {}
        self.loader = None

        for key, button in window.mode_buttons.items():
            button.clicked.connect(lambda _, k=key: self.set_mode(self.modes[k]))
        window.upload_button.clicked.connect(self.choose_image)
        window.apply_button.clicked.connect(self.apply)
        window.reset_button.clicked.connect(self.reset)
        window.save_button.clicked.connect(self.save)
        window.preset_button.clicked.connect(self.load_preset)
        self.load_recognizers()
        self.set_mode(self.mode)

    def load_recognizers(self):
        keys = list(dict.fromkeys((m.problem, m.method, m.variant) for m in MODES))
        self.loader = ModelLoader(keys)
        self.loader.progress.connect(lambda text: self.window.set_status(text))
        self.loader.loaded.connect(self.model_loaded)
        self.loader.missing.connect(self.missing.__setitem__)
        self.loader.finished.connect(self.models_ready)
        self.loader.start()

    @property
    def loading(self) -> bool:
        return self.loader is not None and self.loader.isRunning()

    def model_loaded(self, key: tuple, recognizer: Recognizer):
        self.recognizers[key] = recognizer
        if key == self.key:
            self.apply_params()

    def models_ready(self):
        self.loader = None
        self.ready_status()

    @property
    def key(self) -> tuple:
        return self.mode.problem, self.mode.method, self.mode.variant

    @property
    def recognizer(self) -> Recognizer | None:
        return self.recognizers.get(self.key)

    def ready_status(self):
        if self.loading:
            return
        if self.key in self.missing:
            self.window.set_status(f"Model file missing: models/{self.missing[self.key]}", ok=False)
        else:
            self.window.set_status(f"{self.mode.title} ready")

    def set_mode(self, mode: Mode):
        self.stop_camera()
        problem_changed = mode.problem != self.mode.problem
        self.mode = mode
        self.window.set_mode(mode, PIPELINES[mode.key], mode_params(mode))
        self.window.set_param_values(preset(mode))
        self.apply_params()
        for box in self.window.param_inputs.values():
            box.valueChanged.connect(self.apply_params)
        self.last_pred = None
        if problem_changed:
            self.clear_image()
        self.ready_status()

    def apply_params(self):
        recognizer = self.recognizer
        if recognizer is None:
            return
        for key, value in self.window.param_values().items():
            if key in getattr(recognizer, "mask_params", {}):
                recognizer.mask_params[key] = int(value) if isinstance(MASK_PARAMS[key], int) else value
            elif key in ("conf", "iou"):
                setattr(recognizer, key, value)
            elif key == "imgsz":
                recognizer.imgsz = int(value)

    def load_preset(self):
        self.window.set_param_values(preset(self.mode))
        self.apply_params()

    def clear_image(self):
        self.image = None
        self.image_name = None
        self.window.show_input(None)

    def choose_image(self):
        start = task_dir(self.mode.problem) / "test" / "images"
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
        self.image_name = Path(path).stem
        self.last_pred = None
        self.window.set_file_name(Path(path).name)
        self.window.show_input(image)
        self.window.clear_result()
        self.ready_status()

    def apply(self):
        if self.recognizer is None:
            if self.loading:
                self.window.set_status("Models are still loading, try again in a moment.", ok=False)
            else:
                self.ready_status()
            return
        if self.mode.source == "webcam":
            self.toggle_camera()
            return
        if self.image is None:
            self.window.set_status("Upload an image first.", ok=False)
            return

        recognizer = self.recognizer
        self.apply_params()
        recognizer.save_steps = True
        try:
            pred = recognizer.predict(self.image)
        except Exception as e:
            self.window.set_status(f"Recognition failed: {e}", ok=False)
            return
        self.last_pred = pred
        self.window.show_prediction(pred, recognizer.name)
        self.ready_status()

    def reset(self):
        self.stop_camera()
        self.clear_image()
        self.last_pred = None
        self.window.clear_result()
        self.load_preset()
        self.ready_status()

    def save(self):
        if self.mode.source == "webcam":
            images = {"live": self.last_frame} if self.last_frame is not None else {}
        elif self.last_pred is not None:
            images = {"input": self.image, **self.last_pred.steps}
        else:
            images = {}
        if not images:
            hint = "Start the camera first." if self.mode.source == "webcam" else "Press Apply first."
            self.window.set_status(f"Nothing to save yet. {hint}", ok=False)
            return

        folder = QFileDialog.getExistingDirectory(self.window, "Save result to folder", str(Path.home()))
        if not folder:
            return
        stem = f"{self.image_name or 'webcam'}_{self.mode.key}"
        for i, (name, image) in enumerate(images.items()):
            step = name.lower().replace(" ", "_").replace("/", "-").replace("+", "")
            cv2.imwrite(str(Path(folder) / f"{stem}_{i}_{step}.png"), image)
        if self.last_pred is not None:
            pred = self.last_pred
            conf = "-" if pred.confidence is None else f"{pred.confidence:.4f}"
            summary = f"mode: {self.mode.title}\nlabel: {pred.label}\nconfidence: {conf}\ntime_ms: {pred.time_ms:.2f}\n"
            (Path(folder) / f"{stem}_result.txt").write_text(summary)
        self.window.set_status(f"Saved {len(images)} image(s) to {folder}")

    def toggle_camera(self):
        if self.camera is not None:
            self.stop_camera()
            return
        self.apply_params()
        camera = int(self.window.param_values().get("camera", 0))
        self.camera = CameraWorker(self.recognizer, camera)
        self.camera.frame_ready.connect(self.show_frame)
        self.camera.failed.connect(self.camera_failed)
        self.camera.start()
        self.window.set_camera_running(True)
        self.window.stat_values["pipeline"].setText(self.recognizer.name)
        self.window.set_status(f"Camera {camera} live")

    def show_frame(self, frame, pred: Prediction, fps: float):
        self.last_frame = frame
        self.last_pred = pred
        self.window.show_camera_frame(frame, pred, fps)

    def camera_failed(self, message: str):
        self.stop_camera()
        self.window.set_status(message, ok=False)

    def shutdown(self):
        self.stop_camera()
        if self.loader is not None:
            self.loader.wait()

    def stop_camera(self):
        if self.camera is None:
            return
        self.camera.frame_ready.disconnect()
        self.camera.failed.disconnect()
        self.camera.stop()
        self.camera = None
        self.window.set_camera_running(False)
