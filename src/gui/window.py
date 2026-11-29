import cv2
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSizePolicy,
    QSlider,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from src.core.base import Prediction

PROBLEMS = [("rps", "Rock paper scissors"), ("cards", "Playing cards")]
METHODS = [("classic", "Classical"), ("yolo", "YOLO")]
VARIANTS = [("global", "Global HOG"), ("detector", "HOG detector")]
SOURCES = [("image", "Image file"), ("webcam", "Webcam")]


def to_pixmap(image: np.ndarray) -> QPixmap:
    if image.dtype == bool:
        image = image.astype(np.uint8) * 255
    elif image.dtype != np.uint8:
        image = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    image = np.ascontiguousarray(image)
    h, w = image.shape[:2]
    qimage = QImage(image.data, w, h, image.strides[0], QImage.Format.Format_BGR888)
    return QPixmap.fromImage(qimage.copy())


def refresh_style(widget: QWidget):
    widget.style().unpolish(widget)
    widget.style().polish(widget)


def make_label(text: str, name: str) -> QLabel:
    label = QLabel(text)
    label.setObjectName(name)
    return label


class ImageView(QLabel):
    def __init__(self, placeholder: str = "", min_height: int = 300):
        super().__init__()
        self.setObjectName("imageView")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setWordWrap(True)
        self.setMinimumSize(120, min_height)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.placeholder = placeholder
        self.pixmap_ = None
        self.set_image(None)

    def set_image(self, image: np.ndarray | None):
        self.pixmap_ = None if image is None else to_pixmap(image)
        self.update_view()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.update_view()

    def update_view(self):
        if self.pixmap_ is None:
            self.clear()
            self.setText(self.placeholder)
        else:
            mode = Qt.TransformationMode.SmoothTransformation
            self.setPixmap(self.pixmap_.scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio, mode))


class StepsView(QWidget):
    def __init__(self):
        super().__init__()
        self.grid = QGridLayout(self)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setSpacing(10)
        self.set_steps({})

    def set_steps(self, steps: dict[str, np.ndarray]):
        while self.grid.count():
            widget = self.grid.takeAt(0).widget()
            widget.setParent(None)
            widget.deleteLater()
        for row in range(self.grid.rowCount()):
            self.grid.setRowStretch(row, 0)

        if not steps:
            self.grid.addWidget(ImageView("Run recognition to see the result here."), 0, 0)
            return

        if len(steps) == 1:
            view = ImageView()
            view.set_image(next(iter(steps.values())))
            self.grid.addWidget(view, 0, 0)
            return

        for i, (name, image) in enumerate(steps.items()):
            view = ImageView(min_height=120)
            view.set_image(image)
            row, col = divmod(i, 2)
            self.grid.addWidget(view, row * 2, col)
            self.grid.addWidget(make_label(f"{i + 1}. {name}", "stepCaption"), row * 2 + 1, col)
            self.grid.setRowStretch(row * 2, 1)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("ParaLens")
        self.resize(1280, 820)
        self.setMinimumSize(1000, 680)

        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.build_header())

        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)
        body.addWidget(self.build_sidebar())
        body.addWidget(self.build_main(), 1)
        layout.addLayout(body, 1)

    def build_header(self) -> QWidget:
        header = QFrame()
        header.setObjectName("header")
        layout = QHBoxLayout(header)
        layout.setContentsMargins(24, 14, 24, 14)
        layout.addWidget(make_label("ParaLens", "title"))
        layout.addStretch()
        self.status = make_label("", "status")
        layout.addWidget(self.status)
        return header

    def segmented(self, options) -> tuple[QWidget, dict[str, QPushButton]]:
        widget = QWidget()
        row = QHBoxLayout(widget)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)
        group = QButtonGroup(widget)
        buttons = {}
        for i, (key, text) in enumerate(options):
            button = QPushButton(text)
            button.setCheckable(True)
            button.setProperty("segment", "left" if i == 0 else "right")
            button.setMinimumHeight(38)
            group.addButton(button)
            row.addWidget(button, 1)
            buttons[key] = button
        buttons[options[0][0]].setChecked(True)
        return widget, buttons

    def build_sidebar(self) -> QWidget:
        sidebar = QFrame()
        sidebar.setObjectName("sidebar")
        sidebar.setFixedWidth(340)
        layout = QVBoxLayout(sidebar)
        layout.setContentsMargins(22, 22, 22, 22)
        layout.setSpacing(8)

        widget, self.problem_buttons = self.segmented(PROBLEMS)
        layout.addWidget(make_label("Problem", "fieldLabel"))
        layout.addWidget(widget)
        layout.addSpacing(14)

        widget, self.method_buttons = self.segmented(METHODS)
        layout.addWidget(make_label("Method", "fieldLabel"))
        layout.addWidget(widget)
        layout.addSpacing(14)

        self.variant_section = QWidget()
        variant_layout = QVBoxLayout(self.variant_section)
        variant_layout.setContentsMargins(0, 0, 0, 14)
        variant_layout.setSpacing(8)
        widget, self.variant_buttons = self.segmented(VARIANTS)
        variant_layout.addWidget(make_label("Classical variant", "fieldLabel"))
        variant_layout.addWidget(widget)
        layout.addWidget(self.variant_section)

        widget, self.source_buttons = self.segmented(SOURCES)
        layout.addWidget(make_label("Source", "fieldLabel"))
        layout.addWidget(widget)
        self.webcam_hint = make_label("Webcam needs YOLO.", "hint")
        layout.addWidget(self.webcam_hint)
        layout.addSpacing(14)

        self.input_section = QWidget()
        input_layout = QVBoxLayout(self.input_section)
        input_layout.setContentsMargins(0, 0, 0, 0)
        input_layout.setSpacing(8)
        row = QHBoxLayout()
        self.choose_button = QPushButton("Open image…")
        self.choose_button.setObjectName("openButton")
        self.file_label = make_label("No image yet", "fileName")
        row.addWidget(self.choose_button)
        row.addWidget(self.file_label, 1)
        input_layout.addWidget(make_label("Image", "fieldLabel"))
        input_layout.addLayout(row)
        layout.addWidget(self.input_section)
        layout.addSpacing(14)

        self.params_section = QWidget()
        params_layout = QVBoxLayout(self.params_section)
        params_layout.setContentsMargins(0, 0, 0, 0)
        params_layout.setSpacing(6)
        self.conf_slider, conf_row = self.slider_row("Confidence threshold", 25)
        self.iou_slider, iou_row = self.slider_row("IoU threshold", 70)
        params_layout.addLayout(conf_row)
        params_layout.addWidget(self.conf_slider)
        params_layout.addSpacing(6)
        params_layout.addLayout(iou_row)
        params_layout.addWidget(self.iou_slider)
        layout.addWidget(self.params_section)

        layout.addStretch()
        self.process_button = QPushButton("Recognize")
        self.process_button.setObjectName("runButton")
        self.process_button.setMinimumHeight(44)
        layout.addWidget(self.process_button)
        return sidebar

    def slider_row(self, text: str, value: int) -> tuple[QSlider, QHBoxLayout]:
        row = QHBoxLayout()
        number = make_label(f"{value / 100:.2f}", "paramValue")
        row.addWidget(make_label(text, "fieldLabel"))
        row.addStretch()
        row.addWidget(number)

        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setRange(0, 100)
        slider.setSingleStep(5)
        slider.setPageStep(5)
        slider.setValue(value)
        slider.valueChanged.connect(lambda v: number.setText(f"{v / 100:.2f}"))
        return slider, row

    def panel(self, title: str, view: QWidget) -> tuple[QWidget, QLabel]:
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        label = make_label(title, "panelTitle")
        layout.addWidget(label)
        layout.addWidget(view, 1)
        return widget, label

    def build_main(self) -> QWidget:
        main = QWidget()
        layout = QVBoxLayout(main)
        layout.setContentsMargins(24, 20, 24, 16)
        layout.setSpacing(16)

        self.pages = QStackedWidget()

        image_page = QWidget()
        row = QHBoxLayout(image_page)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(20)
        self.input_view = ImageView("Open an image to start.")
        input_panel, _ = self.panel("Input", self.input_view)
        self.steps_view = StepsView()
        result_panel, self.result_title = self.panel("Steps", self.steps_view)
        row.addWidget(input_panel, 1)
        row.addWidget(result_panel, 1)

        camera_page = QWidget()
        camera_layout = QVBoxLayout(camera_page)
        camera_layout.setContentsMargins(0, 0, 0, 0)
        camera_layout.setSpacing(8)
        top = QHBoxLayout()
        top.addWidget(make_label("Webcam", "panelTitle"))
        top.addStretch()
        self.camera_status = make_label("", "cameraStatus")
        top.addWidget(self.camera_status)
        camera_layout.addLayout(top)
        self.camera_view = ImageView("Camera off", min_height=400)
        self.camera_view.setObjectName("cameraView")
        camera_layout.addWidget(self.camera_view, 1)

        self.pages.addWidget(image_page)
        self.pages.addWidget(camera_page)
        layout.addWidget(self.pages, 1)
        layout.addWidget(self.build_results())
        layout.addWidget(make_label("Time covers preprocessing and recognition, not model loading.", "hint"))
        self.set_camera_running(False)
        return main

    def build_results(self) -> QWidget:
        frame = QFrame()
        frame.setObjectName("results")
        grid = QGridLayout(frame)
        grid.setContentsMargins(0, 14, 0, 0)
        grid.setHorizontalSpacing(32)
        grid.setVerticalSpacing(2)
        self.stat_values = {}
        for i, (key, caption) in enumerate([
            ("label", "Prediction"),
            ("confidence", "Confidence"),
            ("time", "Time"),
            ("pipeline", "Method"),
        ]):
            value = make_label("–", "predictionValue" if key == "label" else "statValue")
            value.setWordWrap(True)
            grid.addWidget(make_label(caption, "statCaption"), 0, i)
            grid.addWidget(value, 1, i, Qt.AlignmentFlag.AlignBottom)
            self.stat_values[key] = value
        grid.setColumnStretch(0, 2)
        grid.setColumnStretch(3, 2)
        return frame

    def set_status(self, text: str, ok: bool = True):
        self.status.setText(text)
        self.status.setProperty("warn", not ok)
        refresh_style(self.status)

    def set_mode(self, method: str, source: str):
        classic = method == "classic"
        camera = source == "webcam"
        self.source_buttons["webcam"].setEnabled(not classic)
        self.webcam_hint.setVisible(classic)
        self.input_section.setVisible(not camera)
        self.params_section.setVisible(not classic)
        self.result_title.setText("Steps" if classic else "Detection")
        self.pages.setCurrentIndex(1 if camera else 0)
        if camera:
            self.set_camera_running(False)
        else:
            self.process_button.setText("Recognize")
            self.process_button.setProperty("running", False)
            refresh_style(self.process_button)

    def show_variants(self, visible: bool):
        self.variant_section.setVisible(visible)

    def set_thresholds(self, conf: float, iou: float):
        self.conf_slider.setValue(round(conf * 100))
        self.iou_slider.setValue(round(iou * 100))

    def set_file_name(self, name: str):
        metrics = self.file_label.fontMetrics()
        self.file_label.setText(metrics.elidedText(name, Qt.TextElideMode.ElideMiddle, 170))
        self.file_label.setToolTip(name)

    def show_input(self, image: np.ndarray | None):
        self.input_view.set_image(image)
        if image is None:
            self.file_label.setText("No image yet")
            self.file_label.setToolTip("")

    def show_prediction(self, pred: Prediction, pipeline: str):
        self.steps_view.set_steps(pred.steps)
        self.stat_values["label"].setText(pred.label or "No match")
        self.stat_values["label"].setProperty("miss", pred.label is None)
        refresh_style(self.stat_values["label"])
        self.stat_values["confidence"].setText("–" if pred.confidence is None else f"{pred.confidence:.2f}")
        self.stat_values["time"].setText(f"{pred.time_ms:.1f} ms")
        self.stat_values["pipeline"].setText(pipeline)

    def clear_result(self):
        self.steps_view.set_steps({})
        for value in self.stat_values.values():
            value.setText("–")

    def set_camera_running(self, running: bool):
        self.camera_status.setText("Live" if running else "Off")
        self.camera_status.setProperty("live", running)
        refresh_style(self.camera_status)
        self.process_button.setText("Stop camera" if running else "Start camera")
        self.process_button.setProperty("running", running)
        refresh_style(self.process_button)
        if not running:
            self.camera_view.set_image(None)

    def show_camera_frame(self, frame: np.ndarray, pred: Prediction, fps: float):
        self.camera_view.set_image(frame)
        self.stat_values["label"].setText(pred.label or "–")
        self.stat_values["confidence"].setText("–" if pred.confidence is None else f"{pred.confidence:.2f}")
        self.stat_values["time"].setText(f"{pred.time_ms:.1f} ms, {fps:.0f} fps")
