from dataclasses import dataclass

import cv2
import numpy as np
from PySide6.QtCore import QLocale, Qt
from PySide6.QtGui import QFont, QIcon, QImage, QPixmap
from PySide6.QtWidgets import (
    QButtonGroup,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QStackedWidget,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

from src.core.base import Prediction


@dataclass(frozen=True)
class Mode:
    key: str
    section: str
    text: str
    title: str
    problem: str
    method: str
    variant: str | None = None
    source: str = "image"


MODES = [
    Mode("rps_global", "Rock-Paper-Scissors", "Classical · Global HOG", "RPS · Global HOG", "rps", "classic", "global"),
    Mode("rps_detector", "Rock-Paper-Scissors", "Classical · HOG Detector", "RPS · HOG Detector", "rps", "classic", "detector"),
    Mode("rps_yolo", "Rock-Paper-Scissors", "YOLO", "RPS · YOLO", "rps", "yolo"),
    Mode("cards_classic", "Playing Cards", "Classical", "Cards · Classical", "cards", "classic"),
    Mode("cards_yolo", "Playing Cards", "YOLO", "Cards · YOLO", "cards", "yolo"),
    Mode("live_rps", "Real-Time (YOLO)", "Webcam · RPS", "Live · RPS", "rps", "yolo", source="webcam"),
    Mode("live_cards", "Real-Time (YOLO)", "Webcam · Cards", "Live · Cards", "cards", "yolo", source="webcam"),
]


@dataclass(frozen=True)
class Param:
    key: str
    label: str
    minimum: float
    maximum: float
    step: float
    decimals: int = 0  # 0 for an integer spin box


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


def icon_label(name: str, height: int) -> QLabel:
    label = QLabel()
    label.setObjectName("icon")
    label.setPixmap(
        QPixmap(f"icons:{name}").scaledToHeight(height, Qt.TransformationMode.SmoothTransformation)
    )
    return label


def icon_button(text: str, icon: str, name: str) -> QPushButton:
    button = QPushButton(text)
    button.setObjectName(name)
    button.setIcon(QIcon(f"icons:{icon}"))
    button.setCursor(Qt.CursorShape.PointingHandCursor)
    return button


class ImageView(QLabel):
    def __init__(self, placeholder: str = "", min_height: int = 160):
        super().__init__()
        self.setObjectName("imageView")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setWordWrap(True)
        self.setMinimumSize(100, min_height)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.placeholder = placeholder
        self.pixmap_ = None
        self.set_image(None)

    def set_image(self, image: np.ndarray | None):
        self.pixmap_ = None if image is None else to_pixmap(image)
        self.setProperty("empty", self.pixmap_ is None)
        refresh_style(self)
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


class Panel(QFrame):
    def __init__(self, title: str, icons: bool = True, centered: bool = True, left_icon: bool = True):
        super().__init__()
        self.setObjectName("panel")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        header = QFrame()
        header.setObjectName("panelHeader")
        row = QHBoxLayout(header)
        row.setContentsMargins(8, 4, 8, 4)
        row.setSpacing(6)
        self.title = make_label(title, "panelTitle")
        font = self.title.font()
        font.setCapitalization(QFont.Capitalization.SmallCaps)
        font.setLetterSpacing(QFont.SpacingType.PercentageSpacing, 106)
        self.title.setFont(font)
        if icons and left_icon:
            row.addWidget(icon_label("diamond.png", 16))
        if centered:
            row.addStretch()
        row.addWidget(self.title)
        row.addStretch()
        if icons:
            row.addWidget(icon_label("4-diamonds.png", 16))
        layout.addWidget(header)

        self.body = QWidget()
        self.body.setObjectName("panelBody")
        self.content = QVBoxLayout(self.body)
        self.content.setContentsMargins(16, 12, 16, 12)
        self.content.setSpacing(8)
        layout.addWidget(self.body, 1)

    def set_title(self, text: str):
        self.title.setText(text)


class StepsView(QWidget):
    def __init__(self):
        super().__init__()
        self.grid = QGridLayout(self)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setHorizontalSpacing(14)
        self.grid.setVerticalSpacing(6)
        self.set_steps({})

    def set_steps(self, steps: dict[str, np.ndarray]):
        while self.grid.count():
            widget = self.grid.takeAt(0).widget()
            widget.setParent(None)
            widget.deleteLater()
        for col in range(self.grid.columnCount()):
            self.grid.setColumnStretch(col, 0)

        if not steps:
            self.grid.addWidget(ImageView("Press Apply to see the intermediate steps and the result here."), 0, 0)
            self.grid.setColumnStretch(0, 1)
            return

        for col, (name, image) in enumerate(steps.items()):
            self.grid.addWidget(make_label(name, "stepCaption"), 0, col)
            view = ImageView(min_height=120)
            view.set_image(image)
            self.grid.addWidget(view, 1, col)
            self.grid.setColumnStretch(col, 1)
        self.grid.setRowStretch(1, 1)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("ParaLens")
        self.setWindowIcon(QIcon("icons:app-logo.png"))
        self.resize(1440, 900)
        self.setMinimumSize(1180, 700)
        self.param_inputs: dict[str, QSpinBox | QDoubleSpinBox] = {}

        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        layout.setContentsMargins(20, 10, 20, 8)
        layout.setSpacing(10)
        layout.addWidget(self.build_header())

        body = QHBoxLayout()
        body.setSpacing(16)
        body.addWidget(self.build_methods())
        body.addWidget(self.build_params())
        body.addWidget(self.build_main(), 1)
        layout.addLayout(body, 1)

        self.status = QStatusBar()
        self.status.setObjectName("status")
        self.status.setSizeGripEnabled(False)
        self.setStatusBar(self.status)

    def build_header(self) -> QWidget:
        header = QWidget()
        row = QHBoxLayout(header)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(icon_label("app-copy.png", 40))
        row.addStretch()
        row.addWidget(icon_label("app-logo.png", 44))
        return header

    def build_methods(self) -> QWidget:
        panel = Panel("Methods")
        panel.setFixedWidth(250)
        self.mode_group = QButtonGroup(panel)
        self.mode_buttons: dict[str, QPushButton] = {}
        section = None
        for mode in MODES:
            if mode.section != section:
                section = mode.section
                if self.mode_buttons:
                    panel.content.addSpacing(10)
                panel.content.addWidget(make_label(section, "sectionLabel"))
            button = QPushButton(mode.text)
            button.setObjectName("methodButton")
            button.setCheckable(True)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            self.mode_group.addButton(button)
            panel.content.addWidget(button)
            self.mode_buttons[mode.key] = button
        panel.content.addStretch()
        return panel

    def build_params(self) -> QWidget:
        column = QWidget()
        column.setFixedWidth(270)
        layout = QVBoxLayout(column)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)

        self.params_panel = Panel("", icons=False)
        self.pipeline_label = make_label("", "pipeline")
        self.pipeline_label.setWordWrap(True)
        self.params_panel.content.addWidget(self.pipeline_label)
        self.params_panel.content.addSpacing(6)
        self.form_host = QWidget()
        self.form = QFormLayout(self.form_host)
        self.form.setContentsMargins(0, 0, 0, 0)
        self.form.setHorizontalSpacing(12)
        self.form.setVerticalSpacing(12)
        self.form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.params_panel.content.addWidget(self.form_host)
        self.no_params = make_label("This method has no adjustable parameters.", "hint")
        self.no_params.setWordWrap(True)
        self.params_panel.content.addWidget(self.no_params)
        self.params_panel.content.addSpacing(6)
        self.preset_button = QPushButton("Load Preset")
        self.preset_button.setObjectName("presetButton")
        self.preset_button.setToolTip("Restore the values chosen on the validation split")
        self.params_panel.content.addWidget(self.preset_button)
        self.params_panel.content.addStretch()
        layout.addWidget(self.params_panel, 1)

        self.apply_button = icon_button(" Apply", "play.png", "applyButton")
        layout.addWidget(self.apply_button)
        row = QHBoxLayout()
        row.setSpacing(10)
        self.reset_button = icon_button(" Reset", "reset.png", "secondaryButton")
        self.save_button = icon_button(" Save", "save.png", "secondaryButton")
        self.reset_button.setToolTip("Clear the image and result and restore the preset")
        self.save_button.setToolTip("Save the input, the intermediate steps and the result to a folder")
        row.addWidget(self.reset_button)
        row.addWidget(self.save_button)
        layout.addLayout(row)
        return column

    def build_main(self) -> QWidget:
        main = QWidget()
        layout = QVBoxLayout(main)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)

        self.choose_panel = Panel("Choose Image")
        row = QHBoxLayout()
        self.upload_button = icon_button(" Upload from Files", "folder.png", "uploadButton")
        row.addWidget(self.upload_button, 1)
        self.choose_panel.content.addLayout(row)
        self.file_label = make_label("No image yet", "fileName")
        self.file_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.choose_panel.content.addWidget(self.file_label)
        layout.addWidget(self.choose_panel)

        self.before_panel = Panel("Before", icons=False, centered=False)
        caption = make_label("Input Image", "stepCaption")
        caption.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.before_panel.content.addWidget(caption)
        self.input_view = ImageView("Upload an image to start.")
        self.before_panel.content.addWidget(self.input_view, 1)
        layout.addWidget(self.before_panel, 2)

        self.result_panel = Panel("Result", centered=False, left_icon=False)
        self.result_pages = QStackedWidget()
        self.steps_view = StepsView()
        self.camera_view = ImageView("Camera off. Press Start Camera to begin.", min_height=300)
        self.camera_view.setObjectName("cameraView")
        self.result_pages.addWidget(self.steps_view)
        self.result_pages.addWidget(self.camera_view)
        self.result_panel.content.addWidget(self.result_pages, 1)
        self.result_panel.content.addWidget(self.build_stats())
        layout.addWidget(self.result_panel, 3)
        return main

    def build_stats(self) -> QWidget:
        frame = QFrame()
        frame.setObjectName("stats")
        grid = QGridLayout(frame)
        grid.setContentsMargins(0, 8, 0, 0)
        grid.setHorizontalSpacing(28)
        grid.setVerticalSpacing(0)
        self.stat_values = {}
        for i, (key, caption) in enumerate([
            ("label", "Label"),
            ("confidence", "Confidence"),
            ("time", "Processing time"),
            ("pipeline", "Method"),
        ]):
            value = make_label("–", "predictionValue" if key == "label" else "statValue")
            grid.addWidget(make_label(caption, "statCaption"), 0, i)
            grid.addWidget(value, 1, i)
            self.stat_values[key] = value
        grid.setColumnStretch(3, 1)
        return frame

    def set_status(self, text: str, ok: bool = True):
        self.status.setProperty("warn", not ok)
        refresh_style(self.status)
        self.status.showMessage(text)

    def set_mode(self, mode: Mode, pipeline: str, params: list[Param]):
        camera = mode.source == "webcam"
        self.mode_buttons[mode.key].setChecked(True)
        self.params_panel.set_title(mode.title)
        self.result_panel.set_title(mode.title if camera else f"Result - {mode.title}")
        self.pipeline_label.setText(pipeline)
        self.choose_panel.setVisible(not camera)
        self.before_panel.setVisible(not camera)
        self.result_pages.setCurrentWidget(self.camera_view if camera else self.steps_view)
        self.build_form(params)
        if camera:
            self.set_camera_running(False)
        else:
            self.set_apply_text("Apply")
        self.clear_result()

    def build_form(self, params: list[Param]):
        while self.form.rowCount():
            self.form.removeRow(0)
        self.param_inputs = {}
        for p in params:
            if p.decimals:
                box = QDoubleSpinBox()
                box.setDecimals(p.decimals)
            else:
                box = QSpinBox()
            box.setLocale(QLocale.c())  # decimal point on any locale
            box.setRange(p.minimum, p.maximum)
            box.setSingleStep(p.step)
            box.setAlignment(Qt.AlignmentFlag.AlignRight)
            box.setMinimumHeight(30)
            self.form.addRow(make_label(p.label, "paramLabel"), box)
            self.param_inputs[p.key] = box
        self.form_host.setVisible(bool(params))
        self.no_params.setVisible(not params)
        self.preset_button.setVisible(bool(params))

    def param_values(self) -> dict[str, float]:
        return {k: box.value() for k, box in self.param_inputs.items()}

    def set_param_values(self, values: dict[str, float]):
        for key, value in values.items():
            if key in self.param_inputs:
                box = self.param_inputs[key]
                box.blockSignals(True)
                box.setValue(value)
                box.blockSignals(False)

    def set_file_name(self, name: str):
        metrics = self.file_label.fontMetrics()
        self.file_label.setText(metrics.elidedText(name, Qt.TextElideMode.ElideMiddle, 420))
        self.file_label.setToolTip(name)

    def show_input(self, image: np.ndarray | None):
        self.input_view.set_image(image)
        if image is None:
            self.file_label.setText("No image yet")
            self.file_label.setToolTip("")

    def show_prediction(self, pred: Prediction, pipeline: str):
        self.steps_view.set_steps(pred.steps)
        self.show_stats(pred, f"{pred.time_ms:.1f} ms", pipeline)

    def show_stats(self, pred: Prediction, time_text: str, pipeline: str | None = None):
        label = self.stat_values["label"]
        label.setText(pred.label or "Not recognized")
        label.setProperty("miss", pred.label is None)
        refresh_style(label)
        self.stat_values["confidence"].setText("–" if pred.confidence is None else f"{pred.confidence:.2f}")
        self.stat_values["time"].setText(time_text)
        if pipeline is not None:
            self.stat_values["pipeline"].setText(pipeline)

    def clear_result(self):
        self.steps_view.set_steps({})
        for value in self.stat_values.values():
            value.setText("–")
        self.stat_values["label"].setProperty("miss", False)
        refresh_style(self.stat_values["label"])

    def set_apply_text(self, text: str, running: bool = False, icon: str = "play.png"):
        self.apply_button.setText(f" {text}")
        self.apply_button.setIcon(QIcon(f"icons:{icon}"))
        self.apply_button.setProperty("running", running)
        refresh_style(self.apply_button)

    def set_camera_running(self, running: bool):
        self.set_apply_text("Stop Camera" if running else "Start Camera", running, "webcam.png")
        if not running:
            self.camera_view.set_image(None)

    def show_camera_frame(self, frame: np.ndarray, pred: Prediction, fps: float):
        self.camera_view.set_image(frame)
        self.show_stats(pred, f"{pred.time_ms:.1f} ms · {fps:.0f} FPS")
