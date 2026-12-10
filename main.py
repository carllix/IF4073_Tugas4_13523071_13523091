import sys
from pathlib import Path

from PySide6.QtCore import QDir
from PySide6.QtWidgets import QApplication

from src.gui.controller import Controller
from src.gui.window import MainWindow

ROOT = Path(__file__).resolve().parent
STYLE = ROOT / "src" / "gui" / "style.qss"
ICONS = ROOT / "assets" / "icons"


def main():
    app = QApplication(sys.argv)
    QDir.addSearchPath("icons", str(ICONS))  # icons:play.png
    app.setStyleSheet(STYLE.read_text())
    window = MainWindow()
    controller = Controller(window)
    app.aboutToQuit.connect(controller.stop_camera)
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
