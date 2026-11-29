import sys
from pathlib import Path

from PySide6.QtWidgets import QApplication

from src.gui.controller import Controller
from src.gui.window import MainWindow

STYLE = Path(__file__).resolve().parent / "src" / "gui" / "style.qss"


def main():
    app = QApplication(sys.argv)
    app.setStyleSheet(STYLE.read_text())
    window = MainWindow()
    controller = Controller(window)
    app.aboutToQuit.connect(controller.stop_camera)
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
