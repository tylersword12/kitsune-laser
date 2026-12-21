"""Entry point: python -m kitsune [project.kit]"""
import sys

from PySide6.QtWidgets import QApplication

from .ui import theme
from .ui.main_window import MainWindow


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("Kitsune Laser")
    theme.apply(app)
    w = MainWindow()
    w.show()
    if len(sys.argv) > 1 and sys.argv[1].endswith(".kit"):
        w.open_path(sys.argv[1])
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
