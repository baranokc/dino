"""dino: sign language translator with classical image processing.

Usage:
    python main.py                 # the Mac's own camera (skips an iPhone camera)
    python main.py --source 1      # another camera
    python main.py --source demo.mp4   # a recorded video (loops; good demo backup)
"""

import argparse
import os
import sys

os.environ.setdefault("QT_LOGGING_RULES", "qt.multimedia.*=false")

from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication

from dino.ui.main_window import MainWindow
from dino.ui.mascot import mascot_pixmap
from dino.ui.theme import STYLESHEET


def parse_source(value: str | None) -> int | str | None:
    if value is None:
        return None
    return int(value) if value.isdigit() else value


def main() -> int:
    parser = argparse.ArgumentParser(description="dino sign language translator")
    parser.add_argument("--source", default=None,
                        help="camera index or video file path (default: the computer's own camera)")
    args = parser.parse_args()

    app = QApplication(sys.argv)
    app.setApplicationName("dino")
    app.setWindowIcon(QIcon(mascot_pixmap(256)))  # Dock icon when started from a terminal
    app.setStyleSheet(STYLESHEET)
    window = MainWindow(parse_source(args.source))
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
