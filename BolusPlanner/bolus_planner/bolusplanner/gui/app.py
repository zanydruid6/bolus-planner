"""Entry point: python -m bolusplanner"""
from __future__ import annotations

import sys


def main(argv=None):
    from PySide6 import QtWidgets
    from . import theme
    from .mainwindow import MainWindow

    app = QtWidgets.QApplication(argv if argv is not None else sys.argv)
    app.setStyle("Fusion")
    theme.apply(app)
    w = MainWindow()
    w.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
