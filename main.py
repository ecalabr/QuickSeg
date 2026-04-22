#!/usr/bin/env python3
"""QuickSeg — nnUNetv2 DICOM Segmentation GUI."""

import sys

from PyQt5.QtWidgets import QApplication

from app.main_window import MainWindow


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("QuickSeg")
    app.setOrganizationName("QuickSeg")
    app.setStyle("Fusion")

    window = MainWindow()
    window.show()

    sys.exit(app.exec_())


if __name__ == "__main__":
    main()

