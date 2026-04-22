"""SeriesCard widget: thumbnail image + checkbox + series info label."""

from typing import Optional

import numpy as np
from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import (
    QCheckBox,
    QFrame,
    QLabel,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from app.dicom_loader import SeriesInfo

THUMB_SIZE = 180  # pixels


def ndarray_to_qpixmap(arr: np.ndarray, size: int = THUMB_SIZE) -> QPixmap:
    """Convert a 2D uint8 numpy array to a square QPixmap."""
    if arr.ndim != 2:
        arr = arr[:, :, 0] if arr.ndim == 3 else np.zeros((size, size), dtype=np.uint8)
    h, w = arr.shape
    # Make contiguous
    arr = np.ascontiguousarray(arr)
    img = QImage(arr.data, w, h, w, QImage.Format_Grayscale8)
    pixmap = QPixmap.fromImage(img)
    return pixmap.scaled(size, size, Qt.KeepAspectRatio, Qt.SmoothTransformation)


class SeriesCard(QFrame):
    """A card showing a DICOM series thumbnail with a selection checkbox."""

    selection_changed = pyqtSignal(object, bool)  # (SeriesInfo, selected)

    def __init__(self, series: SeriesInfo, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.series = series
        self._build_ui()

    def _build_ui(self):
        self.setFrameShape(QFrame.StyledPanel)
        self.setFrameShadow(QFrame.Raised)
        self.setFixedWidth(THUMB_SIZE + 20)
        self.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Preferred)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(4)

        # Thumbnail
        self.thumb_label = QLabel()
        self.thumb_label.setAlignment(Qt.AlignCenter)
        pixmap = ndarray_to_qpixmap(self.series.center_slice_pixels)
        self.thumb_label.setPixmap(pixmap)
        layout.addWidget(self.thumb_label)

        # Series description
        desc = self.series.series_description
        if len(desc) > 40:
            desc = desc[:37] + "..."
        desc_label = QLabel(desc)
        desc_label.setWordWrap(True)
        desc_label.setAlignment(Qt.AlignCenter)
        desc_label.setToolTip(self.series.series_description)
        layout.addWidget(desc_label)

        # Series metadata
        meta = f"#{self.series.series_number or '?'}  {self.series.modality}  {len(self.series.files)} slices"
        meta_label = QLabel(meta)
        meta_label.setAlignment(Qt.AlignCenter)
        meta_label.setStyleSheet("color: gray; font-size: 10px;")
        layout.addWidget(meta_label)

        # Checkbox
        self.checkbox = QCheckBox("Select")
        self.checkbox.setToolTip("Select this series for segmentation")
        self.checkbox.stateChanged.connect(self._on_state_changed)
        layout.addWidget(self.checkbox, alignment=Qt.AlignCenter)

    def _on_state_changed(self, state: int):
        self.selection_changed.emit(self.series, state == Qt.Checked)
        # Highlight selected cards
        if state == Qt.Checked:
            self.setStyleSheet("QFrame { border: 2px solid #2196F3; background: #E3F2FD; }")
        else:
            self.setStyleSheet("")

    def is_selected(self) -> bool:
        return self.checkbox.isChecked()

    def set_channel_label(self, channel: Optional[int]):
        """Display channel assignment (0-indexed) on the card."""
        if channel is not None:
            self.checkbox.setText(f"Channel {channel:04d} ✓")
        else:
            self.checkbox.setText("Select")

