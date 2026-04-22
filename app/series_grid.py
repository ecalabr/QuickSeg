"""Scrollable grid of SeriesCard widgets."""

from typing import Callable, List, Optional

from PyQt5.QtCore import pyqtSignal
from PyQt5.QtWidgets import (
    QGridLayout,
    QScrollArea,
    QSizePolicy,
    QWidget,
)

from app.dicom_loader import SeriesInfo
from app.series_widget import SeriesCard

CARDS_PER_ROW = 5


class SeriesGrid(QScrollArea):
    """Scrollable grid that displays SeriesCard widgets."""

    selection_changed = pyqtSignal(list)  # emits list[SeriesInfo] of selected series

    def __init__(self, parent=None):
        super().__init__(parent)
        self._cards: List[SeriesCard] = []
        self._selected: List[SeriesInfo] = []

        self._container = QWidget()
        self._layout = QGridLayout(self._container)
        self._layout.setSpacing(10)
        self._layout.setContentsMargins(10, 10, 10, 10)

        self.setWidget(self._container)
        self.setWidgetResizable(True)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def populate(self, series_list: List[SeriesInfo]):
        """Clear existing cards and build new grid."""
        self._selected.clear()
        self._cards.clear()

        # Remove old widgets
        while self._layout.count():
            item = self._layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        for idx, series in enumerate(series_list):
            card = SeriesCard(series)
            card.selection_changed.connect(self._on_card_selection_changed)
            row, col = divmod(idx, CARDS_PER_ROW)
            self._layout.addWidget(card, row, col)
            self._cards.append(card)

        self.selection_changed.emit([])

    def _on_card_selection_changed(self, series: SeriesInfo, selected: bool):
        if selected and series not in self._selected:
            self._selected.append(series)
        elif not selected and series in self._selected:
            self._selected.remove(series)

        # Update channel labels on cards
        for card in self._cards:
            if card.series in self._selected:
                channel = self._selected.index(card.series)
                card.set_channel_label(channel)
            else:
                card.set_channel_label(None)

        self.selection_changed.emit(list(self._selected))

    def get_selected_series(self) -> List[SeriesInfo]:
        return list(self._selected)

    def clear(self):
        self.populate([])

