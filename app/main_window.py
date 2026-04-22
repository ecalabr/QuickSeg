"""Main application window."""

import os
import tempfile
from typing import List, Optional

from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QFont
from PyQt5.QtWidgets import (
    QAction,
    QApplication,
    QComboBox,
    QDockWidget,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QStatusBar,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.dicom_loader import SeriesInfo, load_series_from_folder
from app.itk_snap_helper import build_itksnap_command
from app.model_finder import ModelInfo, find_models, get_nnunet_results_dir
from app.nifti_writer import write_nifti_inputs
from app.results_parser import LabelVolume, compute_label_volumes, find_segmentation_file
from app.segmentation_runner import SegmentationWorker
from app.series_grid import SeriesGrid


# ---------------------------------------------------------------------------
# Background worker for DICOM loading
# ---------------------------------------------------------------------------

class DicomLoadWorker(QThread):
    finished = pyqtSignal(list)   # List[SeriesInfo]
    error = pyqtSignal(str)
    progress = pyqtSignal(str)

    def __init__(self, folder: str, parent=None):
        super().__init__(parent)
        self.folder = folder

    def run(self):
        try:
            self.progress.emit(f"Scanning {self.folder} ...")
            series = load_series_from_folder(self.folder)
            self.finished.emit(series)
        except Exception as e:
            self.error.emit(str(e))


# ---------------------------------------------------------------------------
# Main Window
# ---------------------------------------------------------------------------

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("QuickSeg — nnUNetv2 Segmentation Tool")
        self.resize(1300, 850)

        self._series_list: List[SeriesInfo] = []
        self._models: List[ModelInfo] = []
        self._selected_series: List[SeriesInfo] = []
        self._seg_worker: Optional[SegmentationWorker] = None
        self._load_worker: Optional[DicomLoadWorker] = None
        self._tmp_dir: Optional[str] = None
        self._input_nifti_paths: List[str] = []
        self._seg_path: Optional[str] = None

        self._build_ui()
        self._load_models()

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self):
        # ---- Central widget ----
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)
        main_layout.setContentsMargins(8, 8, 8, 4)
        main_layout.setSpacing(6)

        # ---- Top toolbar row ----
        toolbar = QHBoxLayout()
        main_layout.addLayout(toolbar)

        self.open_btn = QPushButton("📂  Open DICOM Folder")
        self.open_btn.setFixedHeight(36)
        self.open_btn.setToolTip("Select a folder containing DICOM files")
        self.open_btn.clicked.connect(self._on_open_folder)
        toolbar.addWidget(self.open_btn)

        toolbar.addSpacing(16)

        self.folder_label = QLabel("No folder selected")
        self.folder_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        toolbar.addWidget(self.folder_label)

        toolbar.addSpacing(16)

        # nnUNet results directory override
        results_lbl = QLabel("nnUNet Results Dir:")
        toolbar.addWidget(results_lbl)

        self.results_dir_edit = QLineEdit()
        self.results_dir_edit.setPlaceholderText("auto-detect")
        self.results_dir_edit.setFixedWidth(220)
        default_dir = get_nnunet_results_dir() or ""
        self.results_dir_edit.setText(default_dir)
        self.results_dir_edit.setToolTip(
            "Path to nnUNet_results directory. Leave blank to auto-detect from environment."
        )
        toolbar.addWidget(self.results_dir_edit)

        refresh_btn = QPushButton("🔄")
        refresh_btn.setFixedSize(32, 32)
        refresh_btn.setToolTip("Refresh model list")
        refresh_btn.clicked.connect(self._load_models)
        toolbar.addWidget(refresh_btn)

        # ---- Second toolbar row: model selection + run ----
        model_row = QHBoxLayout()
        main_layout.addLayout(model_row)

        model_row.addWidget(QLabel("Model:"))

        self.model_combo = QComboBox()
        self.model_combo.setMinimumWidth(400)
        self.model_combo.setToolTip("Select an nnUNetv2 model to use for segmentation")
        model_row.addWidget(self.model_combo)

        model_row.addSpacing(8)
        model_row.addWidget(QLabel("Folds:"))

        self.folds_edit = QLineEdit("all")
        self.folds_edit.setFixedWidth(120)
        self.folds_edit.setToolTip(
            "Folds to use (space-separated, e.g. '0 1 2') or 'all'"
        )
        model_row.addWidget(self.folds_edit)

        model_row.addStretch()

        self.run_btn = QPushButton("▶  Run Segmentation")
        self.run_btn.setFixedHeight(36)
        self.run_btn.setEnabled(False)
        self.run_btn.setToolTip("Run nnUNetv2 segmentation on selected series")
        self.run_btn.clicked.connect(self._on_run_segmentation)
        self.run_btn.setStyleSheet(
            "QPushButton { background: #1976D2; color: white; font-weight: bold; border-radius: 4px; }"
            "QPushButton:disabled { background: #90CAF9; color: #ddd; }"
            "QPushButton:hover:enabled { background: #1565C0; }"
        )
        model_row.addWidget(self.run_btn)

        # ---- Progress bar ----
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 0)  # indeterminate
        self.progress_bar.setVisible(False)
        self.progress_bar.setFixedHeight(6)
        main_layout.addWidget(self.progress_bar)

        # ---- Series grid (main area) ----
        self.series_grid = SeriesGrid()
        self.series_grid.selection_changed.connect(self._on_selection_changed)
        main_layout.addWidget(self.series_grid, stretch=1)

        # Selection info
        self.selection_info = QLabel("No series selected")
        self.selection_info.setStyleSheet("color: #555; font-style: italic;")
        main_layout.addWidget(self.selection_info)

        # ---- Bottom dock: log + results ----
        self._build_bottom_dock()

        # ---- Status bar ----
        self.setStatusBar(QStatusBar())
        self.statusBar().showMessage("Ready. Open a DICOM folder to begin.")

    def _build_bottom_dock(self):
        dock = QDockWidget("Output", self)
        dock.setFeatures(QDockWidget.DockWidgetMovable | QDockWidget.DockWidgetFloatable)
        self.addDockWidget(Qt.BottomDockWidgetArea, dock)

        container = QWidget()
        dock_layout = QHBoxLayout(container)
        dock_layout.setContentsMargins(4, 4, 4, 4)

        # Log panel
        log_group = QGroupBox("Log")
        log_layout = QVBoxLayout(log_group)
        self.log_edit = QPlainTextEdit()
        self.log_edit.setReadOnly(True)
        self.log_edit.setMaximumBlockCount(2000)
        self.log_edit.setFont(QFont("Monospace", 9))
        self.log_edit.setFixedHeight(180)
        log_layout.addWidget(self.log_edit)
        dock_layout.addWidget(log_group, stretch=2)

        # Results panel
        results_group = QGroupBox("Segmentation Results")
        results_layout = QVBoxLayout(results_group)

        self.results_table = QTableWidget(0, 3)
        self.results_table.setHorizontalHeaderLabels(["Label", "Volume (mm³)", "Volume (mL)"])
        self.results_table.horizontalHeader().setStretchLastSection(True)
        self.results_table.setFixedHeight(120)
        results_layout.addWidget(self.results_table)

        # ITK-SNAP command
        itksnap_layout = QHBoxLayout()
        itksnap_layout.addWidget(QLabel("ITK-SNAP:"))
        self.itksnap_edit = QLineEdit()
        self.itksnap_edit.setReadOnly(True)
        self.itksnap_edit.setPlaceholderText("ITK-SNAP command will appear here after segmentation")
        self.itksnap_edit.setFont(QFont("Monospace", 9))
        itksnap_layout.addWidget(self.itksnap_edit)
        copy_btn = QPushButton("Copy")
        copy_btn.setFixedWidth(60)
        copy_btn.clicked.connect(self._copy_itksnap_cmd)
        itksnap_layout.addWidget(copy_btn)
        results_layout.addLayout(itksnap_layout)

        dock_layout.addWidget(results_group, stretch=3)
        dock.setWidget(container)

    # ------------------------------------------------------------------
    # Model loading
    # ------------------------------------------------------------------

    def _load_models(self):
        results_dir = self.results_dir_edit.text().strip() or None
        self._models = find_models(results_dir)
        self.model_combo.clear()
        if self._models:
            for m in self._models:
                self.model_combo.addItem(m.display_name())
            self.statusBar().showMessage(f"Found {len(self._models)} nnUNetv2 model(s).")
        else:
            self.model_combo.addItem("No models found — check results directory")
            self.statusBar().showMessage(
                "No nnUNetv2 models found. Set the results directory above."
            )

    # ------------------------------------------------------------------
    # Open DICOM folder
    # ------------------------------------------------------------------

    def _on_open_folder(self):
        folder = QFileDialog.getExistingDirectory(
            self, "Select DICOM Folder", os.path.expanduser("~")
        )
        if not folder:
            return

        self.folder_label.setText(folder)
        self.series_grid.clear()
        self.run_btn.setEnabled(False)
        self.progress_bar.setVisible(True)
        self.statusBar().showMessage("Loading DICOM files…")
        self._log(f"Loading DICOM files from: {folder}")

        self._load_worker = DicomLoadWorker(folder, parent=self)
        self._load_worker.finished.connect(self._on_dicom_loaded)
        self._load_worker.error.connect(self._on_load_error)
        self._load_worker.progress.connect(self._log)
        self._load_worker.start()

    def _on_dicom_loaded(self, series_list: List[SeriesInfo]):
        self.progress_bar.setVisible(False)
        self._series_list = series_list
        if not series_list:
            QMessageBox.warning(self, "No Series Found", "No valid DICOM series were found in the selected folder.")
            self.statusBar().showMessage("No DICOM series found.")
            return
        self.series_grid.populate(series_list)
        self.statusBar().showMessage(f"Loaded {len(series_list)} series.")
        self._log(f"Found {len(series_list)} DICOM series.")

    def _on_load_error(self, msg: str):
        self.progress_bar.setVisible(False)
        QMessageBox.critical(self, "Load Error", msg)
        self.statusBar().showMessage("Error loading DICOMs.")
        self._log(f"ERROR: {msg}")

    # ------------------------------------------------------------------
    # Series selection
    # ------------------------------------------------------------------

    def _on_selection_changed(self, selected: List[SeriesInfo]):
        self._selected_series = selected
        n = len(selected)
        if n == 0:
            self.selection_info.setText("No series selected")
            self.run_btn.setEnabled(False)
        elif n == 1:
            self.selection_info.setText(
                f"1 series selected  →  Channel 0000: {selected[0].series_description}"
            )
            self.run_btn.setEnabled(bool(self._models))
        else:
            parts = ", ".join(
                f"Ch{i:04d}: {s.series_description}" for i, s in enumerate(selected)
            )
            self.selection_info.setText(f"{n} series selected  →  {parts}")
            self.run_btn.setEnabled(bool(self._models))

    # ------------------------------------------------------------------
    # Run segmentation
    # ------------------------------------------------------------------

    def _on_run_segmentation(self):
        if not self._selected_series:
            QMessageBox.warning(self, "No Series Selected", "Please select at least one series.")
            return

        idx = self.model_combo.currentIndex()
        if idx < 0 or idx >= len(self._models):
            QMessageBox.warning(self, "No Model Selected", "Please select a valid nnUNetv2 model.")
            return

        model = self._models[idx]

        folds_text = self.folds_edit.text().strip()
        if folds_text.lower() == "all" or not folds_text:
            folds = None
        else:
            folds = folds_text.split()

        # Prepare temp directories
        self._tmp_dir = tempfile.mkdtemp(prefix="quickseg_")
        tmp_input = os.path.join(self._tmp_dir, "input")
        tmp_output = os.path.join(self._tmp_dir, "output")
        os.makedirs(tmp_input, exist_ok=True)
        os.makedirs(tmp_output, exist_ok=True)

        self._log(f"Preparing NIfTI inputs in {tmp_input} ...")
        self.progress_bar.setVisible(True)
        self.run_btn.setEnabled(False)
        self.statusBar().showMessage("Preparing input NIfTI files…")

        try:
            series_files = [s.files for s in self._selected_series]
            self._input_nifti_paths = write_nifti_inputs(series_files, tmp_input)
        except Exception as e:
            self.progress_bar.setVisible(False)
            self.run_btn.setEnabled(True)
            QMessageBox.critical(self, "NIfTI Conversion Error", str(e))
            self._log(f"ERROR converting to NIfTI: {e}")
            return

        self._log(f"Written {len(self._input_nifti_paths)} NIfTI file(s).")
        self._log(f"Running nnUNetv2_predict with model: {model.display_name()}")

        self._seg_worker = SegmentationWorker(
            model=model,
            input_dir=tmp_input,
            output_dir=tmp_output,
            folds=folds,
            parent=self,
        )
        self._seg_worker.progress.connect(self._log)
        self._seg_worker.finished.connect(self._on_segmentation_done)
        self._seg_worker.error.connect(self._on_segmentation_error)
        self._seg_worker.start()
        self.statusBar().showMessage("Segmentation running…")

    def _on_segmentation_done(self, output_dir: str):
        self.progress_bar.setVisible(False)
        self.run_btn.setEnabled(True)
        self._log(f"Segmentation complete. Output: {output_dir}")
        self.statusBar().showMessage("Segmentation complete!")

        self._seg_path = find_segmentation_file(output_dir)
        if not self._seg_path:
            QMessageBox.warning(self, "No Output Found", f"Segmentation completed but no .nii.gz file found in {output_dir}.")
            return

        # Compute volumes
        try:
            volumes = compute_label_volumes(self._seg_path)
            self._display_volumes(volumes)
        except Exception as e:
            self._log(f"ERROR computing volumes: {e}")

        # Build ITK-SNAP command
        cmd = build_itksnap_command(self._input_nifti_paths, self._seg_path)
        self.itksnap_edit.setText(cmd)
        self._log(f"ITK-SNAP command: {cmd}")

        QMessageBox.information(
            self,
            "Segmentation Complete",
            f"Segmentation finished!\nOutput: {self._seg_path}\n\nSee results panel for volumes and ITK-SNAP command.",
        )

    def _on_segmentation_error(self, msg: str):
        self.progress_bar.setVisible(False)
        self.run_btn.setEnabled(True)
        QMessageBox.critical(self, "Segmentation Error", msg)
        self._log(f"SEGMENTATION ERROR: {msg}")
        self.statusBar().showMessage("Segmentation failed.")

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _display_volumes(self, volumes: List[LabelVolume]):
        self.results_table.setRowCount(len(volumes))
        for row, lv in enumerate(volumes):
            self.results_table.setItem(row, 0, QTableWidgetItem(str(lv.label)))
            self.results_table.setItem(row, 1, QTableWidgetItem(f"{lv.volume_mm3:,.1f}"))
            self.results_table.setItem(row, 2, QTableWidgetItem(f"{lv.volume_ml:.3f}"))
        self.results_table.resizeColumnsToContents()

    def _log(self, text: str):
        self.log_edit.appendPlainText(text.rstrip())

    def _copy_itksnap_cmd(self):
        cmd = self.itksnap_edit.text()
        if cmd:
            QApplication.clipboard().setText(cmd)
            self.statusBar().showMessage("ITK-SNAP command copied to clipboard.")

