"""Run nnUNetv2_predict as a subprocess in a QThread."""

import os
import subprocess
import shutil
import sys
from pathlib import Path
from typing import List, Optional

from PyQt5.QtCore import QThread, pyqtSignal

from app.model_finder import ModelInfo


def _find_nnunet_predict() -> List[str]:
    """
    Return a command list that runs nnUNetv2_predict under *exactly*
    sys.executable, guaranteeing the same numpy/blosc2 as the GUI process.

    Always prefix with sys.executable so the OS shebang is bypassed and no
    foreign PYTHONPATH can inject a different numpy.
    """
    bin_dir = Path(sys.executable).parent
    for name in ("nnUNetv2_predict", "nnUNetv2_predict.exe"):
        candidate = bin_dir / name
        if candidate.is_file():
            # Force our interpreter — bypasses the script's shebang entirely
            return [sys.executable, str(candidate)]

    # Fall back to running as a module
    return [sys.executable, "-m", "nnunetv2.inference.predict_from_raw_data"]


def _clean_env() -> dict:
    """
    Return a copy of os.environ with variables that can cause binary
    incompatibilities removed.  Keeps all conda/PATH plumbing intact.
    """
    env = os.environ.copy()
    # Remove any PYTHONPATH that could inject packages from another env
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    return env


class SegmentationWorker(QThread):
    progress = pyqtSignal(str)       # log line
    finished = pyqtSignal(str)       # output directory path
    error = pyqtSignal(str)          # error message

    def __init__(
        self,
        model: ModelInfo,
        input_dir: str,
        output_dir: str,
        folds: Optional[List[str]] = None,
        parent=None,
    ):
        super().__init__(parent)
        self.model = model
        self.input_dir = input_dir
        self.output_dir = output_dir
        self.folds = folds  # None means "all"

    def run(self):
        cmd = self._build_command()
        self.progress.emit(f"Running: {' '.join(cmd)}\n")
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                env=_clean_env(),
            )
            for line in proc.stdout:
                self.progress.emit(line)
            proc.wait()
            if proc.returncode != 0:
                self.error.emit(f"nnUNetv2_predict exited with code {proc.returncode}")
                return
        except FileNotFoundError:
            self.error.emit(
                f"nnUNetv2_predict not found in {Path(sys.executable).parent} or on PATH. "
                "Make sure nnUNetv2 is installed in the same environment as QuickSeg."
            )
            return
        except Exception as e:
            self.error.emit(str(e))
            return

        self.finished.emit(self.output_dir)

    def _build_command(self) -> List[str]:
        m = self.model
        cmd = _find_nnunet_predict() + [
            "-i", self.input_dir,
            "-o", self.output_dir,
            "-d", m.dataset_folder,
            "-c", m.config,
            "-tr", m.trainer,
            "-p", m.plans,
        ]
        if self.folds:
            cmd += ["-f"] + self.folds
        else:
            cmd += ["-f", "all"]
        return cmd

