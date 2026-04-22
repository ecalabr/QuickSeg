"""Discover nnUNetv2 models from the results directory."""

import os
import re
from dataclasses import dataclass
from typing import List, Optional


@dataclass
class ModelInfo:
    dataset_folder: str      # e.g. Dataset001_BrainTumour
    dataset_id: str          # e.g. 001
    dataset_name: str        # e.g. BrainTumour
    trainer: str             # e.g. nnUNetTrainer
    config: str              # e.g. 3d_fullres
    plans: str               # e.g. nnUNetPlans
    available_folds: List[str]
    results_dir: str

    def display_name(self) -> str:
        return f"Dataset{self.dataset_id} {self.dataset_name} | {self.config} | {self.trainer} | {self.plans}"

    def predict_args(self) -> dict:
        return {
            "dataset": self.dataset_folder,
            "config": self.config,
            "trainer": self.trainer,
            "plans": self.plans,
        }


def get_nnunet_results_dir() -> Optional[str]:
    """Return nnUNet results directory from env or default locations."""
    env = os.environ.get("nnUNet_results") or os.environ.get("NNUNET_RESULTS_FOLDER")
    if env and os.path.isdir(env):
        return env
    defaults = [
        os.path.expanduser("~/nnunet_results"),
        os.path.expanduser("~/nnUNet_results"),
        os.path.expanduser("~/.nnunet/results"),
    ]
    for d in defaults:
        if os.path.isdir(d):
            return d
    return None


_TRAINER_RE = re.compile(r"^(.+)__(.+)__(.+)$")
_DATASET_RE = re.compile(r"^Dataset(\d+)_(.+)$", re.IGNORECASE)


def find_models(results_dir: Optional[str] = None) -> List[ModelInfo]:
    """Scan results_dir for trained nnUNetv2 models."""
    if results_dir is None:
        results_dir = get_nnunet_results_dir()
    if results_dir is None or not os.path.isdir(results_dir):
        return []

    models: List[ModelInfo] = []

    for dataset_folder in sorted(os.listdir(results_dir)):
        dataset_path = os.path.join(results_dir, dataset_folder)
        if not os.path.isdir(dataset_path):
            continue
        dm = _DATASET_RE.match(dataset_folder)
        if not dm:
            continue
        dataset_id = dm.group(1)
        dataset_name = dm.group(2)

        for trainer_str in sorted(os.listdir(dataset_path)):
            trainer_path = os.path.join(dataset_path, trainer_str)
            if not os.path.isdir(trainer_path):
                continue
            tm = _TRAINER_RE.match(trainer_str)
            if not tm:
                continue
            trainer, plans, config = tm.group(1), tm.group(2), tm.group(3)

            # Collect available folds
            folds = []
            for entry in os.listdir(trainer_path):
                if entry.startswith("fold_") and os.path.isdir(os.path.join(trainer_path, entry)):
                    folds.append(entry.replace("fold_", ""))

            if not folds:
                continue

            models.append(ModelInfo(
                dataset_folder=dataset_folder,
                dataset_id=dataset_id,
                dataset_name=dataset_name,
                trainer=trainer,
                config=config,
                plans=plans,
                available_folds=sorted(folds),
                results_dir=results_dir,
            ))

    return models

