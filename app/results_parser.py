"""Parse segmentation output NIfTI and compute label volumes."""

import os
from dataclasses import dataclass
from typing import List, Optional

import SimpleITK as sitk
import numpy as np


@dataclass
class LabelVolume:
    label: int
    voxel_count: int
    volume_mm3: float
    volume_ml: float


def find_segmentation_file(output_dir: str) -> Optional[str]:
    """Find the first .nii.gz or .nii file in output_dir."""
    for fname in sorted(os.listdir(output_dir)):
        if fname.endswith(".nii.gz") or fname.endswith(".nii"):
            return os.path.join(output_dir, fname)
    return None


def compute_label_volumes(seg_path: str) -> List[LabelVolume]:
    """Load segmentation and compute voxel volume for each non-zero label."""
    img = sitk.ReadImage(seg_path)
    spacing = img.GetSpacing()  # (x, y, z) in mm
    voxel_vol_mm3 = spacing[0] * spacing[1] * spacing[2]

    arr = sitk.GetArrayFromImage(img)  # z,y,x
    labels = sorted(int(l) for l in np.unique(arr) if l != 0)

    volumes = []
    for label in labels:
        count = int(np.sum(arr == label))
        vol_mm3 = count * voxel_vol_mm3
        volumes.append(LabelVolume(
            label=label,
            voxel_count=count,
            volume_mm3=vol_mm3,
            volume_ml=vol_mm3 / 1000.0,
        ))
    return volumes

