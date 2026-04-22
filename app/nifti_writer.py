"""Convert selected DICOM series to NIfTI files for nnUNetv2 input."""

import os
from typing import List

import SimpleITK as sitk
import numpy as np


def dicom_series_to_sitk(files: List[str]) -> sitk.Image:
    """Read a sorted list of DICOM slice files into a SimpleITK 3D image."""
    reader = sitk.ImageSeriesReader()
    reader.SetFileNames(files)
    reader.MetaDataDictionaryArrayUpdateOn()
    reader.LoadPrivateTagsOn()
    return reader.Execute()


def write_nifti_inputs(series_files_list: List[List[str]], output_dir: str, case_id: str = "case_0000") -> List[str]:
    """
    Write one NIfTI per channel.
    series_files_list: list of sorted file lists, one per channel.
    Returns list of written file paths.
    """
    os.makedirs(output_dir, exist_ok=True)
    written = []
    for channel_idx, files in enumerate(series_files_list):
        img = dicom_series_to_sitk(files)
        out_path = os.path.join(output_dir, f"{case_id}_{channel_idx:04d}.nii.gz")
        sitk.WriteImage(img, out_path)
        written.append(out_path)
    return written

