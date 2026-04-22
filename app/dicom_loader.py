"""DICOM loading, grouping by series, sorting slices, and extracting center slice."""

import os
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import pydicom


@dataclass
class SeriesInfo:
    series_uid: str
    series_description: str
    series_number: Optional[int]
    modality: str
    files: List[str]           # sorted by slice position
    center_slice_pixels: np.ndarray   # 2D uint8 array for display
    sorted_positions: List[float]     # projection positions along normal


def _parse_iop(ds) -> Optional[np.ndarray]:
    try:
        iop = [float(x) for x in ds.ImageOrientationPatient]
        return np.array(iop)
    except Exception:
        return None


def _slice_normal(iop: np.ndarray) -> np.ndarray:
    row = iop[:3]
    col = iop[3:]
    return np.cross(row, col)


def _project_ipp(ds, normal: np.ndarray) -> Optional[float]:
    try:
        ipp = np.array([float(x) for x in ds.ImagePositionPatient])
        return float(np.dot(ipp, normal))
    except Exception:
        return None


def _normalize_to_uint8(arr: np.ndarray) -> np.ndarray:
    arr = arr.astype(float)
    mn, mx = arr.min(), arr.max()
    if mx == mn:
        return np.zeros(arr.shape, dtype=np.uint8)
    arr = (arr - mn) / (mx - mn) * 255.0
    return arr.astype(np.uint8)


def _apply_window(pixels: np.ndarray, ds) -> np.ndarray:
    """Apply DICOM window center/width if available, else full range."""
    try:
        wc = float(ds.WindowCenter) if not hasattr(ds.WindowCenter, '__iter__') else float(ds.WindowCenter[0])
        ww = float(ds.WindowWidth) if not hasattr(ds.WindowWidth, '__iter__') else float(ds.WindowWidth[0])
        low = wc - ww / 2
        high = wc + ww / 2
        pixels = pixels.astype(float)
        pixels = np.clip(pixels, low, high)
        pixels = (pixels - low) / (high - low) * 255.0
        return pixels.astype(np.uint8)
    except Exception:
        return _normalize_to_uint8(pixels)


def load_series_from_folder(root_dir: str) -> List[SeriesInfo]:
    """Walk root_dir recursively, group DICOMs by SeriesInstanceUID, sort slices."""
    from collections import defaultdict

    # Map series_uid -> list of (filepath, dataset_header)
    series_map: dict = defaultdict(list)

    for dirpath, _, filenames in os.walk(root_dir):
        for fname in filenames:
            fpath = os.path.join(dirpath, fname)
            try:
                ds = pydicom.dcmread(fpath, stop_before_pixels=True, force=True)
                uid = str(getattr(ds, 'SeriesInstanceUID', 'UNKNOWN'))
                series_map[uid].append((fpath, ds))
            except Exception:
                pass

    result: List[SeriesInfo] = []

    for uid, items in series_map.items():
        if not items:
            continue

        # Use first dataset for metadata
        first_ds = items[0][1]
        desc = str(getattr(first_ds, 'SeriesDescription', 'No Description'))
        modality = str(getattr(first_ds, 'Modality', 'Unknown'))
        try:
            series_number = int(getattr(first_ds, 'SeriesNumber', 0))
        except Exception:
            series_number = None

        # Sort slices by position along slice normal
        iop = _parse_iop(first_ds)
        if iop is not None:
            normal = _slice_normal(iop)
        else:
            normal = np.array([0.0, 0.0, 1.0])

        positioned = []
        for fpath, ds in items:
            pos = _project_ipp(ds, normal)
            if pos is None:
                # fallback: use InstanceNumber
                try:
                    pos = float(ds.InstanceNumber)
                except Exception:
                    pos = 0.0
            positioned.append((pos, fpath))

        positioned.sort(key=lambda x: x[0])
        sorted_positions = [p for p, _ in positioned]
        sorted_files = [f for _, f in positioned]

        # Load center slice pixels
        center_idx = len(sorted_files) // 2
        center_pixels = np.zeros((256, 256), dtype=np.uint8)
        try:
            center_ds = pydicom.dcmread(sorted_files[center_idx])
            arr = center_ds.pixel_array.astype(float)
            # Apply rescale slope/intercept
            slope = float(getattr(center_ds, 'RescaleSlope', 1.0))
            intercept = float(getattr(center_ds, 'RescaleIntercept', 0.0))
            arr = arr * slope + intercept
            center_pixels = _apply_window(arr, center_ds)
            # Handle RGB
            if center_pixels.ndim == 3:
                center_pixels = center_pixels.mean(axis=2).astype(np.uint8)
        except Exception:
            pass

        result.append(SeriesInfo(
            series_uid=uid,
            series_description=desc,
            series_number=series_number,
            modality=modality,
            files=sorted_files,
            center_slice_pixels=center_pixels,
            sorted_positions=sorted_positions,
        ))

    # Sort by series number
    result.sort(key=lambda s: (s.series_number if s.series_number is not None else 9999))
    return result

