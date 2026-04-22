"""Build platform-specific ITK-SNAP command to load images and segmentation."""

import platform
import shutil
from typing import List, Optional


def find_itksnap_executable() -> str:
    """Attempt to locate the itksnap executable."""
    candidates = ["itksnap", "ITK-SNAP", "ITK-SNAP.exe"]
    for name in candidates:
        found = shutil.which(name)
        if found:
            return found

    system = platform.system()
    if system == "Darwin":
        mac_paths = [
            "/Applications/ITK-SNAP.app/Contents/MacOS/ITK-SNAP",
            "/Applications/itksnap.app/Contents/MacOS/itksnap",
        ]
        for p in mac_paths:
            import os
            if os.path.isfile(p):
                return p
    elif system == "Windows":
        import os
        win_paths = [
            r"C:\Program Files\ITK-SNAP 3.8\bin\itksnap.exe",
            r"C:\Program Files\ITK-SNAP\bin\itksnap.exe",
        ]
        for p in win_paths:
            if os.path.isfile(p):
                return p

    return "itksnap"  # fallback — user may need to fix PATH


def build_itksnap_command(input_nifti_paths: List[str], seg_path: Optional[str]) -> str:
    """
    Build ITK-SNAP CLI command.
    First input is the main (greyscale) image (-g).
    Additional inputs are overlays (-o).
    Segmentation is loaded with -s.
    """
    exe = find_itksnap_executable()

    # Quote paths that contain spaces
    def q(p: str) -> str:
        return f'"{p}"' if " " in p else p

    parts = [exe]
    if input_nifti_paths:
        parts += ["-g", q(input_nifti_paths[0])]
        if len(input_nifti_paths) > 1:
            parts += ["-o"] + [q(p) for p in input_nifti_paths[1:]]
    if seg_path:
        parts += ["-s", q(seg_path)]

    return " ".join(parts)

