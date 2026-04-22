# QuickSeg — nnUNetv2 DICOM Segmentation GUI

A simple PyQt5 desktop app that lets you select a DICOM series from an exam folder and run an nnUNetv2 segmentation model on it.

## Features

- **DICOM folder browser** — recursively scans a folder, groups files by SeriesInstanceUID, displays the center slice (sorted along the IOP-derived normal axis) of each series as a thumbnail with its series description.
- **Multi-series selection** — check multiple series to supply them as multi-channel inputs to models that require it. Channel assignment follows click order and is displayed on each card.
- **Model discovery** — automatically scans your `nnUNet_results` directory (from the `nnUNet_results` env variable or common default paths) and populates a dropdown with all trained models.
- **Run segmentation** — converts selected DICOM series to NIfTI (via SimpleITK), writes them to a temp directory in nnUNet input format (`case_0000_0000.nii.gz`, etc.), then runs `nnUNetv2_predict` as a subprocess.
- **Results panel** — after segmentation, shows a table of per-label volumes (mm³ and mL) and an ITK-SNAP launch command you can copy and paste.

## Requirements

- Python ≥ 3.8
- nnUNetv2 installed and on your `PATH` (`nnUNetv2_predict` must be callable)
- ITK-SNAP installed (optional, for visualisation)

```
pip install -r requirements.txt
```

## Usage

```bash
python main.py
```

1. Click **Open DICOM Folder** and navigate to your exam directory.
2. Wait for thumbnails to load — each series appears as a card.
3. Check the series you want to segment (channel order = selection order).
4. Select a model from the **Model** dropdown.
5. Optionally edit the **Folds** field (default: `all`).
6. Click **▶ Run Segmentation**.
7. When complete, copy the ITK-SNAP command from the results panel to visualise the output.

## nnUNet Results Directory

The app searches for models in this order:
1. The path entered in the **nnUNet Results Dir** field.
2. The `nnUNet_results` environment variable.
3. `~/nnunet_results` or `~/nnUNet_results`.

Models are expected to follow the standard nnUNetv2 folder structure:
```
{results_dir}/
  DatasetXXX_Name/
    Trainer__Plans__Config/
      fold_0/
      fold_1/
      ...
```

## License

MIT

