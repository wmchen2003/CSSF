# CSSF

PyTorch implementation of the method described in *Semi-supervised Colposcopic Lesion Segmentation based on Lesion-aware Progressive Mixing and Pseudo-label Reweighting*.

CSSF integrates lesion-aware progressive mixing (LPM) and reliability-guided pseudo-label reweighting (RPR) into a Mean Teacher framework for colposcopic lesion segmentation.

This repository is a reconstructed implementation of the manuscript. See [implementation notes](IMPLEMENTATION.md) for settings that still require verification against the original experimental code. The reported paper results have not been reproduced with this version.

## Requirements

Python 3.10 or 3.11, PyTorch 2.2 or later, and a CUDA-capable GPU are recommended. Install the PyTorch build appropriate for your CUDA environment first, then install the remaining dependencies:

```bash
pip install -r requirements.txt
```

## Data preparation

The clinical images and annotations are not included. Prepare authorized data with the following structure:

```text
data/colposcopy/
    images/
    masks/
splits/
    labeled_10.csv
    unlabeled_10.csv
    val.csv
    test.csv
```

Each split is a CSV with columns `image,mask,patient_id`. Paths are relative to the data root. Leave `mask` empty for unlabeled images. Masks must be single-channel PNGs with integer class IDs (0: background, 1: CA, 2: HSIL, 3: LSIL); convert color-coded masks before training. Patient IDs must be pseudonymous. Keep all images of a patient in the same split. The labeled and unlabeled training subsets must be disjoint by patient; the validation and test patients must not occur in either subset. Use the original experimental split files to reproduce the manuscript results.

## Training

For the 10% labeled setting:

```bash
python train.py --root data/colposcopy --labeled splits/labeled_10.csv --unlabeled splits/unlabeled_10.csv --val splits/val.csv --output runs/cssf_10
```

The default configuration is in `config.yaml`. Override individual parameters with `--set key=value`. The best student checkpoint is selected using validation Dice and saved as `best.pth`. The last epoch and training log are saved in the output directory.

## Evaluation

```bash
python test.py --root data/colposcopy --test splits/test.csv --checkpoint runs/cssf_10/best.pth --output runs/test_10 --save-masks
```

Dice and IoU are returned as fractions; HD95 and ASSD are reported in resized-image pixels. The script saves per-image results and patient-level bootstrap confidence intervals. See `IMPLEMENTATION.md` for the aggregation and empty-mask conventions. Only the student is used at inference.

## Code

- `train.py`: CSSF training
- `dataset.py`: data loading and weak/strong augmentations
- `models/unet.py`: segmentation backbone
- `utils/lpm.py`: lesion-aware patch selection and synchronized mixing
- `utils/losses.py`: reliability weights and segmentation losses
- `test.py`: evaluation and mask export

## Citation

Please cite the accompanying manuscript when using this work. The final bibliographic information will be added after publication.

