# CentreNet – detecting CT rotation-centre errors with a CNN

In computed tomography (CT), a wrong rotation-axis position makes the reconstruction show
double edges and arc artifacts. Classical calibration reconstructs the scan for many
candidate centres and picks the sharpest image. **CentreNet** instead estimates the centre
error **directly from a single reconstruction** with a small convolutional neural network.

| Method | Mean absolute error | Time per image |
|---|---|---|
| Classical sharpness search (41 candidates, 0.25 px grid) | 0.35 px | ~1.3 s |
| **CentreNet (CNN)** | **0.19 px** | **~8 ms** |

*Results from a reference run (CPU, 1500 training images, 12 epochs, synthetic test set of
400 images, shifts within ±4 px). Re-run `train.py` and `evaluate.ipynb` to reproduce.*

## How it works
* **Data:** random ellipse phantoms → parallel-beam sinograms (180 angles, 128 detector pixels,
  0.5 % noise) → a random centre error δ ∈ [−4, 4] px (a shift of the sinogram along the
  detector axis) → filtered back-projection.
* **Model:** 4 convolutional blocks + global average pooling + small regression head,
  trained with Smooth-L1 loss (PyTorch, Apple GPU via MPS when available).
* **Baseline:** grid search over candidate centres, maximising the image gradient energy.

## Run
```bash
conda activate ml                       # numpy, scipy, scikit-image, joblib, pytorch
python train.py                         # generates data, trains, saves model/centrenet.pt
jupyter lab evaluate.ipynb              # comparison, plots, corrected reconstructions
pytest -q                               # tests
```

## Limitations and next steps
Synthetic 2D parallel-beam data and a single error parameter. Next: cone-beam geometry
(e.g. with LEAP), realistic phantoms, several geometry parameters (detector tilt, source
position), and validation on real scans.

## Project structure
```
ctnet/data.py        phantoms, sinograms, centre-shift errors, FBP
ctnet/model.py       CentreNet (CNN)
ctnet/classical.py   sharpness-based baseline
train.py             data generation + training
evaluate.ipynb       evaluation and figures
tests/               pytest
```
