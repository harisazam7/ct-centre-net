# CentreNet – detecting CT rotation-centre errors with a CNN

![CI](https://github.com/harisazam7/ct-centre-net/actions/workflows/ci.yml/badge.svg)

In computed tomography (CT), a wrong rotation-axis position makes the reconstruction show
double edges and arc artifacts. Classical calibration reconstructs the scan for many
candidate centres and picks the sharpest image. **CentreNet** instead estimates the centre
error **directly from a single reconstruction** with a small convolutional neural network.

| Method | Mean absolute error (same 60 test cases) | Time per image |
|---|---|---|
| Classical sharpness search (41 candidates, 0.25 px grid) | 0.354 px | 529 ms (CPU) |
| **CentreNet (CNN)** | **0.098 px** (0.128 px on all 400 test cases) | **0.37 ms** (Apple GPU, batched) |

*Results on a MacBook Air (Apple M5): 3000 training images, 25 epochs, 92 s training on the
Apple GPU (MPS); final validation MAE 0.141 px. Synthetic test set of 400 images with centre
shifts within ±4 px; the classical search was run on the first 60 of them. Timings are not
like-for-like (batched GPU inference vs. CPU reconstructions), but the classical method needs
41 reconstructions per image while the CNN needs none beyond the input.
Re-run `train.py` and `evaluate.ipynb` to reproduce.*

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
