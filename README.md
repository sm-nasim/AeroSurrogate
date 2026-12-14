# AeroSurrogate

A Python solver for steady, two-dimensional potential flow around NACA four-digit airfoils. The source-panel method uses a common vortex sheet and a trailing-edge Kutta condition. Optional PyTorch models approximate the velocity and pressure fields with a U-Net or Fourier neural operator.

![NACA 3412 pressure contours over a sweep of incidence angles](pressure.gif)

The animation sweeps through steady solutions from −12° to +12°. The model assumes incompressible, inviscid flow and does not resolve viscous drag, separation or stall.

## Setup

Use Python 3.12. The panel solver runs on a CPU.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Solve an airfoil

```bash
python solve.py 2412 4 --panels 320 --out flow.npz
```

The first argument is the four-digit section code, including leading zeros. The second is the angle of attack in degrees. Use an even number of panels. The solver prints the lift coefficient and saves grid coordinates, normalized velocity components, pressure coefficient, panel vertices and surface pressure.

```python
import numpy as np

with np.load("flow.npz") as flow:
    x, y = flow["x"], flow["y"]
    u, v, cp = flow["u"], flow["v"], flow["cp"]
```

The field arrays use row order `(y, x)`. Masked points inside or within 0.006 chord of the airfoil are stored as NaN. Run `python animate.py` to regenerate the contour loop.

## Optional neural solvers

Generate reference fields locally and train the models on a CUDA-capable GPU. The following installation targets CUDA 12.8.

```bash
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
OPENBLAS_NUM_THREADS=1 python field_data.py
python field_train.py --resume
python field_predict.py 3412 6 --model fno_basis --seed 17 --out prediction.npz
```

Use `unet` or `fno` for direct field prediction. The `unet_basis` and `fno_basis` variants predict two velocity responses and combine them at the requested incidence before computing pressure. Inference runs on the CPU after training. Generated datasets and weights remain local.

## Tests

```bash
python -m pip install pytest
python -m pytest -q
```

[MIT license](LICENSE)
