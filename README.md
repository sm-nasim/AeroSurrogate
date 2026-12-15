# AeroSurrogate

How does tilting a wing change its lift? AeroSurrogate lets you choose an airfoil (the cross-section of a wing), set its angle to the incoming air, and calculate the airflow, pressure and lift.

![A NACA 2412 airfoil tilts between −8° and +8°. Pressure changes around it while a dot tracks its lift coefficient on a graph.](pressure.gif)

## Reading the animation

Air flows from left to right along the thin lines. Blue shows lower pressure than the incoming air, and red shows higher pressure. Watch the blue region above the wing grow as the nose tilts up. The dot on the right shows the corresponding lift coefficient, a number that lets you compare lift at different angles.

Each frame is a separate steady-flow calculation. The model ignores air friction and cannot predict when flow separates from the wing or when the wing stalls.

## Try it on your computer

You need Python 3.12. The main solver runs on a CPU.

```bash
git clone https://github.com/sm-nasim/AeroSurrogate.git
cd AeroSurrogate
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, use `.venv\Scripts\Activate.ps1` in place of the `source` command.

### Reproduce the first frame

```bash
python solve.py 2412 4 --out flow.npz
```

The solver prints the lift coefficient and the output filename.

```text
NACA 2412  |  4°  |  CL 0.739476  |  flow.npz
```

- **2412** identifies the airfoil shape. Try `0012` for a symmetric section.
- **4** is the angle of attack in degrees. Change it to `0` or `-4` and compare the lift.
- **CL** is the lift coefficient. A negative value means the lift points downward.
- **flow.npz** stores the calculated airflow and pressure for further analysis.

To rebuild the animation above, run `python animate.py`. It saves `pressure.gif` in the project folder.

## Look inside the solver

The solver divides the airfoil outline into small straight segments called panels. It calculates how air moves around them, then adds up the pressure forces to find lift. By default it uses 320 panels. To check how the answer changes with resolution, try `--panels 160`.

<details>
<summary>Read the saved data in Python</summary>

```python
import numpy as np

with np.load("flow.npz") as flow:
    x, y = flow["x"], flow["y"]
    u, v = flow["u"], flow["v"]
    cp = flow["cp"]
```

The arrays `u` and `v` hold horizontal and vertical velocity divided by the incoming airspeed. The pressure coefficient `cp` is the quantity shown in color. Rows follow the vertical coordinate and columns follow the horizontal coordinate. The solver marks points inside or very close to the airfoil as `NaN`.

</details>

<details>
<summary>Train the optional neural networks</summary>

The panel solver can generate examples for two neural networks, U-Net and a Fourier neural operator (FNO). They learn to predict airflow and pressure from the wing shape and angle. You can skip this step to use the panel solver on its own.

Training requires an NVIDIA GPU. These commands use a CUDA 12.8 build of PyTorch.

```bash
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python field_data.py
python field_train.py --resume
python field_predict.py 2412 4 --model fno_basis --seed 17 --out prediction.npz
```

The `unet` and `fno` models predict the fields directly. The `unet_basis` and `fno_basis` models learn how the flow responds to two directions of incoming air and combine those responses for the requested angle. After training, predictions run on a CPU. Datasets and trained weights stay on your computer.

</details>

<details>
<summary>Run the solver tests</summary>

```bash
python -m pip install pytest
python -m pytest -q
```

</details>

## Author

[S M Nasim Uddin](https://github.com/sm-nasim) · [MIT license](LICENSE)
