# Blending in Time

Code for the paper

> R. Hou and D. Hong, *Blending in Time: A Closed-Form Monotone C² Time-Law
> for Interpolating Splines and Curvature-Continuous Paths with Prescribed
> Via-Point Times*.

You give via-points and the time at which each one must be reached. The method
returns a trajectory that

- reaches every via-point exactly at its prescribed time,
- has continuous velocity and acceleration (it is C² in time),
- never moves backwards along the path, for any choice of the times,
- is evaluated from an explicit formula: no linear system, no optimization,
  no numerical integration.

The method is developed for Yuksel's C² interpolating splines and then
generalized to any curvature-continuous (G²) path.

![A timed trajectory through seven via-points, with the closed-form bounds on speed and acceleration](c2timelaw/examples/output/quickstart.png)

## What is in this repository

| Folder | Content |
|---|---|
| [`c2timelaw/`](c2timelaw/) | A small Python toolbox. Start here if you want to use the method on your own via-points or paths. |
| [`paper_experiments/`](paper_experiments/) | The scripts that produce every figure and every number of the numerical section of the paper, and the interval-arithmetic confirmation of the constants. |
| [`reference_code/`](reference_code/) | The original implementation of the method by the first author. The experiments and the tests of the toolbox compare against it. |

## Using the method

```bash
pip install -e ./c2timelaw
```

```python
import numpy as np
from c2timelaw import YukselTrajectory

points = np.array([[1, 0], [0, 1], [-1, 0], [-1, -3], [-2, -3], [-3, -4], [-1, -4]], float)
times  = [-0.5, 1.0, 2.5, 4.0, 4.5, 6.0, 7.5]

traj = YukselTrajectory(points, times)
pos, vel, acc = traj.evaluate(np.linspace(-0.5, 7.5, 1000), order=2)
bounds = traj.kinematic_bounds()     # proved upper bounds on speed, acceleration and jerk
```

The toolbox needs only NumPy. Its own [README](c2timelaw/README.md) describes
rest-to-rest ends, closed paths, general G² paths, the bounds and time scaling,
and lists where each result of the paper is implemented.

## Reproducing the paper

```bash
pip install -r requirements.txt
cd paper_experiments
python3 verify.py
python3 baselines.py
python3 g2_extension.py
python3 certify_constants.py
python3 make_figures.py
python3 robot_example.py
```

| Script | What it produces | Run time |
|---|---|---|
| `verify.py` | Agreement with the original implementation, continuity at the via-points, the randomized test of the theorems, the tightness of the kinematic bounds, rest-to-rest ends. Writes `results/verify.json`, `results/verify_log.txt` and `results/tightness.npz`. | about 40 s |
| `baselines.py` | Comparison with cubic-spline and PCHIP time-laws. Writes `results/baselines.json`. | about 25 s |
| `g2_extension.py` | All numbers for curvature-continuous paths and the figure `fig_g2`. Writes `results/g2_extension.json` and `results/g2_extension_log.txt`. | about 90 s |
| `certify_constants.py` | Proof, with interval arithmetic, of the values and locations of the constants of the paper and of their rounded upper bounds. Writes `results/certify_constants.json` and `results/certify_constants_log.txt`. | about 5 s |
| `make_figures.py` | The other six figures of the paper. It reads `results/tightness.npz`, so run `verify.py` first. | about 5 s |
| `robot_example.py` | The example with a seven-joint robot arm (AgileX NERO, kinematic simulation): joint-space via-points from inverse kinematics, limits guaranteed by the bounds per joint, comparison with a cubic spline in joint space, and the figure `fig_robot`. Writes `results/robot_example.json` and `results/robot_example_log.txt`. It uses the toolbox in `c2timelaw/`. | about 10 s |

`timelaw.py` is the closed-form evaluator that these scripts share. It was
written independently of the toolbox, and the tests of the toolbox compare the
two.

The figures are written as PDF files to `paper_experiments/figures/` and as PNG
previews to `paper_experiments/preview/`. The folder `paper_experiments/results/`
already contains the output of a complete run. All random tests use fixed
seeds, so a new run reproduces the numbers of the paper. The run times were
measured on a desktop computer with Python 3.12, NumPy 1.26, SciPy 1.14,
Matplotlib 3.10 and mpmath 1.3.

## Tests of the toolbox

```bash
pip install pytest scipy matplotlib
cd c2timelaw
python3 -m pytest
```

The tests check the statements of the paper numerically on the examples of the
paper and on random problems, and they compare the toolbox with the original
implementation and with the experiment scripts.
