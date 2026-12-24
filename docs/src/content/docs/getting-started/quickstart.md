---
title: Quickstart
description: Evaluate fields with a tree, the FMM or a direct sum, and run a simulation.
---

First, ensure that `tree-d-3d` is [installed](/tree-d-3d/getting-started/installation/).

Arrays of particles are component-major: positions have shape `(2, N)` in 2D and `(3, N)` on
the 3D octree (`FlatOctree`, `Cube`, `direct_field_3d`; `direct_field` dispatches on the
number of components).

```python
import numpy as np

from tree_d_3d import (
    ChargedBody,
    ElectrostaticSimulation,
    FlatQuadtree,
    Quad,
    direct_field,
)

rng = np.random.default_rng(0)
pos = rng.uniform(-1.0, 1.0, (2, 5000))  # pos[0] is x
charge = rng.choice([-1.0, 1.0], 5000)
others = np.arange(5000)  # exclude each particle's own charge

# Barnes-Hut tree walk against the direct sum (fields without k_e)
tree = FlatQuadtree(pos, charge, Quad(0.0, 0.0, 1.0))
phi, field = tree.evaluate(pos, exclude=others, theta=0.5, softening=1e-3)
phi_ref, field_ref = direct_field(pos, pos, charge, softening=1e-3, exclude=others)

# line charges with the fast multipole method
phi, field = FlatQuadtree(
    pos, charge, Quad(0.0, 0.0, 1.0), kernel="log", order=12
).fmm()

# a cloud of protons in normalized units
bodies = [ChargedBody(x, y) for x, y in rng.normal(0.0, 0.1, (200, 2))]
sim = ElectrostaticSimulation(
    bodies, Quad(0.0, 0.0, 1.0), k_e=1.0, softening=1e-3, dt=1e-4
)
for _ in range(100):
    sim.step()
print(sim.get_total_energy())
```

The 3D octree takes positions `(3, N)` and a `Cube` root, and supports the walk, the Cartesian
FMM and the exact direct sum:

```python
from tree_d_3d import Cube, FlatOctree, direct_field

pos3 = rng.uniform(-1.0, 1.0, (3, 5000))
tree3 = FlatOctree(pos3, charge, Cube(0.0, 0.0, 0.0, 1.0))
phi3, field3 = tree3.evaluate(pos3, exclude=others, theta=0.5, softening=1e-3)
phi3_fmm, field3_fmm = tree3.fmm(theta=0.5, softening=1e-3)
phi3_ref, field3_ref = direct_field(pos3, pos3, charge, softening=1e-3, exclude=others)
```

With neither `theta` nor `order` given, the FMM on the CPU uses the pair that takes the least
time at the accuracy of `theta=0.5` with order 18 (line charges) or 4 (point charges):
`tree_d_3d.simulation.FMM_THETA_ORDER`. Pass `theta`, `order` or both to choose the accuracy.

On the CuPy backend (`cunumpy.use_backend("cupy")`) the trees and direct sums take and
return CuPy arrays and run the CUDA kernels.

`ElectrostaticSimulation` keeps its particles on the GPU there and computes their fields in
single precision with `DeviceFMM`, for point and line charges:

```python
import cunumpy as xp

with xp.use_backend("cupy"):
    sim = ElectrostaticSimulation(
        bodies,
        Quad(0.0, 0.0, 1.0),
        k_e=1.0,
        softening=1e-3,
        dt=1e-4,
        direct_threshold=100,
    )
    for _ in range(100):
        sim.step()
    print(sim.positions)  # back on the host
```

The field error is that of the float64 FMM at the same `theta` and `order` (for line charges
with `square=False`), down to about 1e-6. `precision="float64"` keeps the particles on the host
and uses `FlatQuadtree`. Reading `sim.positions`, a body's `pos` or another particle attribute
copies the particles to the host and back, so do it only when you need them. After a step, read
the attribute again before you use or change it: an array kept from before is out of date, and
changes to it are lost. `python benchmarks/device_step.py` times a step on the CPU and the GPU.

Fields are returned without the Coulomb constant: multiply by `tree_d_3d.K_E` for SI units.
The simulation includes it (`k_e=tree_d_3d.K_E` by default).

See the [API reference](/tree-d-3d/api/tree_d_3d/) for every module and function.
