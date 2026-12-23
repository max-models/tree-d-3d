"""The kernels of the single-precision FMM on the GPU (`tree_d_3d.device_fmm`).

One CUDA file with an entry point per phase, compiled per expansion order and interaction
(`phase`); it has no CPU version, because `tree_d_3d.flat_tree.FlatQuadtree.fmm` is one.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cunumpy as xp

#: The phases, in the order they run; ``device_fmm_<phase>`` in ``device_fmm.cu``.
PHASES = (
    "keys",
    "split",
    "leaves",
    "m2m",
    "traverse",
    "rows",
    "m2l",
    "l2l",
    "evaluate",
)

_FOLDER = Path(__file__).resolve().parent


@lru_cache(maxsize=None)
def phase(name: str, order: int, log: bool):
    """The kernel of one phase for expansions of ``order``, for line charges if ``log``."""
    if name not in PHASES:
        raise KeyError(f"{name!r} is no phase of the FMM; have {PHASES}")
    return xp.kernels.CudaKernel.from_file(
        _FOLDER / "device_fmm.cu",
        name=f"device_fmm_{name}",
        options=(f"-DORDER={int(order)}", f"-DLOG_KERNEL={int(log)}"),
        include_dirs=(_FOLDER.parents[2],),
        block_size=128,
    )
