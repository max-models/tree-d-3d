"""The particle push of `tree_d_3d.simulation` on the GPU, in float64: kick and drift."""

from __future__ import annotations

from pathlib import Path

from cunumpy.kernels import CudaKernel

_SOURCE = Path(__file__).resolve().parent / "device_push.cu"

#: Electric half-kick, then the exact cyclotron drift and rotation.
kick_drift = CudaKernel.from_file(_SOURCE, name="device_kick_drift", block_size=256)

#: Electric half-kick.
kick = CudaKernel.from_file(_SOURCE, name="device_kick", block_size=256)
