"""Time a step of `ElectrostaticSimulation` on the CPU and the GPU.

Usage: ``python benchmarks/device_step.py [N ...] [--backend numpy cupy]``. Uniform particles
of both signs, both kernels, the default ``theta`` and orders. Set ``OMP_NUM_THREADS`` for the
CPU. Prints the median and the fastest of five runs per case.
"""

import argparse
import statistics
import time

import cunumpy as xp
import numpy as np

from tree_d_3d import ChargedBody, ElectrostaticSimulation, Quad


def milliseconds_per_step(n: int, kernel: str) -> list[float]:
    """The time per step of five runs of a few steps, after a warm-up."""
    rng = np.random.default_rng(0)
    pos = rng.uniform(-1, 1, (2, n))
    bodies = [ChargedBody(*pos[:, i], charge=(-1.0) ** i) for i in range(n)]
    sim = ElectrostaticSimulation(
        bodies,
        Quad(0.0, 0.0, 1.0),
        k_e=1 / n,
        softening=1e-3,
        dt=1e-3,
        kernel=kernel,
    )

    def run(steps: int) -> float:
        start = time.perf_counter()
        for _ in range(steps):
            sim.step()
        if xp.get_backend() == "cupy":
            import cupy

            cupy.cuda.Stream.null.synchronize()
        return 1e3 * (time.perf_counter() - start) / steps

    steps = max(1, min(50, int(200 / run(2))))
    return [run(steps) for _ in range(5)]


def main() -> None:
    """Print one line per backend, kernel and number of particles."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("n", type=int, nargs="*", default=[20_000, 200_000, 1_000_000])
    parser.add_argument("--backend", nargs="+", default=["numpy", "cupy"])
    arguments = parser.parse_args()
    for backend in arguments.backend:
        with xp.use_backend(backend):
            for kernel in ("coulomb", "log"):
                for n in arguments.n:
                    times = milliseconds_per_step(n, kernel)
                    print(
                        f"{backend:6s} {kernel:8s} {n:9d} particles: "
                        f"{statistics.median(times):8.2f} ms per step "
                        f"(fastest {min(times):.2f})",
                        flush=True,
                    )


if __name__ == "__main__":
    main()
