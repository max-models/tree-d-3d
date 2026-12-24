"""The Pyccel version (CPU) of the ``cart3_evaluate_host`` kernel."""

# ruff: noqa: F821 -- "int64[:]" annotations are Pyccel types, not Python names.
# mypy: ignore-errors

from math import sqrt

import numpy as np


def cart3_evaluate_host(
    spos: "float[:,:]",
    scharge: "float[:]",
    node_count: int,
    node_center: "float[:,:]",
    node_start: "int64[:]",
    node_end: "int64[:]",
    node_child: "int64[:]",
    local: "float[:,:]",
    mono_parent: "int64[:]",
    mono_dir: "int64[:]",
    ex: "int64[:]",
    ey: "int64[:]",
    ez: "int64[:]",
    grad: "int64[:,:]",
    pairs: "int64[:,:]",
    count: int,
    softening: float,
    phi: "float[:]",
    field: "float[:,:]",
    status: "int64[:]",
) -> None:
    """Far field from leaf expansions plus the exact near field of leaf pairs."""
    n_coef = local.shape[1]
    eps2 = softening * softening
    # fmt: off
    #$ omp parallel for firstprivate(mono) private(k, i, w, gx, gy, gz, mono_ptr) schedule(dynamic, 16)
    # fmt: on
    for node in range(node_count):
        if node_child[node] < 0:
            for k in range(node_start[node], node_end[node]):
                mono = np.empty(n_coef, dtype=float)
                mono[0] = 1.0
                for i in range(1, n_coef):
                    if mono_dir[i] == 0:
                        mono[i] = mono[mono_parent[i]] * (
                            spos[0, k] - node_center[node, 0]
                        )
                    elif mono_dir[i] == 1:
                        mono[i] = mono[mono_parent[i]] * (
                            spos[1, k] - node_center[node, 1]
                        )
                    else:
                        mono[i] = mono[mono_parent[i]] * (
                            spos[2, k] - node_center[node, 2]
                        )
                w = 0.0
                gx = 0.0
                gy = 0.0
                gz = 0.0
                for i in range(n_coef):
                    w += local[node, i] * mono[i]
                    if grad[i, 0] >= 0:
                        gx += ex[i] * local[node, i] * mono[grad[i, 0]]
                    if grad[i, 1] >= 0:
                        gy += ey[i] * local[node, i] * mono[grad[i, 1]]
                    if grad[i, 2] >= 0:
                        gz += ez[i] * local[node, i] * mono[grad[i, 2]]
                phi[k] += w
                field[0, k] -= gx
                field[1, k] -= gy
                field[2, k] -= gz
                del mono
    for pair in range(count):
        a = pairs[pair, 0]
        b = pairs[pair, 1]
        for ka in range(node_start[a], node_end[a]):
            xi = spos[0, ka]
            yi = spos[1, ka]
            zi = spos[2, ka]
            qi = scharge[ka]
            pi = 0.0
            fxi = 0.0
            fyi = 0.0
            fzi = 0.0
            start_b = node_start[b]
            if a == b:
                start_b = ka + 1
            for kb in range(start_b, node_end[b]):
                qj = scharge[kb]
                dx = xi - spos[0, kb]
                dy = yi - spos[1, kb]
                dz = zi - spos[2, kb]
                r2 = dx * dx + dy * dy + dz * dz + eps2
                if r2 == 0.0:
                    if qi != 0.0 and qj != 0.0:
                        status[0] = ka + 1
                        return
                    continue
                inv_r = 1.0 / sqrt(r2)
                inv_r3 = inv_r * inv_r * inv_r
                pi += qj * inv_r
                phi[kb] += qi * inv_r
                fxi += qj * inv_r3 * dx
                fyi += qj * inv_r3 * dy
                fzi += qj * inv_r3 * dz
                field[0, kb] -= qi * inv_r3 * dx
                field[1, kb] -= qi * inv_r3 * dy
                field[2, kb] -= qi * inv_r3 * dz
            phi[ka] += pi
            field[0, ka] += fxi
            field[1, ka] += fyi
            field[2, ka] += fzi
