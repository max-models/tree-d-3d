"""The Pyccel version (CPU) of the ``evaluate_octree`` kernel of the 3D tree.

Barnes-Hut walk of every target over the octree with monopole, dipole and
quadrupole moments; leaves are summed exactly with the softened 3D Coulomb
kernel. The same opening rule as the 2D quadtree: a cell containing the target
is always opened and ``2 h < theta * distance`` accepts the cell.
"""

# ruff: noqa: F821 -- "int64[:]" annotations are Pyccel types, not Python names.
# mypy: ignore-errors

from math import sqrt

import numpy as np


def evaluate_octree(
    targets: "float[:,:]",
    exclude: "int64[:]",
    pos: "float[:,:]",
    charge: "float[:]",
    perm: "int64[:]",
    node_center: "float[:,:]",
    node_half: "float[:]",
    node_start: "int64[:]",
    node_end: "int64[:]",
    node_child: "int64[:]",
    node_q: "float[:]",
    node_qabs: "float[:]",
    node_p: "float[:,:]",
    node_s: "float[:,:]",
    theta: float,
    softening: float,
    stack: "int64[:]",
    phi: "float[:]",
    field: "float[:,:]",
    status: "int64[:]",
) -> None:
    """Potential ``(M,)`` and field ``(3, M)`` at targets, without ``k_e``."""
    eps2 = softening * softening
    num_targets = targets.shape[1]
    stack_size = stack.shape[0]
    num_bad = 0
    # fmt: off
    #$ omp parallel for firstprivate(walk) private(tx, ty, tz, skip, potential, ex, ey, ez, bad, top, node, first, k, j, c, dx, dy, dz, r2, inv_r, inv_r2, inv_r3, inv_r5, inv_r7, xm, ym, zm, half, rx, ry, rz, distance, inside, q, px, py, pz, sxx, sxy, sxz, syy, syz, szz, pr, srx, sry, srz, rsr, trace, radial, child, walk_ptr) reduction(+:num_bad) schedule(dynamic, 64)
    # fmt: on
    for i in range(num_targets):
        tx = targets[0, i]
        ty = targets[1, i]
        tz = targets[2, i]
        skip = exclude[i]
        bad = False
        potential = 0.0
        ex = 0.0
        ey = 0.0
        ez = 0.0
        walk = np.empty(stack_size, dtype=np.int64)
        walk[0] = 0
        top = 1
        while top > 0:
            top -= 1
            node = walk[top]
            if node_qabs[node] == 0.0:
                continue
            first = node_child[node]
            if first < 0:
                for k in range(node_start[node], node_end[node]):
                    j = perm[k]
                    c = charge[j]
                    if j == skip or c == 0.0:
                        continue
                    dx = tx - pos[0, j]
                    dy = ty - pos[1, j]
                    dz = tz - pos[2, j]
                    r2 = dx * dx + dy * dy + dz * dz + eps2
                    if r2 == 0.0:
                        bad = True
                        break
                    inv_r = 1.0 / sqrt(r2)
                    inv_r3 = inv_r * inv_r * inv_r
                    potential += c * inv_r
                    ex += c * inv_r3 * dx
                    ey += c * inv_r3 * dy
                    ez += c * inv_r3 * dz
                if bad:
                    top = 0
                continue
            xm = node_center[node, 0]
            ym = node_center[node, 1]
            zm = node_center[node, 2]
            half = node_half[node]
            rx = tx - xm
            ry = ty - ym
            rz = tz - zm
            distance = sqrt(rx * rx + ry * ry + rz * rz)
            inside = (
                tx >= xm - half
                and tx <= xm + half
                and ty >= ym - half
                and ty <= ym + half
                and tz >= zm - half
                and tz <= zm + half
            )
            if not inside and 2.0 * half < theta * distance:
                inv_r = 1.0 / sqrt(distance * distance + eps2)
                inv_r2 = inv_r * inv_r
                inv_r3 = inv_r2 * inv_r
                inv_r5 = inv_r3 * inv_r2
                inv_r7 = inv_r5 * inv_r2
                q = node_q[node]
                px = node_p[node, 0]
                py = node_p[node, 1]
                pz = node_p[node, 2]
                sxx = node_s[node, 0]
                sxy = node_s[node, 1]
                sxz = node_s[node, 2]
                syy = node_s[node, 3]
                syz = node_s[node, 4]
                szz = node_s[node, 5]
                pr = px * rx + py * ry + pz * rz
                srx = sxx * rx + sxy * ry + sxz * rz
                sry = sxy * rx + syy * ry + syz * rz
                srz = sxz * rx + syz * ry + szz * rz
                rsr = rx * srx + ry * sry + rz * srz
                trace = sxx + syy + szz
                potential += (
                    q * inv_r
                    + pr * inv_r3
                    + 0.5 * (3.0 * rsr * inv_r5 - trace * inv_r3)
                )
                radial = (
                    q * inv_r3
                    + 3.0 * pr * inv_r5
                    + 7.5 * rsr * inv_r7
                    - 1.5 * trace * inv_r5
                )
                ex += radial * rx - px * inv_r3 - 3.0 * srx * inv_r5
                ey += radial * ry - py * inv_r3 - 3.0 * sry * inv_r5
                ez += radial * rz - pz * inv_r3 - 3.0 * srz * inv_r5
            else:
                for child in range(8):
                    walk[top] = first + child
                    top += 1
        if bad:
            num_bad += 1
            phi[i] = 1.0e300
        else:
            phi[i] = potential
            field[0, i] = ex
            field[1, i] = ey
            field[2, i] = ez
    if num_bad > 0:
        for i in range(num_targets):
            if phi[i] == 1.0e300:
                phi[i] = 0.0
                status[0] = i + 1
                return
