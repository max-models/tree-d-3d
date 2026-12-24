"""The Metal version (Apple-silicon GPU, float32) of the ``octree_moments`` kernel."""

from __future__ import annotations

from tree_d_3d._types import Array
from tree_d_3d.kernels import KERNEL_PACKAGE

_SOURCE = """
    uint node = thread_position_in_grid.x;
    if (node >= node_center_shape[0]) return;
    float q = 0.0f, qabs = 0.0f, px = 0.0f, py = 0.0f, pz = 0.0f;
    float sxx = 0.0f, sxy = 0.0f, sxz = 0.0f, syy = 0.0f, syz = 0.0f, szz = 0.0f;
    float xm = node_center[3 * node], ym = node_center[3 * node + 1], zm = node_center[3 * node + 2];
    uint n = pos_shape[1];
    for (int64_t k = node_start[node]; k < node_end[node]; ++k) {
        int64_t j = perm[k];
        float c = charge[j];
        float dx = pos[j] - xm, dy = pos[n + j] - ym, dz = pos[2 * n + j] - zm;
        q += c;
        qabs += metal::abs(c);
        px += c * dx;
        py += c * dy;
        pz += c * dz;
        sxx += c * dx * dx;
        sxy += c * dx * dy;
        sxz += c * dx * dz;
        syy += c * dy * dy;
        syz += c * dy * dz;
        szz += c * dz * dz;
    }
    node_q[node] = q;
    node_qabs[node] = qabs;
    node_p[3 * node] = px;
    node_p[3 * node + 1] = py;
    node_p[3 * node + 2] = pz;
    node_s[6 * node] = sxx;
    node_s[6 * node + 1] = sxy;
    node_s[6 * node + 2] = sxz;
    node_s[6 * node + 3] = syy;
    node_s[6 * node + 4] = syz;
    node_s[6 * node + 5] = szz;
"""

_KERNEL = KERNEL_PACKAGE.metal_kernel(
    "tree_d_3d_octree_moments",
    _SOURCE,
    inputs=["pos", "charge", "perm", "node_center", "node_start", "node_end"],
    outputs=["node_q", "node_qabs", "node_p", "node_s"],
)


def octree_moments(
    pos: Array,
    charge: Array,
    perm: Array,
    node_count: int,
    node_center: Array,
    node_start: Array,
    node_end: Array,
    node_q: Array,
    node_qabs: Array,
    node_p: Array,
    node_s: Array,
) -> None:
    """Signed moments of every node about its centre."""
    if node_count:
        n = int(node_count)
        _KERNEL(
            pos,
            charge,
            perm,
            node_center[:n],
            node_start[:n],
            node_end[:n],
            out=(node_q[:n], node_qabs[:n], node_p[:n], node_s[:n]),
        )
