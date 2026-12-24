"""The cubic cells of the octrees."""

from __future__ import annotations

import numpy as np


class Cube:
    """A cube cell (centre and half-width) of a 3D octree.

    The eight octants are numbered by bits: ``k = [x > xmid] + 2 [y < ymid]
    + 4 [z > zmid]``; a point on a dividing plane goes to the lower bit value.
    """

    xmid: float
    ymid: float
    zmid: float
    half: float

    def __init__(
        self, x_mid: float, y_mid: float, z_mid: float, half_size: float
    ) -> None:
        """Initialize a cube.

        Args:
            x_mid, y_mid, z_mid: Centre coordinates
            half_size: Half-width of the cube
        """
        self.xmid = float(x_mid)
        self.ymid = float(y_mid)
        self.zmid = float(z_mid)
        self.half = float(half_size)

    def contains(self, x: float, y: float, z: float) -> bool:
        """Check if a point is within this cube."""
        return (
            x >= self.xmid - self.half
            and x <= self.xmid + self.half
            and y >= self.ymid - self.half
            and y <= self.ymid + self.half
            and z >= self.zmid - self.half
            and z <= self.zmid + self.half
        )

    def child(self, octant: int) -> Cube:
        """The octant ``octant`` (0..7) of half the size."""
        signs = (
            (-1.0, 1.0, -1.0),
            (1.0, 1.0, -1.0),
            (-1.0, -1.0, -1.0),
            (1.0, -1.0, -1.0),
            (-1.0, 1.0, 1.0),
            (1.0, 1.0, 1.0),
            (-1.0, -1.0, 1.0),
            (1.0, -1.0, 1.0),
        )
        sx, sy, sz = signs[int(octant)]
        half = self.half / 2.0
        return Cube(
            self.xmid + sx * half,
            self.ymid + sy * half,
            self.zmid + sz * half,
            half,
        )

    def octants(self) -> tuple[Cube, ...]:
        """The eight child cubes."""
        return tuple(self.child(k) for k in range(8))

    @property
    def corners(self) -> np.ndarray:
        """The eight corners, shape ``(8, 3)``."""
        h = self.half
        return np.array(
            [
                (self.xmid + sx * h, self.ymid + sy * h, self.zmid + sz * h)
                for sx in (-1.0, 1.0)
                for sy in (-1.0, 1.0)
                for sz in (-1.0, 1.0)
            ]
        )
