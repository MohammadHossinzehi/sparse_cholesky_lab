"""Test matrix generators. All return full (both triangles) symmetric storage."""

from __future__ import annotations

import random
from typing import List, Tuple

from .csc import CSCMatrix


def laplacian_2d(nx: int, ny: int, shift: float = 0.0) -> CSCMatrix:
    """5 point finite difference Laplacian on an nx by ny grid (Dirichlet)."""
    def idx(x, y):
        return x + nx * y

    trip: List[Tuple[int, int, float]] = []
    for y in range(ny):
        for x in range(nx):
            k = idx(x, y)
            trip.append((k, k, 4.0 + shift))
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                u, v = x + dx, y + dy
                if 0 <= u < nx and 0 <= v < ny:
                    trip.append((k, idx(u, v), -1.0))
    n = nx * ny
    return CSCMatrix.from_triplets(n, n, trip)


def laplacian_3d(nx: int, ny: int, nz: int) -> CSCMatrix:
    """7 point Laplacian on a 3D grid: much denser factors than 2D."""
    def idx(x, y, z):
        return x + nx * (y + ny * z)

    trip = []
    for z in range(nz):
        for y in range(ny):
            for x in range(nx):
                k = idx(x, y, z)
                trip.append((k, k, 6.0))
                for d in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
                    u, v, w = x + d[0], y + d[1], z + d[2]
                    if 0 <= u < nx and 0 <= v < ny and 0 <= w < nz:
                        trip.append((k, idx(u, v, w), -1.0))
    n = nx * ny * nz
    return CSCMatrix.from_triplets(n, n, trip)


def random_spd(n: int, density: float, seed: int = 0) -> CSCMatrix:
    """Random sparse SPD matrix: random symmetric off diagonals, then a
    diagonal that makes every row strictly diagonally dominant."""
    rng = random.Random(seed)
    off = {}
    target = max(1, int(density * n * (n - 1) / 2))
    attempts = 0
    while len(off) < target and attempts < 50 * target:
        attempts += 1
        i, j = rng.randrange(n), rng.randrange(n)
        if i == j:
            continue
        a, b = min(i, j), max(i, j)
        off[(a, b)] = rng.uniform(-1.0, 1.0)
    rowsum = [0.0] * n
    trip = []
    for (a, b), v in off.items():
        trip.append((a, b, v))
        trip.append((b, a, v))
        rowsum[a] += abs(v)
        rowsum[b] += abs(v)
    for i in range(n):
        trip.append((i, i, rowsum[i] + 1.0 + rng.random()))
    return CSCMatrix.from_triplets(n, n, trip)


def arrowhead(n: int) -> CSCMatrix:
    """Dense first row and column. Natural order fills L completely;
    putting the hub last gives zero fill: the textbook ordering example."""
    trip = []
    for i in range(n):
        trip.append((i, i, float(n) + 1.0))
        if i:
            trip.append((0, i, 1.0))
            trip.append((i, 0, 1.0))
    return CSCMatrix.from_triplets(n, n, trip)


def kkt(nh: int, nc: int, seed: int = 0) -> CSCMatrix:
    """Symmetric quasi definite saddle point matrix [[H, B^T], [B, -delta I]].

    H is SPD and the (2,2) block negative definite, so it is indefinite but
    LDL^T exists for *every* symmetric permutation (Vanderbei 1995).
    """
    rng = random.Random(seed)
    H = random_spd(nh, min(1.0, 4.0 / max(nh, 1)), seed)
    trip = list(H.triplets())
    for c in range(nc):
        cols = rng.sample(range(nh), k=min(nh, 3))
        for j in cols:
            v = rng.uniform(-1.0, 1.0)
            trip.append((nh + c, j, v))
            trip.append((j, nh + c, v))
        trip.append((nh + c, nh + c, -0.5 - rng.random()))
    n = nh + nc
    return CSCMatrix.from_triplets(n, n, trip)
