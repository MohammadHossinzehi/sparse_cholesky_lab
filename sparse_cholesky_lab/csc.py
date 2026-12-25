"""Compressed sparse column (CSC) matrices in plain Python.

Everything in this package works on one small, explicit data structure:

    indptr  : list[int] of length ncols + 1
    indices : list[int] of row indices, sorted inside each column
    data    : list[float] of values aligned with ``indices``

Column ``j`` owns ``indices[indptr[j]:indptr[j + 1]]``. Keeping the layout this
plain makes every algorithm in the package readable line by line against the
textbook (Davis, "Direct Methods for Sparse Linear Systems", SIAM 2006).
"""

from __future__ import annotations

from typing import Iterable, List, Sequence, Tuple


class CSCMatrix:
    __slots__ = ("nrows", "ncols", "indptr", "indices", "data")

    def __init__(self, nrows: int, ncols: int, indptr: List[int],
                 indices: List[int], data: List[float]):
        if len(indptr) != ncols + 1:
            raise ValueError("indptr must have ncols + 1 entries")
        if len(indices) != len(data) or indptr[-1] != len(indices):
            raise ValueError("indices/data length does not match indptr")
        self.nrows = nrows
        self.ncols = ncols
        self.indptr = indptr
        self.indices = indices
        self.data = data

    # construction -----------------------------------------------------------
    @classmethod
    def from_triplets(cls, nrows: int, ncols: int,
                      triplets: Iterable[Tuple[int, int, float]]) -> "CSCMatrix":
        """Build from (row, col, value) triplets. Duplicates are summed."""
        cols: List[dict] = [dict() for _ in range(ncols)]
        for i, j, v in triplets:
            if not (0 <= i < nrows and 0 <= j < ncols):
                raise IndexError(f"entry ({i}, {j}) outside {nrows}x{ncols}")
            col = cols[j]
            col[i] = col.get(i, 0.0) + float(v)
        indptr = [0]
        indices: List[int] = []
        data: List[float] = []
        for col in cols:
            for i in sorted(col):
                indices.append(i)
                data.append(col[i])
            indptr.append(len(indices))
        return cls(nrows, ncols, indptr, indices, data)

    @classmethod
    def from_dense(cls, rows: Sequence[Sequence[float]], tol: float = 0.0) -> "CSCMatrix":
        nrows = len(rows)
        ncols = len(rows[0]) if nrows else 0
        trip = [(i, j, rows[i][j]) for j in range(ncols) for i in range(nrows)
                if abs(rows[i][j]) > tol]
        return cls.from_triplets(nrows, ncols, trip)

    @classmethod
    def identity(cls, n: int) -> "CSCMatrix":
        return cls(n, n, list(range(n + 1)), list(range(n)), [1.0] * n)

    # basic queries ----------------------------------------------------------
    @property
    def nnz(self) -> int:
        return self.indptr[-1]

    @property
    def shape(self) -> Tuple[int, int]:
        return (self.nrows, self.ncols)

    def column(self, j: int) -> Tuple[List[int], List[float]]:
        a, b = self.indptr[j], self.indptr[j + 1]
        return self.indices[a:b], self.data[a:b]

    def get(self, i: int, j: int) -> float:
        a, b = self.indptr[j], self.indptr[j + 1]
        # binary search: indices are sorted within a column
        lo, hi = a, b
        while lo < hi:
            mid = (lo + hi) // 2
            if self.indices[mid] < i:
                lo = mid + 1
            else:
                hi = mid
        if lo < b and self.indices[lo] == i:
            return self.data[lo]
        return 0.0

    def to_dense(self) -> List[List[float]]:
        out = [[0.0] * self.ncols for _ in range(self.nrows)]
        for j in range(self.ncols):
            for p in range(self.indptr[j], self.indptr[j + 1]):
                out[self.indices[p]][j] += self.data[p]
        return out

    def triplets(self):
        for j in range(self.ncols):
            for p in range(self.indptr[j], self.indptr[j + 1]):
                yield self.indices[p], j, self.data[p]

    # algebra ----------------------------------------------------------------
    def matvec(self, x: Sequence[float]) -> List[float]:
        if len(x) != self.ncols:
            raise ValueError("dimension mismatch")
        y = [0.0] * self.nrows
        ind, dat, ptr = self.indices, self.data, self.indptr
        for j in range(self.ncols):
            xj = x[j]
            if xj == 0.0:
                continue
            for p in range(ptr[j], ptr[j + 1]):
                y[ind[p]] += dat[p] * xj
        return y

    def transpose(self) -> "CSCMatrix":
        """Transpose by counting sort; output columns come out sorted."""
        count = [0] * (self.nrows + 1)
        for i in self.indices:
            count[i + 1] += 1
        for i in range(self.nrows):
            count[i + 1] += count[i]
        indptr = count[:]
        nxt = count[:-1]
        indices = [0] * self.nnz
        data = [0.0] * self.nnz
        for j in range(self.ncols):
            for p in range(self.indptr[j], self.indptr[j + 1]):
                q = nxt[self.indices[p]]
                nxt[self.indices[p]] += 1
                indices[q] = j
                data[q] = self.data[p]
        return CSCMatrix(self.ncols, self.nrows, indptr, indices, data)

    def is_symmetric(self, tol: float = 1e-12) -> bool:
        if self.nrows != self.ncols:
            return False
        t = self.transpose()
        if t.indptr != self.indptr or t.indices != self.indices:
            return False
        scale = max((abs(v) for v in self.data), default=1.0) or 1.0
        return all(abs(a - b) <= tol * scale for a, b in zip(t.data, self.data))

    def upper(self) -> "CSCMatrix":
        """Upper triangle (including the diagonal)."""
        indptr = [0]
        indices: List[int] = []
        data: List[float] = []
        for j in range(self.ncols):
            for p in range(self.indptr[j], self.indptr[j + 1]):
                if self.indices[p] <= j:
                    indices.append(self.indices[p])
                    data.append(self.data[p])
            indptr.append(len(indices))
        return CSCMatrix(self.nrows, self.ncols, indptr, indices, data)

    def __repr__(self) -> str:
        return f"CSCMatrix({self.nrows}x{self.ncols}, nnz={self.nnz})"


def invert_permutation(perm: Sequence[int]) -> List[int]:
    pinv = [-1] * len(perm)
    for k, i in enumerate(perm):
        if not (0 <= i < len(perm)) or pinv[i] != -1:
            raise ValueError("not a permutation")
        pinv[i] = k
    return pinv


def symperm_upper(A: CSCMatrix, pinv: Sequence[int]) -> CSCMatrix:
    """Return the upper triangle of P A P^T, reading only the upper triangle of A.

    ``pinv[old] = new``. This is the routine that turns an ordering into the
    matrix that is actually factorised (``cs_symperm`` in CSparse). Entries
    below the diagonal of A are ignored, so A may be stored full or upper.
    """
    n = A.ncols
    if A.nrows != n or len(pinv) != n:
        raise ValueError("square matrix and matching permutation required")
    w = [0] * n
    Ap, Ai = A.indptr, A.indices
    for j in range(n):
        j2 = pinv[j]
        for p in range(Ap[j], Ap[j + 1]):
            i = Ai[p]
            if i > j:
                continue
            i2 = pinv[i]
            w[max(i2, j2)] += 1
    indptr = [0] * (n + 1)
    for j in range(n):
        indptr[j + 1] = indptr[j] + w[j]
    nxt = indptr[:-1]
    indices = [0] * indptr[n]
    data = [0.0] * indptr[n]
    for j in range(n):
        j2 = pinv[j]
        for p in range(Ap[j], Ap[j + 1]):
            i = Ai[p]
            if i > j:
                continue
            i2 = pinv[i]
            c = max(i2, j2)
            q = nxt[c]
            nxt[c] += 1
            indices[q] = min(i2, j2)
            data[q] = A.data[p]
    # sort rows within each column (columns are short; this keeps the
    # sorted indices invariant every other routine relies on)
    for j in range(n):
        a, b = indptr[j], indptr[j + 1]
        if b - a > 1:
            pairs = sorted(zip(indices[a:b], data[a:b]))
            indices[a:b] = [r for r, _ in pairs]
            data[a:b] = [v for _, v in pairs]
    return CSCMatrix(n, n, indptr, indices, data)


def symmetric_from_upper(U: CSCMatrix) -> CSCMatrix:
    """Expand an upper triangular storage of a symmetric matrix to full storage."""
    trip = []
    for i, j, v in U.triplets():
        if i > j:
            continue
        trip.append((i, j, v))
        if i != j:
            trip.append((j, i, v))
    return CSCMatrix.from_triplets(U.nrows, U.ncols, trip)


def adjacency(A: CSCMatrix) -> List[List[int]]:
    """Graph of a structurally symmetric pattern: neighbours of each vertex,
    diagonal excluded. A is symmetrised (pattern of A + A^T) first, so
    callers may pass full, upper or lower storage."""
    n = A.ncols
    nb: List[set] = [set() for _ in range(n)]
    for i, j, _ in A.triplets():
        if i != j:
            nb[i].add(j)
            nb[j].add(i)
    return [sorted(s) for s in nb]
