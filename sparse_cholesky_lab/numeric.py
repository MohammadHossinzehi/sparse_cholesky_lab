"""Numeric kernels: up looking Cholesky and LDL^T, triangular solves, updates.

The factorisations are *up looking*: row k of L is computed by one sparse
triangular solve with the already finished leading block,

    L[0:k, 0:k] * l_k = A[0:k, k],      L[k, k] = sqrt(A[k, k] - l_k . l_k)

and the nonzero pattern of l_k is exactly the row subtree from
:func:`symbolic.ereach`. Because the column counts are known in advance,
L is allocated once and filled in place, with no reallocation or sorting.
"""

from __future__ import annotations

import math
from typing import List, Sequence, Tuple

from .csc import CSCMatrix
from .symbolic import ereach


class NotPositiveDefinite(ValueError):
    """Raised when a pivot is not positive; ``column`` is where it failed."""

    def __init__(self, column: int, pivot: float):
        super().__init__(f"matrix is not positive definite (pivot {pivot!r} at column {column})")
        self.column = column
        self.pivot = pivot


class ZeroPivot(ValueError):
    def __init__(self, column: int):
        super().__init__(f"zero pivot in LDL^T at column {column}")
        self.column = column


def cholesky_up(C: CSCMatrix, parent: Sequence[int], colptr: Sequence[int]) -> CSCMatrix:
    """Numeric Cholesky of the upper triangular C = triu(P A P^T).

    ``colptr`` are column pointers from the symbolic phase. The diagonal of
    each column is stored first and the remaining rows follow in increasing
    order, so the result is a valid sorted CSC matrix.
    """
    n = C.ncols
    lnz = colptr[n]
    Li = [0] * lnz
    Lx = [0.0] * lnz
    nxt = list(colptr[:n])  # next free slot in each column
    x = [0.0] * n           # dense work vector, kept all zero between rows
    flag = [-1] * n
    Cp, Ci, Cx = C.indptr, C.indices, C.data
    for k in range(n):
        pattern = ereach(C, k, parent, flag)
        for p in range(Cp[k], Cp[k + 1]):
            if Ci[p] <= k:
                x[Ci[p]] = Cx[p]
        d = x[k]
        x[k] = 0.0
        for i in pattern:  # ascending == topological for the etree
            lki = x[i] / Lx[colptr[i]]
            x[i] = 0.0
            for p in range(colptr[i] + 1, nxt[i]):
                x[Li[p]] -= Lx[p] * lki
            d -= lki * lki
            q = nxt[i]
            nxt[i] += 1
            Li[q] = k
            Lx[q] = lki
        if not d > 0.0:  # also catches NaN
            raise NotPositiveDefinite(k, d)
        q = nxt[k]
        nxt[k] += 1
        Li[q] = k
        Lx[q] = math.sqrt(d)
    return CSCMatrix(n, n, list(colptr), Li, Lx)


def ldl_up(C: CSCMatrix, parent: Sequence[int], counts: Sequence[int]) -> Tuple[CSCMatrix, List[float]]:
    """Numeric LDL^T (unit lower L without its diagonal, and D) of C = triu(PAP^T).

    No square roots, and it succeeds for any matrix whose leading principal
    minors are nonzero, e.g. symmetric quasi definite KKT systems. The
    algorithm is Davis' LDL package expressed with the shared ereach.
    """
    n = C.ncols
    lp = [0] * (n + 1)
    for j in range(n):
        lp[j + 1] = lp[j] + counts[j] - 1  # diagonal is not stored
    Li = [0] * lp[n]
    Lx = [0.0] * lp[n]
    nxt = lp[:n]
    D = [0.0] * n
    y = [0.0] * n
    flag = [-1] * n
    Cp, Ci, Cx = C.indptr, C.indices, C.data
    for k in range(n):
        pattern = ereach(C, k, parent, flag)
        for p in range(Cp[k], Cp[k + 1]):
            if Ci[p] <= k:
                y[Ci[p]] = Cx[p]
        D[k] = y[k]
        y[k] = 0.0
        for i in pattern:
            yi = y[i]
            y[i] = 0.0
            for p in range(lp[i], nxt[i]):
                y[Li[p]] -= Lx[p] * yi
            lki = yi / D[i]
            D[k] -= lki * yi
            q = nxt[i]
            nxt[i] += 1
            Li[q] = k
            Lx[q] = lki
        if D[k] == 0.0:
            raise ZeroPivot(k)
    return CSCMatrix(n, n, lp, Li, Lx), D


# --------------------------------------------------------------------------
# triangular solves (column oriented, in place on a dense vector)
# --------------------------------------------------------------------------

def lsolve(L: CSCMatrix, b: List[float], unit: bool = False) -> List[float]:
    """Solve L x = b, L lower triangular with the diagonal first in each column
    (or absent when ``unit``)."""
    x = list(b)
    Lp, Li, Lx = L.indptr, L.indices, L.data
    for j in range(L.ncols):
        a = Lp[j]
        if not unit:
            x[j] /= Lx[a]
            a += 1
        xj = x[j]
        if xj != 0.0:
            for p in range(a, Lp[j + 1]):
                x[Li[p]] -= Lx[p] * xj
    return x


def ltsolve(L: CSCMatrix, b: List[float], unit: bool = False) -> List[float]:
    """Solve L^T x = b using the columns of L as rows of L^T."""
    x = list(b)
    Lp, Li, Lx = L.indptr, L.indices, L.data
    for j in range(L.ncols - 1, -1, -1):
        a = Lp[j]
        s = x[j]
        start = a if unit else a + 1
        for p in range(start, Lp[j + 1]):
            s -= Lx[p] * x[Li[p]]
        x[j] = s if unit else s / Lx[a]
    return x


def reach(L: CSCMatrix, b_pattern: Sequence[int]) -> List[int]:
    """Nonzero pattern of x in L x = b for a sparse b, topologically ordered.

    Gilbert Peierls: x_j != 0 iff j is reachable from pattern(b) in the
    directed graph with edges j -> i for every L[i, j] != 0. A depth first
    search gives the nodes in reverse topological order; reversing it yields
    an order in which every x_j is final before it is used.
    """
    n = L.ncols
    marked = [False] * n
    out: List[int] = []
    Lp, Li = L.indptr, L.indices
    for s in b_pattern:
        if marked[s]:
            continue
        marked[s] = True
        stack = [(s, Lp[s])]
        while stack:
            j, p = stack[-1]
            end = Lp[j + 1]
            while p < end and (Li[p] == j or marked[Li[p]]):
                p += 1
            if p < end:
                i = Li[p]
                stack[-1] = (j, p + 1)
                marked[i] = True
                stack.append((i, Lp[i]))
            else:
                stack.pop()
                out.append(j)
    out.reverse()
    return out


def sparse_lsolve(L: CSCMatrix, b: dict) -> dict:
    """Solve L x = b where b is a {row: value} dict; work is O(flops), not O(n)."""
    pattern = reach(L, sorted(b))
    x = {j: 0.0 for j in pattern}
    x.update(b)
    Lp, Li, Lx = L.indptr, L.indices, L.data
    for j in pattern:
        a = Lp[j]
        xj = x[j] / Lx[a]
        x[j] = xj
        for p in range(a + 1, Lp[j + 1]):
            x[Li[p]] -= Lx[p] * xj
    return x


# --------------------------------------------------------------------------
# rank one update / downdate
# -------------------------------------------------------------------------

def updown(L: CSCMatrix, parent: Sequence[int], w: dict, sigma: int) -> None:
    """Overwrite L with the factor of L L^T + sigma * w w^T, sigma = +1 or -1.

    ``w`` is a {row: value} dict in the factor's (permuted) index space whose
    pattern must be contained in the pattern of column min(w) of L; then the
    pattern of L does not change and only the etree path from min(w) is
    touched (Davis and Hager 1999, as in CSparse's cs_updown). O(work on
    that path) instead of a refactorisation.
    """
    if sigma not in (1, -1):
        raise ValueError("sigma must be +1 or -1")
    if not w:
        return
    f = min(w)
    Lp, Li, Lx = L.indptr, L.indices, L.data
    allowed = set(Li[Lp[f]:Lp[f + 1]])
    if not set(w) <= allowed:
        raise ValueError("pattern of w must lie inside the pattern of L[:, min(w)]")
    work: dict = {}
    j = f
    while j != -1:
        work[j] = 0.0
        j = parent[j]
    for i, v in w.items():
        work[i] = float(v)
    beta = 1.0
    j = f
    while j != -1:
        p = Lp[j]
        alpha = work[j] / Lx[p]
        beta2 = beta * beta + sigma * alpha * alpha
        if beta2 <= 0.0:
            raise NotPositiveDefinite(j, beta2)
        beta2 = math.sqrt(beta2)
        delta = beta / beta2 if sigma > 0 else beta2 / beta
        gamma = sigma * alpha / (beta2 * beta)
        Lx[p] = delta * Lx[p] + (gamma * work[j] if sigma > 0 else 0.0)
        beta = beta2
        for p in range(Lp[j] + 1, Lp[j + 1]):
            r = Li[p]
            w1 = work.get(r, 0.0)
            w2 = w1 - alpha * Lx[p]
            work[r] = w2
            Lx[p] = delta * Lx[p] + gamma * (w1 if sigma > 0 else w2)
        j = parent[j]
