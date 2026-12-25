"""High level API: analyse once, factorise, solve, update.

    >>> from sparse_cholesky_lab import analyze, cholesky, problems
    >>> A = problems.laplacian_2d(20, 20)
    >>> F = cholesky(A, ordering="amd")
    >>> x = F.solve([1.0] * A.ncols)

The split between :func:`analyze` (pattern only) and the numeric phase is the
same one production solvers (CHOLMOD, PARDISO, MUMPS) make: a sequence of
matrices with one pattern, such as Newton steps or time steps, pays for the
ordering and the symbolic analysis once.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Union

from .csc import CSCMatrix, adjacency, invert_permutation, symperm_upper
from .numeric import cholesky_up, ldl_up, lsolve, ltsolve, updown
from .ordering import get_ordering
from .symbolic import Symbolic, colcounts, etree, postorder

PermLike = Union[str, Sequence[int]]


def _check_square(A: CSCMatrix) -> None:
    if A.nrows != A.ncols:
        raise ValueError(f"square matrix required, got {A.nrows}x{A.ncols}")


def analyze(A: CSCMatrix, ordering: PermLike = "amd") -> Symbolic:
    """Ordering plus symbolic factorisation of the pattern of A.

    ``ordering`` is a name from :data:`ordering.ORDERINGS` or an explicit
    permutation (``perm[new] = old``). Only the pattern of A is read; both
    triangles may be stored, or just the upper one.
    """
    _check_square(A)
    n = A.ncols
    if isinstance(ordering, str):
        perm = get_ordering(ordering)(adjacency(A))
    else:
        perm = list(ordering)
    pinv = invert_permutation(perm)
    C = symperm_upper(_upper_view(A), pinv)
    parent = etree(C)
    post = postorder(parent)
    counts = colcounts(C, parent, post)
    colptr = [0] * (n + 1)
    for j in range(n):
        colptr[j + 1] = colptr[j] + counts[j]
    return Symbolic(n, perm, pinv, parent, post, counts, colptr)


def _upper_view(A: CSCMatrix) -> CSCMatrix:
    """symperm_upper reads only i <= j; if A was handed in as a lower
    triangle, mirror it so no information is lost."""
    has_upper = any(i < j for i, j, _ in A.triplets())
    has_lower = any(i > j for i, j, _ in A.triplets())
    if has_lower and not has_upper:
        return A.transpose()
    return A


@dataclass
class CholeskyFactor:
    """P A P^T = L L^T with P given by ``symbolic.perm``."""

    L: CSCMatrix
    symbolic: Symbolic

    @property
    def n(self) -> int:
        return self.L.ncols

    def solve(self, b: Sequence[float]) -> List[float]:
        sym = self.symbolic
        if len(b) != self.n:
            raise ValueError("right hand side has the wrong length")
        pb = [b[sym.perm[k]] for k in range(self.n)]
        y = ltsolve(self.L, lsolve(self.L, pb))
        x = [0.0] * self.n
        for k in range(self.n):
            x[sym.perm[k]] = y[k]
        return x

    def logdet(self) -> float:
        """log det(A) = 2 * sum(log L[j, j]); no overflow for huge determinants."""
        Lp, Lx = self.L.indptr, self.L.data
        return 2.0 * sum(math.log(Lx[Lp[j]]) for j in range(self.n))

    def diagonal(self) -> List[float]:
        Lp, Lx = self.L.indptr, self.L.data
        return [Lx[Lp[j]] for j in range(self.n)]

    def update(self, w: dict, sigma: int = 1) -> None:
        """A <- A + sigma * w w^T in place, w given as {original_row: value}.

        The pattern of the permuted w must lie inside column min(Pw) of L
        (for instance any w whose support is a single column's pattern of A
        when that column has already filled in); otherwise a ValueError is
        raised and you should refactorise instead.
        """
        pw = {self.symbolic.pinv[i]: v for i, v in w.items() if v != 0.0}
        updown(self.L, self.symbolic.parent, pw, sigma)

    def downdate(self, w: dict) -> None:
        self.update(w, sigma=-1)


@dataclass
class LDLFactor:
    """P A P^T = L D L^T with unit lower L (diagonal not stored)."""

    L: CSCMatrix
    D: List[float]
    symbolic: Symbolic

    @property
    def n(self) -> int:
        return self.L.ncols

    def solve(self, b: Sequence[float]) -> List[float]:
        sym = self.symbolic
        pb = [b[sym.perm[k]] for k in range(self.n)]
        y = lsolve(self.L, pb, unit=True)
        y = [y[k] / self.D[k] for k in range(self.n)]
        y = ltsolve(self.L, y, unit=True)
        x = [0.0] * self.n
        for k in range(self.n):
            x[sym.perm[k]] = y[k]
        return x

    def inertia(self):
        """(positive, negative, zero) eigenvalue counts by Sylvester's law."""
        pos = sum(1 for d in self.D if d > 0)
        neg = sum(1 for d in self.D if d < 0)
        return pos, neg, self.n - pos - neg


def cholesky(A: CSCMatrix, ordering: PermLike = "amd",
             symbolic: Optional[Symbolic] = None) -> CholeskyFactor:
    """Sparse Cholesky of a symmetric positive definite A.

    Pass ``symbolic`` from a previous :func:`analyze` call to reuse the
    ordering and analysis for a matrix with the same pattern.
    """
    _check_square(A)
    sym = symbolic or analyze(A, ordering)
    C = symperm_upper(_upper_view(A), sym.pinv)
    L = cholesky_up(C, sym.parent, sym.colptr)
    return CholeskyFactor(L, sym)


def ldl(A: CSCMatrix, ordering: PermLike = "amd",
        symbolic: Optional[Symbolic] = None) -> LDLFactor:
    """Sparse LDL^T of a symmetric matrix with nonsingular leading minors
    (after ordering). Quasi definite matrices qualify under every ordering."""
    _check_square(A)
    sym = symbolic or analyze(A, ordering)
    C = symperm_upper(_upper_view(A), sym.pinv)
    L, D = ldl_up(C, sym.parent, sym.counts)
    return LDLFactor(L, D, sym)


def residual_norm(A: CSCMatrix, x: Sequence[float], b: Sequence[float]) -> float:
    """Relative residual ||A x - b||_inf / (||A||_inf ||x||_inf + ||b||_inf)."""
    r = A.matvec(list(x))
    rn = max((abs(ri - bi) for ri, bi in zip(r, b)), default=0.0)
    row_sums = [0.0] * A.nrows
    for i, _, v in A.triplets():
        row_sums[i] += abs(v)
    an = max(row_sums, default=0.0)
    xn = max((abs(v) for v in x), default=0.0)
    bn = max((abs(v) for v in b), default=0.0)
    denom = an * xn + bn
    return rn / denom if denom else rn
