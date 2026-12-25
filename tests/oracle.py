"""Dense reference implementations. Slow, obvious, independent of the package's
sparse code paths, and therefore usable as an oracle."""

import math


def dense_cholesky(M):
    n = len(M)
    L = [[0.0] * n for _ in range(n)]
    for j in range(n):
        s = M[j][j] - sum(L[j][k] ** 2 for k in range(j))
        if s <= 0:
            raise ValueError("not SPD")
        L[j][j] = math.sqrt(s)
        for i in range(j + 1, n):
            L[i][j] = (M[i][j] - sum(L[i][k] * L[j][k] for k in range(j))) / L[j][j]
    return L


def symbolic_pattern(M):
    """Structural pattern of L by graph elimination on a boolean matrix.

    Eliminating vertex j connects all of its higher numbered neighbours.
    No numerical cancellation can hide an entry, unlike reading the pattern
    off a numeric factor.
    """
    n = len(M)
    S = [[M[i][j] != 0 or i == j for j in range(n)] for i in range(n)]
    for j in range(n):
        nb = [i for i in range(j + 1, n) if S[i][j]]
        for a in nb:
            for b in nb:
                S[a][b] = True
    return [[S[i][j] if i >= j else False for j in range(n)] for i in range(n)]


def etree_from_pattern(P):
    n = len(P)
    parent = []
    for j in range(n):
        below = [i for i in range(j + 1, n) if P[i][j]]
        parent.append(min(below) if below else -1)
    return parent


def colcounts_from_pattern(P):
    n = len(P)
    return [sum(1 for i in range(n) if P[i][j]) for j in range(n)]


def permute(M, perm):
    n = len(M)
    return [[M[perm[i]][perm[j]] for j in range(n)] for i in range(n)]


def matmul_llt(L):
    n = len(L)
    return [[sum(L[i][k] * L[j][k] for k in range(n)) for j in range(n)] for i in range(n)]


def max_abs_diff(X, Y):
    return max(abs(a - b) for rx, ry in zip(X, Y) for a, b in zip(rx, ry))


def dense_solve(M, b):
    """Gaussian elimination with partial pivoting."""
    n = len(M)
    A = [row[:] + [b[i]] for i, row in enumerate(M)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(A[r][c]))
        A[c], A[p] = A[p], A[c]
        for r in range(c + 1, n):
            f = A[r][c] / A[c][c]
            for k in range(c, n + 1):
                A[r][k] -= f * A[c][k]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        x[r] = (A[r][n] - sum(A[r][k] * x[k] for k in range(r + 1, n))) / A[r][r]
    return x


def dense_det_sign_logabs(M):
    n = len(M)
    A = [row[:] for row in M]
    sign, logabs = 1.0, 0.0
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(A[r][c]))
        if A[p][c] == 0:
            return 0.0, float("-inf")
        if p != c:
            A[c], A[p] = A[p], A[c]
            sign = -sign
        if A[c][c] < 0:
            sign = -sign
        logabs += math.log(abs(A[c][c]))
        for r in range(c + 1, n):
            f = A[r][c] / A[c][c]
            for k in range(c, n):
                A[r][k] -= f * A[c][k]
    return sign, logabs
