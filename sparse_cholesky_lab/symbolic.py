"""Symbolic analysis: elimination tree, postorder, row patterns, column counts.

All routines take the *upper triangle* of a symmetric matrix in CSC form
(column j holds the rows i <= j). That matches how the matrix is consumed by
an up looking factorisation: row k of L is decided by column k of triu(A).

The key facts used throughout (Liu 1990; Davis 2006, ch. 4):

* parent[j] = min{ i > j : L[i, j] != 0 } defines the elimination tree.
* The pattern of row k of L is the union of the tree paths from every
  i in pattern(A[0:k, k]) up to (but excluding) k: the *row subtree* of k.
* Hence column counts can be computed without forming L, in nearly O(|A|)
  time, by counting how many row subtrees each node belongs to
  (Gilbert, Ng and Peyton 1994).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

from .csc import CSCMatrix


def etree(U: CSCMatrix) -> List[int]:
    """Elimination tree of a symmetric matrix given by its upper triangle.

    Liu's algorithm with path compression through an ``ancestor`` array, so
    the running time is O(|A| log n) in the worst case and close to linear in
    practice. parent[j] == -1 marks a root.
    """
    n = U.ncols
    parent = [-1] * n
    ancestor = [-1] * n
    Up, Ui = U.indptr, U.indices
    for k in range(n):
        for p in range(Up[k], Up[k + 1]):
            i = Ui[p]
            # climb from i towards the root of its current subtree, pointing
            # every visited node's ancestor at k (path compression)
            while i != -1 and i < k:
                inext = ancestor[i]
                ancestor[i] = k
                if inext == -1:
                    parent[i] = k
                i = inext
    return parent


def postorder(parent: Sequence[int]) -> List[int]:
    """Depth first postorder of a forest, children visited in increasing order.

    Iterative so that long chains (paths of length n are common: a tridiagonal
    matrix has a path as its etree) cannot overflow Python's recursion limit.
    """
    n = len(parent)
    head = [-1] * n
    nxt = [-1] * n
    for j in range(n - 1, -1, -1):
        pj = parent[j]
        if pj != -1:
            nxt[j] = head[pj]
            head[pj] = j
    post: List[int] = []
    for root in range(n):
        if parent[root] != -1:
            continue
        stack = [root]
        while stack:
            p = stack[-1]
            child = head[p]
            if child == -1:
                stack.pop()
                post.append(p)
            else:
                head[p] = nxt[child]
                stack.append(child)
    return post


def ereach(U: CSCMatrix, k: int, parent: Sequence[int], flag: List[int]) -> List[int]:
    """Pattern of row k of L, excluding the diagonal, sorted ascending.

    ``flag`` is a work array of length n; entries equal to k mark nodes seen
    while computing this row. Callers reuse it across k so no clearing is
    needed. Ascending order is a valid topological order for the triangular
    solve because every node's ancestors in the etree have larger indices.
    """
    out: List[int] = []
    flag[k] = k
    for p in range(U.indptr[k], U.indptr[k + 1]):
        i = U.indices[p]
        if i > k:
            continue
        while flag[i] != k:
            out.append(i)
            flag[i] = k
            i = parent[i]
    out.sort()
    return out


def colcounts_naive(U: CSCMatrix, parent: Sequence[int]) -> List[int]:
    """Column counts of L (diagonal included) by walking every row subtree.

    O(|L|) time. Used as an oracle for :func:`colcounts`.
    """
    n = U.ncols
    counts = [1] * n
    flag = [-1] * n
    for k in range(n):
        for i in ereach(U, k, parent, flag):
            counts[i] += 1
    return counts


def _leaf(i, j, first, maxfirst, prevleaf, ancestor):
    """Decide whether j is a leaf of the row subtree of i (cs_leaf).

    Returns (q, jleaf): jleaf is 0 when j is not a leaf, 1 for the first leaf,
    2 for a subsequent leaf, in which case q is the least common ancestor of
    j and the previous leaf.
    """
    if i <= j or first[j] <= maxfirst[i]:
        return -1, 0
    maxfirst[i] = first[j]
    jprev = prevleaf[i]
    prevleaf[i] = j
    if jprev == -1:
        return i, 1
    q = jprev
    while q != ancestor[q]:
        q = ancestor[q]
    s = jprev
    while s != q:  # path compression of the disjoint set forest
        sparent = ancestor[s]
        ancestor[s] = q
        s = sparent
    return q, 2


def colcounts(U: CSCMatrix, parent: Sequence[int], post: Sequence[int]) -> List[int]:
    """Column counts of L in O(|A| alpha(|A|, n)) time (Gilbert, Ng, Peyton).

    Each node j starts with a "delta" of 1 if it is a leaf of the etree. For
    every row subtree that j is a leaf of, delta[j] gains 1, and the least
    common ancestor with the previous leaf of that row subtree loses 1
    (it would otherwise be counted twice). Summing deltas up the tree yields
    the exact count of every column, diagonal included.
    """
    n = U.ncols
    UT = U.transpose()  # column j of UT = row j of triu(A): the i > j with A[j, i] != 0
    ancestor = list(range(n))
    maxfirst = [-1] * n
    prevleaf = [-1] * n
    first = [-1] * n
    delta = [0] * n
    for k in range(n):
        j = post[k]
        delta[j] = 1 if first[j] == -1 else 0
        while j != -1 and first[j] == -1:
            first[j] = k
            j = parent[j]
    for k in range(n):
        j = post[k]
        if parent[j] != -1:
            delta[parent[j]] -= 1
        for p in range(UT.indptr[j], UT.indptr[j + 1]):
            i = UT.indices[p]
            q, jleaf = _leaf(i, j, first, maxfirst, prevleaf, ancestor)
            if jleaf >= 1:
                delta[j] += 1
            if jleaf == 2:
                delta[q] -= 1
        if parent[j] != -1:
            ancestor[j] = parent[j]
    counts = delta
    for j in range(n):  # parent > child, so a forward sweep accumulates bottom up
        if parent[j] != -1:
            counts[parent[j]] += counts[j]
    return counts


def fundamental_supernodes(parent: Sequence[int], counts: Sequence[int]) -> List[int]:
    """Boundaries of fundamental supernodes: [s0=0, s1, ..., n].

    Column j+1 joins j's supernode when j+1 is j's parent, j is j+1's only
    child, and the columns nest exactly (count[j] == count[j+1] + 1). Such
    columns share a dense lower trapezoid and could be factorised with dense
    kernels; we only report them, as a measure of how block friendly an
    ordering is.
    """
    n = len(parent)
    nchild = [0] * n
    for j in range(n):
        if parent[j] != -1:
            nchild[parent[j]] += 1
    bounds = [0]
    for j in range(1, n):
        if not (parent[j - 1] == j and nchild[j] == 1 and counts[j - 1] == counts[j] + 1):
            bounds.append(j)
    if n:
        bounds.append(n)
    return bounds


@dataclass
class Symbolic:
    """Everything the numeric phase needs, computed from the pattern alone."""

    n: int
    perm: List[int]          # perm[new] = old
    pinv: List[int]          # pinv[old] = new
    parent: List[int]        # elimination tree of P A P^T
    post: List[int]          # postorder of that tree
    counts: List[int]        # column counts of L, diagonal included
    colptr: List[int]        # cumulative counts: column pointers of L

    @property
    def lnz(self) -> int:
        """Number of nonzeros in L, diagonal included."""
        return self.colptr[-1]

    @property
    def flops(self) -> int:
        """Floating point work of the factorisation: sum of count^2."""
        return sum(c * c for c in self.counts)

    @property
    def tree_height(self) -> int:
        """Height of the etree: a proxy for available parallelism (shorter is better)."""
        depth = [0] * self.n
        for j in range(self.n - 1, -1, -1):
            if self.parent[j] != -1:
                depth[j] = depth[self.parent[j]] + 1
        return (max(depth) + 1) if self.n else 0

    def supernodes(self) -> List[int]:
        return fundamental_supernodes(self.parent, self.counts)
