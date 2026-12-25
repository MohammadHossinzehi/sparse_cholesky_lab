"""Fill reducing orderings for symmetric sparse matrices.

Every function takes the adjacency lists of the matrix graph (diagonal
excluded, see :func:`csc.adjacency`) and returns ``perm`` with
``perm[new] = old``. Four orderings are provided:

* ``natural``          the identity, the baseline everything is measured against
* ``rcm``              reverse Cuthill McKee with George Liu pseudo peripheral
                       starting nodes: minimises bandwidth / profile
* ``amd``              approximate minimum degree on a quotient graph with
                       element absorption, aggressive absorption, supervariable
                       detection and the AMD external degree bound
                       (Amestoy, Davis and Duff 1996)
* ``nested_dissection`` recursive level structure separators (George 1973):
                       separator last, then recurse on both halves; leaves
                       are finished with AMD
"""

from __future__ import annotations

import heapq
from collections import deque
from typing import Dict, List, Optional, Sequence, Set


def natural(adj: Sequence[Sequence[int]]) -> List[int]:
    return list(range(len(adj)))


# --------------------------------------------------------------------------
# breadth first machinery shared by RCM and nested dissection
# --------------------------------------------------------------------------

def _levels(adj, start: int, allowed: Optional[Set[int]] = None) -> List[List[int]]:
    """Rooted level structure of the component containing ``start``."""
    seen = {start}
    levels = [[start]]
    while True:
        nxt = []
        for u in levels[-1]:
            for v in adj[u]:
                if v not in seen and (allowed is None or v in allowed):
                    seen.add(v)
                    nxt.append(v)
        if not nxt:
            return levels
        levels.append(nxt)


def pseudo_peripheral_node(adj, start: int, allowed: Optional[Set[int]] = None) -> int:
    """George Liu: repeat BFS from a min degree node of the last level until
    the eccentricity stops growing. Returns a node of (near) maximal
    eccentricity, which gives long, thin level structures."""
    def deg(v):
        if allowed is None:
            return len(adj[v])
        return sum(1 for w in adj[v] if w in allowed)

    node = start
    levels = _levels(adj, node, allowed)
    while True:
        cand = min(levels[-1], key=lambda v: (deg(v), v))
        lv = _levels(adj, cand, allowed)
        if len(lv) <= len(levels):
            return node
        node, levels = cand, lv


def rcm(adj: Sequence[Sequence[int]]) -> List[int]:
    """Reverse Cuthill McKee ordering, one component at a time."""
    n = len(adj)
    deg = [len(a) for a in adj]
    seen = [False] * n
    order: List[int] = []
    for s in sorted(range(n), key=lambda v: (deg[v], v)):
        if seen[s]:
            continue
        root = pseudo_peripheral_node(adj, s)
        seen[root] = True
        q = deque([root])
        while q:
            u = q.popleft()
            order.append(u)
            for v in sorted((w for w in adj[u] if not seen[w]), key=lambda w: (deg[w], w)):
                seen[v] = True
                q.append(v)
    order.reverse()
    return order


def bandwidth(adj: Sequence[Sequence[int]], perm: Sequence[int]) -> int:
    pinv = [0] * len(perm)
    for k, v in enumerate(perm):
        pinv[v] = k
    return max((abs(pinv[u] - pinv[v]) for u in range(len(adj)) for v in adj[u]), default=0)


# --------------------------------------------------------------------------
# approximate minimum degree
# --------------------------------------------------------------------------

def amd(adj: Sequence[Sequence[int]], aggressive: bool = True) -> List[int]:
    """Approximate minimum degree ordering on a quotient graph.

    The elimination graph is never formed. Instead each eliminated pivot p
    becomes an *element* whose variable list Le is the clique p's
    elimination would create. A variable i keeps two lists: A[i], its
    remaining original neighbours, and E[i], the elements it touches. Then

        Lp  = (A[p] union  the Le of every e in E[p])  minus p

    and every e in E[p] is absorbed into p (its clique is a subset of Lp).

    Degrees are not recomputed exactly; AMD's bound is used instead:

        d(i) <= min( n_left - |i|,
                     d_old(i) + |Lp minus i|,
                     |A[i] minus i| + |Lp minus i| + sum_{e in E[i], e != p} |Le minus Lp| )

    where |Le minus Lp| comes from a single scan over the elements adjacent
    to Lp. Variables of Lp whose (A, E) lists coincide are indistinguishable
    and are merged into one weighted supervariable, so whole groups are
    eliminated at once (mass elimination). With ``aggressive`` set, an
    element with |Le minus Lp| == 0 is absorbed into p early.
    """
    n = len(adj)
    A: List[Set[int]] = [set(a) for a in adj]
    for i in range(n):
        A[i].discard(i)
    E: List[Set[int]] = [set() for _ in range(n)]
    L: Dict[int, Set[int]] = {}          # element -> variables
    nv = [1] * n                          # supervariable weights; 0 = merged away
    merged: List[List[int]] = [[] for _ in range(n)]
    is_elem = [False] * n
    degree = [len(A[i]) for i in range(n)]
    heap = [(degree[i], i) for i in range(n)]
    heapq.heapify(heap)
    order: List[int] = []
    n_left = n

    def wsize(s):
        return sum(nv[v] for v in s)

    while heap:
        d, p = heapq.heappop(heap)
        if is_elem[p] or nv[p] == 0 or d != degree[p]:
            continue  # stale heap entry
        # ---- form Lp and absorb the elements p touches --------------------
        Lp: Set[int] = set(v for v in A[p] if nv[v] > 0 and not is_elem[v])
        for e in E[p]:
            Lp |= L.pop(e)
        Lp.discard(p)
        Lp = {v for v in Lp if nv[v] > 0 and not is_elem[v]}
        absorbed = E[p]
        is_elem[p] = True
        n_left -= nv[p]
        stack = [p]
        while stack:  # emit p and every supervariable merged into it
            v = stack.pop()
            order.append(v)
            stack.extend(reversed(merged[v]))
        A[p] = set()
        E[p] = set()
        L[p] = Lp
        # ---- prune: element p now represents the clique on Lp -------------
        for i in Lp:
            E[i] -= absorbed
            E[i].add(p)
            A[i] -= Lp
            A[i].discard(p)
            A[i] = {v for v in A[i] if nv[v] > 0 and not is_elem[v]}
        # ---- |Le minus Lp| for every element e adjacent to Lp ---------------
        w: Dict[int, int] = {}
        for i in Lp:
            for e in E[i]:
                if e == p:
                    continue
                if e not in w:
                    w[e] = wsize(L[e])
                w[e] -= nv[i]
        if aggressive:
            for e, we in list(w.items()):
                if we == 0 and e in L:
                    for i in L.pop(e):
                        E[i].discard(e)
                    del w[e]
        # ---- supervariable detection: hash (A, E) of each variable in Lp ----
        buckets: Dict[tuple, List[int]] = {}
        for i in sorted(Lp):
            key = (frozenset(A[i]), frozenset(E[i]))
            buckets.setdefault(key, []).append(i)
        for group in buckets.values():
            if len(group) < 2:
                continue
            head = group[0]
            for j in group[1:]:
                nv[head] += nv[j]
                nv[j] = 0
                merged[head].append(j)
                for e in E[j]:
                    if e in L:
                        L[e].discard(j)
                for v in A[j]:
                    A[v].discard(j)
                A[j] = set()
                E[j] = set()
                Lp.discard(j)
        # ---- approximate external degree update -----------------------------
        lp_w = wsize(Lp)
        for i in Lp:
            ext = lp_w - nv[i]
            bound = wsize(A[i]) + ext
            for e in E[i]:
                if e != p:
                    bound += w.get(e, wsize(L[e]) if e in L else 0)
            dnew = min(n_left - nv[i], degree[i] + ext, bound)
            dnew = max(dnew, 0)
            degree[i] = dnew
            heapq.heappush(heap, (dnew, i))
    if len(order) != n:  # pragma: no cover - guards a logic error
        raise RuntimeError("AMD produced an incomplete ordering")
    return order


# --------------------------------------------------------------------------
# nested dissection
# --------------------------------------------------------------------------

def _components(adj, nodes: Set[int]) -> List[List[int]]:
    seen: Set[int] = set()
    comps = []
    for s in sorted(nodes):
        if s in seen:
            continue
        comp = [s]
        seen.add(s)
        k = 0
        while k < len(comp):
            u = comp[k]
            k += 1
            for v in adj[u]:
                if v in nodes and v not in seen:
                    seen.add(v)
                    comp.append(v)
        comps.append(comp)
    return comps


def level_separator(adj, nodes: Set[int]) -> List[int]:
    """Middle level of a long BFS level structure: a vertex separator."""
    start = min(nodes)
    root = pseudo_peripheral_node(adj, start, nodes)
    levels = _levels(adj, root, nodes)
    if len(levels) < 3:
        return []
    # choose the level that best balances the two sides
    total = sum(len(l) for l in levels)
    best, best_cost = 1, None
    below = len(levels[0])
    for k in range(1, len(levels) - 1):
        above = total - below - len(levels[k])
        cost = abs(above - below) + 2 * len(levels[k])
        if best_cost is None or cost < best_cost:
            best, best_cost = k, cost
        below += len(levels[k])
    return levels[best]


def nested_dissection(adj: Sequence[Sequence[int]], leaf_size: int = 64) -> List[int]:
    n = len(adj)
    order: List[int] = []

    def finish_leaf(nodes):
        loc = sorted(nodes)
        index = {v: k for k, v in enumerate(loc)}
        sub = [[index[w] for w in adj[v] if w in index] for v in loc]
        order.extend(loc[k] for k in amd(sub))

    # explicit stack of tasks so deep recursions cannot hit Python's limit;
    # a task is either ('cut', nodes) or ('emit', separator)
    tasks = [("cut", set(range(n)))]
    while tasks:
        kind, payload = tasks.pop()
        if kind == "emit":
            order.extend(payload)
            continue
        nodes = payload
        if not nodes:
            continue
        comps = _components(adj, nodes)
        if len(comps) > 1:
            for c in reversed(comps):
                tasks.append(("cut", set(c)))
            continue
        if len(nodes) <= leaf_size:
            finish_leaf(nodes)
            continue
        sep = level_separator(adj, nodes)
        if not sep:
            finish_leaf(nodes)
            continue
        rest = nodes - set(sep)
        # order: everything not in the separator first, separator last
        tasks.append(("emit", sorted(sep)))
        tasks.append(("cut", rest))
    return order


ORDERINGS = {
    "natural": natural,
    "rcm": rcm,
    "amd": amd,
    "nd": nested_dissection,
}


def get_ordering(name: str):
    try:
        return ORDERINGS[name]
    except KeyError:
        raise ValueError(f"unknown ordering {name!r}; choose from {sorted(ORDERINGS)}") from None
