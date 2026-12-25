import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from sparse_cholesky_lab import CSCMatrix, analyze, problems  # noqa: E402
from sparse_cholesky_lab.csc import adjacency  # noqa: E402
from sparse_cholesky_lab.ordering import (ORDERINGS, amd, bandwidth, level_separator,  # noqa: E402
                                          nested_dissection, pseudo_peripheral_node, rcm)


def is_perm(p, n):
    return sorted(p) == list(range(n))


def disconnected():
    """Three components plus isolated vertices: orderings must cover them all."""
    trip = [(i, i, 4.0) for i in range(30)]
    for a, b in [(0, 1), (1, 2), (2, 0), (5, 6), (6, 7), (7, 8), (8, 9), (20, 21)]:
        trip += [(a, b, -1.0), (b, a, -1.0)]
    return CSCMatrix.from_triplets(30, 30, trip)


class TestValidity(unittest.TestCase):
    def test_every_ordering_is_a_permutation(self):
        mats = [problems.laplacian_2d(9, 7), problems.laplacian_3d(4, 4, 4),
                problems.random_spd(80, 0.05, seed=1), problems.arrowhead(25),
                disconnected(), CSCMatrix.identity(1), CSCMatrix.identity(5)]
        for A in mats:
            adj = adjacency(A)
            for name, fn in ORDERINGS.items():
                self.assertTrue(is_perm(fn(adj), A.ncols), f"{name} on n={A.ncols}")

    def test_empty_graph(self):
        for fn in ORDERINGS.values():
            self.assertEqual(fn([]), [])


class TestQuality(unittest.TestCase):
    def lnz(self, A, ordering):
        return analyze(A, ordering).lnz

    def test_amd_and_nd_beat_natural_on_grids(self):
        A = problems.laplacian_2d(24, 24)
        nat = self.lnz(A, "natural")
        self.assertLess(self.lnz(A, "amd"), 0.55 * nat)
        self.assertLess(self.lnz(A, "nd"), 0.70 * nat)
        self.assertLess(self.lnz(A, "rcm"), nat)

    def test_amd_on_3d_grid(self):
        A = problems.laplacian_3d(7, 7, 7)
        self.assertLess(self.lnz(A, "amd"), 0.6 * self.lnz(A, "natural"))

    def test_arrowhead_has_zero_fill_with_minimum_degree(self):
        A = problems.arrowhead(40)
        tril = (A.nnz + 40) // 2
        self.assertEqual(self.lnz(A, "amd"), tril)
        self.assertEqual(self.lnz(A, "natural"), 40 * 41 // 2)

    def test_amd_finds_perfect_elimination_order_on_a_tree(self):
        # trees are chordal: minimum degree eliminates leaves first, no fill
        n = 63
        trip = [(i, i, 3.0) for i in range(n)]
        for c in range(1, n):
            p = (c - 1) // 2
            trip += [(c, p, -1.0), (p, c, -1.0)]
        A = CSCMatrix.from_triplets(n, n, trip)
        self.assertEqual(self.lnz(A, "amd"), (A.nnz + n) // 2)

    def test_rcm_reduces_bandwidth_of_scrambled_grid(self):
        A = problems.laplacian_2d(15, 15)
        adj = adjacency(A)
        # scramble labels so natural order is bad
        scramble = [(7 * i) % 225 for i in range(225)]
        inv = [0] * 225
        for k, v in enumerate(scramble):
            inv[v] = k
        sadj = [sorted(inv[w] for w in adj[scramble[k]]) for k in range(225)]
        self.assertLessEqual(bandwidth(sadj, rcm(sadj)), 16)
        self.assertGreater(bandwidth(sadj, list(range(225))), 100)

    def test_supervariables_on_dense_block(self):
        # a dense block is one supervariable: AMD must still emit every index
        A = CSCMatrix.from_dense([[1.0] * 12 for _ in range(12)])
        self.assertTrue(is_perm(amd(adjacency(A)), 12))

    def test_non_aggressive_variant(self):
        A = problems.laplacian_2d(12, 12)
        p = amd(adjacency(A), aggressive=False)
        self.assertTrue(is_perm(p, 144))
        self.assertLess(analyze(A, p).lnz, 0.6 * analyze(A, "natural").lnz)


class TestSeparators(unittest.TestCase):
    def test_pseudo_peripheral_node_of_a_path_is_an_end(self):
        n = 20
        adj = [[j for j in (i - 1, i + 1) if 0 <= j < n] for i in range(n)]
        self.assertIn(pseudo_peripheral_node(adj, 10), (0, n - 1))

    def test_level_separator_disconnects_grid(self):
        A = problems.laplacian_2d(10, 10)
        adj = adjacency(A)
        nodes = set(range(100))
        sep = set(level_separator(adj, nodes))
        self.assertTrue(sep)
        rest = nodes - sep
        # BFS from one vertex of rest must not reach everything in rest
        start = min(rest)
        seen, stack = {start}, [start]
        while stack:
            u = stack.pop()
            for v in adj[u]:
                if v in rest and v not in seen:
                    seen.add(v)
                    stack.append(v)
        self.assertLess(len(seen), len(rest))

    def test_nd_puts_a_separator_last(self):
        A = problems.laplacian_2d(16, 16)
        adj = adjacency(A)
        p = nested_dissection(adj, leaf_size=16)
        tail = set(p[-16:])  # the top separator of a 16x16 grid is ~16 nodes
        rest = set(range(256)) - tail
        start = min(rest)
        seen, stack = {start}, [start]
        while stack:
            u = stack.pop()
            for v in adj[u]:
                if v in rest and v not in seen:
                    seen.add(v)
                    stack.append(v)
        self.assertLess(len(seen), len(rest))


if __name__ == "__main__":
    unittest.main()
