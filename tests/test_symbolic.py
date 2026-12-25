import os
import random
import sys
import unittest

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import oracle  # noqa: E402
from sparse_cholesky_lab import CSCMatrix, invert_permutation, problems, symperm_upper  # noqa: E402
from sparse_cholesky_lab.csc import adjacency, symmetric_from_upper  # noqa: E402
from sparse_cholesky_lab.symbolic import (colcounts, colcounts_naive, ereach, etree,  # noqa: E402
                                          fundamental_supernodes, postorder)


def corpus():
    yield "grid 6x5", problems.laplacian_2d(6, 5)
    yield "grid3d 3", problems.laplacian_3d(3, 3, 3)
    yield "arrow 12", problems.arrowhead(12)
    yield "diag 7", CSCMatrix.identity(7)
    for s in range(12):
        n = 5 + 3 * s
        yield f"random {n} seed {s}", problems.random_spd(n, 0.08 + 0.02 * (s % 4), seed=s)


def random_perm(n, seed):
    p = list(range(n))
    random.Random(seed).shuffle(p)
    return p


class TestCSC(unittest.TestCase):
    def test_triplets_sum_duplicates_and_sort(self):
        A = CSCMatrix.from_triplets(3, 3, [(2, 0, 1.0), (0, 0, 2.0), (2, 0, 3.0), (1, 2, 5.0)])
        self.assertEqual(A.indptr, [0, 2, 2, 3])
        self.assertEqual(A.indices, [0, 2, 1])
        self.assertEqual(A.data, [2.0, 4.0, 5.0])
        self.assertEqual(A.get(2, 0), 4.0)
        self.assertEqual(A.get(1, 0), 0.0)

    def test_transpose_and_matvec(self):
        A = problems.random_spd(15, 0.2, seed=3)
        self.assertTrue(A.is_symmetric())
        x = [float(i) - 7 for i in range(15)]
        D = A.to_dense()
        expect = [sum(D[i][j] * x[j] for j in range(15)) for i in range(15)]
        for a, b in zip(A.matvec(x), expect):
            self.assertAlmostEqual(a, b, places=12)
        R = CSCMatrix.from_triplets(2, 3, [(0, 2, 1.0), (1, 0, 2.0)])
        self.assertEqual(R.transpose().to_dense(), [[0.0, 2.0], [0.0, 0.0], [1.0, 0.0]])

    def test_symperm_matches_dense(self):
        for name, A in corpus():
            n = A.ncols
            perm = random_perm(n, n)
            C = symperm_upper(A, invert_permutation(perm))
            self.assertTrue(all(i <= j for i, j, _ in C.triplets()), name)
            full = symmetric_from_upper(C).to_dense()
            self.assertEqual(full, oracle.permute(A.to_dense(), perm), name)

    def test_symperm_reads_only_upper(self):
        A = problems.random_spd(10, 0.3, seed=1)
        pinv = invert_permutation(random_perm(10, 9))
        self.assertEqual(symperm_upper(A, pinv).to_dense(),
                         symperm_upper(A.upper(), pinv).to_dense())

    def test_invert_permutation_rejects_garbage(self):
        with self.assertRaises(ValueError):
            invert_permutation([0, 0, 1])

    def test_adjacency_symmetrises(self):
        U = CSCMatrix.from_triplets(3, 3, [(0, 0, 1), (0, 2, 1), (1, 1, 1), (2, 2, 1)])
        self.assertEqual(adjacency(U), [[2], [], [0]])


class TestSymbolic(unittest.TestCase):
    def check(self, name, A, perm):
        C = symperm_upper(A, invert_permutation(perm))
        P = oracle.symbolic_pattern(oracle.permute(A.to_dense(), perm))
        parent = etree(C)
        self.assertEqual(parent, oracle.etree_from_pattern(P), name)
        post = postorder(parent)
        self.assertEqual(sorted(post), list(range(A.ncols)), name)
        pos = {v: k for k, v in enumerate(post)}
        for j, pj in enumerate(parent):
            if pj != -1:
                self.assertLess(pos[j], pos[pj], f"{name}: child after parent")
        truth = oracle.colcounts_from_pattern(P)
        self.assertEqual(colcounts_naive(C, parent), truth, name)
        self.assertEqual(colcounts(C, parent, post), truth, name)
        flag = [-1] * A.ncols
        for k in range(A.ncols):
            row = ereach(C, k, parent, flag)
            self.assertEqual(row, [j for j in range(k) if P[k][j]], f"{name} row {k}")

    def test_against_graph_elimination_natural(self):
        for name, A in corpus():
            self.check(name, A, list(range(A.ncols)))

    def test_against_graph_elimination_random_orders(self):
        for name, A in corpus():
            for s in range(3):
                self.check(f"{name} perm {s}", A, random_perm(A.ncols, 100 + s))

    def test_tridiagonal_etree_is_a_path_and_postorder_is_iterative(self):
        n = 3000  # deeper than Python's default recursion limit
        trip = [(i, i, 2.0) for i in range(n)]
        trip += [(i, i + 1, -1.0) for i in range(n - 1)] + [(i + 1, i, -1.0) for i in range(n - 1)]
        C = CSCMatrix.from_triplets(n, n, trip).upper()
        parent = etree(C)
        self.assertEqual(parent, list(range(1, n)) + [-1])
        self.assertEqual(postorder(parent), list(range(n)))
        self.assertEqual(colcounts(C, parent, postorder(parent)), [2] * (n - 1) + [1])

    def test_supernodes_of_dense_matrix(self):
        n = 6
        D = CSCMatrix.from_dense([[1.0] * n for _ in range(n)]).upper()
        parent = etree(D)
        counts = colcounts(D, parent, postorder(parent))
        self.assertEqual(fundamental_supernodes(parent, counts), [0, n])

    def test_supernodes_of_diagonal_matrix(self):
        I = CSCMatrix.identity(4)
        parent = etree(I)
        self.assertEqual(fundamental_supernodes(parent, [1] * 4), [0, 1, 2, 3, 4])


if __name__ == "__main__":
    unittest.main()
