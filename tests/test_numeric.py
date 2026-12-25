import io
import math
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import oracle  # noqa: E402
from sparse_cholesky_lab import (CSCMatrix, NotPositiveDefinite, ZeroPivot, analyze,  # noqa: E402
                                 cholesky, ldl, mmio, problems, residual_norm)
from sparse_cholesky_lab.numeric import lsolve, ltsolve, reach, sparse_lsolve  # noqa: E402
from sparse_cholesky_lab.ordering import ORDERINGS  # noqa: E402


def spd_corpus():
    yield "grid 7x6", problems.laplacian_2d(7, 6)
    yield "grid3d 3x3x4", problems.laplacian_3d(3, 3, 4)
    yield "arrow 15", problems.arrowhead(15)
    for s in range(8):
        yield f"random seed {s}", problems.random_spd(12 + 4 * s, 0.15, seed=s)


class TestCholesky(unittest.TestCase):
    def test_factor_reconstructs_permuted_matrix(self):
        for name, A in spd_corpus():
            for ordering in ORDERINGS:
                F = cholesky(A, ordering)
                perm = F.symbolic.perm
                PAPt = oracle.permute(A.to_dense(), perm)
                err = oracle.max_abs_diff(oracle.matmul_llt(F.L.to_dense()), PAPt)
                self.assertLess(err, 1e-12, f"{name} / {ordering}")

    def test_matches_dense_cholesky_entrywise(self):
        A = problems.random_spd(25, 0.2, seed=11)
        F = cholesky(A, "amd")
        Ld = oracle.dense_cholesky(oracle.permute(A.to_dense(), F.symbolic.perm))
        self.assertLess(oracle.max_abs_diff(F.L.to_dense(), Ld), 1e-12)

    def test_stored_pattern_equals_symbolic_prediction(self):
        A = problems.laplacian_2d(9, 9)
        F = cholesky(A, "nd")
        P = oracle.symbolic_pattern(oracle.permute(A.to_dense(), F.symbolic.perm))
        stored = {(i, j) for i, j, _ in F.L.triplets()}
        expect = {(i, j) for i in range(81) for j in range(81) if P[i][j]}
        self.assertEqual(stored, expect)
        for j in range(81):  # sorted rows, diagonal first
            rows = F.L.indices[F.L.indptr[j]:F.L.indptr[j + 1]]
            self.assertEqual(rows[0], j)
            self.assertEqual(rows, sorted(rows))

    def test_solve_and_residual(self):
        for name, A in spd_corpus():
            rng = random.Random(len(name))
            b = [rng.uniform(-1, 1) for _ in range(A.ncols)]
            F = cholesky(A, "amd")
            x = F.solve(b)
            self.assertLess(residual_norm(A, x, b), 1e-14, name)
            ref = oracle.dense_solve(A.to_dense(), b)
            self.assertLess(max(abs(a - c) for a, c in zip(x, ref)), 1e-9, name)

    def test_logdet(self):
        A = problems.random_spd(30, 0.1, seed=5)
        _, logabs = oracle.dense_det_sign_logabs(A.to_dense())
        self.assertAlmostEqual(cholesky(A).logdet(), logabs, places=9)

    def test_symbolic_reuse_for_new_values(self):
        A = problems.laplacian_2d(6, 6)
        sym = analyze(A, "amd")
        B = problems.laplacian_2d(6, 6, shift=2.5)  # same pattern, new values
        F = cholesky(B, symbolic=sym)
        b = [1.0] * 36
        self.assertLess(residual_norm(B, F.solve(b), b), 1e-14)

    def test_upper_or_lower_storage_accepted(self):
        A = problems.random_spd(20, 0.2, seed=2)
        b = [1.0] * 20
        for stored in (A.upper(), A.upper().transpose()):
            x = cholesky(stored, "rcm").solve(b)
            self.assertLess(residual_norm(A, x, b), 1e-14)

    def test_indefinite_matrix_raises_with_column(self):
        A = CSCMatrix.from_dense([[1.0, 2.0], [2.0, 1.0]])
        with self.assertRaises(NotPositiveDefinite) as ctx:
            cholesky(A, "natural")
        self.assertEqual(ctx.exception.column, 1)

    def test_rejects_rectangular(self):
        with self.assertRaises(ValueError):
            cholesky(CSCMatrix.from_triplets(2, 3, [(0, 0, 1.0)]))

    def test_explicit_permutation(self):
        A = problems.arrowhead(10)
        F = cholesky(A, list(range(1, 10)) + [0])  # hub last: zero fill
        self.assertEqual(F.symbolic.lnz, (A.nnz + 10) // 2)


class TestLDL(unittest.TestCase):
    def test_quasi_definite_kkt_under_every_ordering(self):
        for seed in range(4):
            K = problems.kkt(14, 6, seed=seed)
            Kd = K.to_dense()
            for ordering in ORDERINGS:
                F = ldl(K, ordering)
                self.assertEqual(F.inertia(), (14, 6, 0), f"seed {seed} {ordering}")
                L = F.L.to_dense()
                n = K.ncols
                for i in range(n):
                    L[i][i] = 1.0
                LDLt = [[sum(L[i][k] * F.D[k] * L[j][k] for k in range(n)) for j in range(n)]
                        for i in range(n)]
                err = oracle.max_abs_diff(LDLt, oracle.permute(Kd, F.symbolic.perm))
                self.assertLess(err, 1e-11)
                b = [math.sin(i) for i in range(n)]
                self.assertLess(residual_norm(K, F.solve(b), b), 1e-13)

    def test_ldl_agrees_with_cholesky_on_spd(self):
        A = problems.laplacian_2d(5, 5)
        C = cholesky(A, "amd")
        D = ldl(A, symbolic=C.symbolic)
        for j, d in enumerate(C.diagonal()):
            self.assertAlmostEqual(D.D[j], d * d, places=12)

    def test_zero_pivot(self):
        A = CSCMatrix.from_dense([[0.0, 1.0], [1.0, 0.0]])
        with self.assertRaises(ZeroPivot):
            ldl(A, "natural")


class TestTriangular(unittest.TestCase):
    def setUp(self):
        self.A = problems.random_spd(40, 0.08, seed=8)
        self.F = cholesky(self.A, "amd")
        self.Ld = self.F.L.to_dense()

    def test_dense_rhs(self):
        b = [float(i % 5) - 2 for i in range(40)]
        y = lsolve(self.F.L, b)
        back = [sum(self.Ld[i][k] * y[k] for k in range(40)) for i in range(40)]
        self.assertLess(max(abs(a - c) for a, c in zip(back, b)), 1e-12)
        z = ltsolve(self.F.L, b)
        back = [sum(self.Ld[k][i] * z[k] for k in range(40)) for i in range(40)]
        self.assertLess(max(abs(a - c) for a, c in zip(back, b)), 1e-12)

    def test_sparse_rhs_reach_and_values(self):
        L = self.F.L
        for seed in range(10):
            rng = random.Random(seed)
            b = {rng.randrange(40): rng.uniform(-1, 1) for _ in range(2)}
            x = sparse_lsolve(L, b)
            dense_b = [b.get(i, 0.0) for i in range(40)]
            ref = lsolve(L, dense_b)
            for i in range(40):
                self.assertAlmostEqual(x.get(i, 0.0), ref[i], places=12)
            order = reach(L, sorted(b))
            pos = {v: k for k, v in enumerate(order)}
            for j in order:  # topological: every edge j -> i goes forward
                for p in range(L.indptr[j] + 1, L.indptr[j + 1]):
                    self.assertLess(pos[j], pos[L.indices[p]])

    def test_reach_equals_etree_paths(self):
        # for a Cholesky factor, reach(e_j) is the path from j to the root
        L, parent = self.F.L, self.F.symbolic.parent
        for j in range(0, 40, 7):
            path, k = [], j
            while k != -1:
                path.append(k)
                k = parent[k]
            self.assertEqual(sorted(reach(L, [j])), sorted(path))


class TestUpdateDowndate(unittest.TestCase):
    def test_update_then_downdate_round_trip(self):
        A = problems.laplacian_2d(6, 6)
        F = cholesky(A, "amd")
        sym = F.symbolic
        rng = random.Random(4)
        for trial in range(6):
            f = rng.randrange(35)
            col = F.L.indices[F.L.indptr[f]:F.L.indptr[f + 1]]
            pw = {r: rng.uniform(-1, 1) for r in col}
            w = {sym.perm[r]: v for r, v in pw.items()}  # back to original labels
            Ad = A.to_dense()
            Up = [[Ad[i][j] + w.get(i, 0.0) * w.get(j, 0.0) for j in range(36)] for i in range(36)]
            F.update(w)
            ref = oracle.dense_cholesky(oracle.permute(Up, sym.perm))
            self.assertLess(oracle.max_abs_diff(F.L.to_dense(), ref), 1e-11, f"trial {trial}")
            F.downdate(w)
            ref = oracle.dense_cholesky(oracle.permute(Ad, sym.perm))
            self.assertLess(oracle.max_abs_diff(F.L.to_dense(), ref), 1e-10, f"trial {trial}")

    def test_downdate_that_loses_definiteness_raises(self):
        A = CSCMatrix.from_dense([[1.0, 0.0], [0.0, 1.0]])
        F = cholesky(A, "natural")
        with self.assertRaises(NotPositiveDefinite):
            F.downdate({0: 2.0})

    def test_pattern_violation_rejected(self):
        A = CSCMatrix.identity(3)
        F = cholesky(A, "natural")
        with self.assertRaises(ValueError):
            F.update({0: 1.0, 2: 1.0})


class TestMatrixMarket(unittest.TestCase):
    def test_round_trip_symmetric(self):
        A = problems.random_spd(12, 0.3, seed=7)
        buf = io.StringIO()
        mmio.write_mtx(A, buf, symmetric=True)
        buf.seek(0)
        B = mmio.read_mtx(buf)
        self.assertEqual(B.to_dense(), A.to_dense())

    def test_reads_pattern_and_comments(self):
        text = ("%%MatrixMarket matrix coordinate pattern symmetric\n% comment\n"
                "3 3 4\n1 1\n2 2\n3 3\n3 1\n")
        B = mmio.read_mtx(io.StringIO(text))
        self.assertEqual(B.get(0, 2), 1.0)
        self.assertEqual(B.nnz, 5)

    def test_rejects_bad_header(self):
        with self.assertRaises(ValueError):
            mmio.read_mtx(io.StringIO("hello\n"))


if __name__ == "__main__":
    unittest.main()
