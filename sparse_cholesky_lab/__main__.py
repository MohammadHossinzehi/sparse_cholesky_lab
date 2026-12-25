"""Command line interface.

    python -m sparse_cholesky_lab bench --grid2d 40           compare orderings
    python -m sparse_cholesky_lab bench --grid3d 10
    python -m sparse_cholesky_lab bench --mtx nos4.mtx
    python -m sparse_cholesky_lab solve nos4.mtx --ordering nd
    python -m sparse_cholesky_lab spy --grid2d 12 --ordering amd  ASCII picture of L
"""

from __future__ import annotations

import argparse
import sys
import time

from . import problems
from .csc import CSCMatrix, symperm_upper
from .factor import analyze, cholesky, residual_norm
from .mmio import read_mtx
from .ordering import ORDERINGS


def _load(args) -> CSCMatrix:
    if args.mtx:
        return read_mtx(args.mtx)
    if args.grid3d:
        g = args.grid3d
        return problems.laplacian_3d(g, g, g)
    if args.random:
        return problems.random_spd(args.random, args.density, args.seed)
    if args.arrow:
        return problems.arrowhead(args.arrow)
    g = args.grid2d or 30
    return problems.laplacian_2d(g, g)


def _add_source(p):
    src = p.add_argument_group("matrix source (default: --grid2d 30)")
    src.add_argument("--grid2d", type=int, metavar="N", help="N x N 5 point Laplacian")
    src.add_argument("--grid3d", type=int, metavar="N", help="N x N x N 7 point Laplacian")
    src.add_argument("--random", type=int, metavar="N", help="random sparse SPD of order N")
    src.add_argument("--density", type=float, default=0.01)
    src.add_argument("--seed", type=int, default=0)
    src.add_argument("--arrow", type=int, metavar="N", help="arrowhead matrix of order N")
    src.add_argument("--mtx", metavar="FILE", help="Matrix Market file")


def cmd_bench(args) -> int:
    A = _load(args)
    n = A.ncols
    b = [1.0 + (i % 7) for i in range(n)]
    print(f"matrix: n = {n}, nnz(A) = {A.nnz}, nnz(tril A) = {(A.nnz + n) // 2}")
    header = f"{'ordering':<9}{'nnz(L)':>11}{'fill':>8}{'flops':>14}{'height':>8}{'snodes':>8}" \
             f"{'order s':>9}{'factor s':>10}{'resid':>10}"
    print(header)
    print("-" * len(header))
    base = None
    for name in args.orderings.split(","):
        t0 = time.perf_counter()
        sym = analyze(A, name)
        t1 = time.perf_counter()
        F = cholesky(A, symbolic=sym)
        t2 = time.perf_counter()
        x = F.solve(b)
        res = residual_norm(A, x, b)
        base = base or sym.lnz
        print(f"{name:<9}{sym.lnz:>11}{sym.lnz / base:>8.2f}{sym.flops:>14}{sym.tree_height:>8}"
              f"{len(sym.supernodes()) - 1:>8}{t1 - t0:>9.3f}{t2 - t1:>10.3f}{res:>10.1e}")
    return 0


def cmd_solve(args) -> int:
    A = read_mtx(args.file)
    b = [1.0] * A.ncols
    F = cholesky(A, args.ordering)
    x = F.solve(b)
    print(f"n = {A.ncols}, nnz(L) = {F.symbolic.lnz}, log det A = {F.logdet():.6f}")
    print(f"relative residual = {residual_norm(A, x, b):.2e}")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write("\n".join(repr(v) for v in x) + "\n")
        print(f"solution written to {args.out}")
    return 0


def cmd_spy(args) -> int:
    A = _load(args)
    if A.ncols > 120:
        print("spy is meant for small matrices (n <= 120)", file=sys.stderr)
        return 2
    F = cholesky(A, args.ordering)
    C_pattern = set()
    C = symperm_upper(A, F.symbolic.pinv)
    for i, j, _ in C.triplets():
        C_pattern.add((j, i))  # lower triangle of PAP^T
    L = F.L
    filled = {(i, j) for i, j, _ in L.triplets()}
    print(f"L for ordering {args.ordering!r}:  # = entry of A, + = fill, . = zero")
    for i in range(L.nrows):
        row = []
        for j in range(i + 1):
            row.append("#" if (i, j) in C_pattern else "+" if (i, j) in filled else ".")
        print("".join(row))
    print(f"nnz(L) = {F.symbolic.lnz}, fill entries = {len(filled) - len(C_pattern)}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m sparse_cholesky_lab",
                                 description="Sparse Cholesky from first principles")
    sub = ap.add_subparsers(dest="cmd", required=True)
    pb = sub.add_parser("bench", help="compare fill reducing orderings")
    _add_source(pb)
    pb.add_argument("--orderings", default=",".join(ORDERINGS))
    pb.set_defaults(func=cmd_bench)
    ps = sub.add_parser("solve", help="solve A x = ones for a Matrix Market file")
    ps.add_argument("file")
    ps.add_argument("--ordering", default="amd", choices=sorted(ORDERINGS))
    ps.add_argument("--out")
    ps.set_defaults(func=cmd_solve)
    pp = sub.add_parser("spy", help="ASCII picture of L showing fill")
    _add_source(pp)
    pp.add_argument("--ordering", default="amd", choices=sorted(ORDERINGS))
    pp.set_defaults(func=cmd_spy)
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
