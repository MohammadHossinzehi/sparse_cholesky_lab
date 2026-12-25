"""Minimal Matrix Market (coordinate, real/integer/pattern) reader and writer.

Enough to load SuiteSparse collection matrices such as bcsstk14 or nos4,
which ship as ``%%MatrixMarket matrix coordinate real symmetric``.
"""

from __future__ import annotations

from typing import TextIO, Union

from .csc import CSCMatrix


def read_mtx(source: Union[str, TextIO]) -> CSCMatrix:
    if isinstance(source, str):
        with open(source, "r", encoding="utf-8") as fh:
            return read_mtx(fh)
    header = source.readline().strip().split()
    if len(header) < 5 or header[0].lower() != "%%matrixmarket":
        raise ValueError("not a Matrix Market file")
    _, obj, fmt, field, symm = (h.lower() for h in header[:5])
    if obj != "matrix" or fmt != "coordinate":
        raise ValueError("only coordinate matrices are supported")
    if field not in ("real", "integer", "pattern", "double"):
        raise ValueError(f"unsupported field {field!r}")
    if symm not in ("general", "symmetric"):
        raise ValueError(f"unsupported symmetry {symm!r}")
    line = source.readline()
    while line.startswith("%") or not line.strip():
        line = source.readline()
    nrows, ncols, nnz = (int(t) for t in line.split())
    trip = []
    read = 0
    for line in source:
        if not line.strip() or line.startswith("%"):
            continue
        parts = line.split()
        i, j = int(parts[0]) - 1, int(parts[1]) - 1
        v = 1.0 if field == "pattern" else float(parts[2])
        trip.append((i, j, v))
        if symm == "symmetric" and i != j:
            trip.append((j, i, v))
        read += 1
    if read != nnz:
        raise ValueError(f"expected {nnz} entries, read {read}")
    return CSCMatrix.from_triplets(nrows, ncols, trip)


def write_mtx(A: CSCMatrix, target: Union[str, TextIO], symmetric: bool = False) -> None:
    if isinstance(target, str):
        with open(target, "w", encoding="utf-8") as fh:
            write_mtx(A, fh, symmetric)
        return
    entries = [(i, j, v) for i, j, v in A.triplets() if not symmetric or i >= j]
    kind = "symmetric" if symmetric else "general"
    target.write(f"%%MatrixMarket matrix coordinate real {kind}\n")
    target.write(f"{A.nrows} {A.ncols} {len(entries)}\n")
    for i, j, v in entries:
        target.write(f"{i + 1} {j + 1} {v!r}\n")
