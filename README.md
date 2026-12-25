# sparse_cholesky_lab

A sparse direct solver for symmetric positive definite systems, written from first principles in pure Python with zero dependencies. It covers the whole pipeline a production solver like CHOLMOD runs: a fill reducing ordering, then symbolic analysis on the pattern alone, then the numeric factorisation, the triangular solves and rank one updates.

```
L for ordering 'natural':        L for ordering 'amd':
#                                #
##                               .#
#+#                              ..#
#++#                             ...#
#+++#                            ....#
#++++#                           .....#
#+++++#                          #######
#++++++#                         ......##
fill entries = 21                fill entries = 0
```

That is the same 8 by 8 arrowhead matrix factored twice (`#` is an entry of A, `+` is fill). The only difference is the order of elimination. On real problems the gap is the difference between a solve that fits in memory and one that does not.

## Why this exists

Most people meet sparse linear algebra as a black box: `scipy.sparse.linalg.spsolve(A, b)` and hope. Iterative methods like CG and GMRES are easy to write. Direct methods are where the interesting ideas live, and most of those ideas are graph theory, not arithmetic:

* Gaussian elimination on a symmetric matrix is vertex elimination on its graph. Every eliminated vertex turns its remaining neighbours into a clique, and those new edges are the fill.
* The **elimination tree** (parent of j = first off diagonal row in column j of L) captures every dependency of the factorisation. Row k of L is exactly the union of tree paths from the entries of column k of A up to k.
* Because of that, the exact number of nonzeros in every column of L can be computed in nearly linear time **before** doing any arithmetic, so L is allocated once and filled in place.

This repo implements each of those steps as a small, readable module and checks every one against a slow, obvious dense oracle.

## What is inside

* `csc.py`: CSC matrix type, counting sort transpose, `symperm_upper` (the upper triangle of P A P^T read from either triangle), graph adjacency
* `symbolic.py`: Liu's elimination tree with path compression, iterative postorder, `ereach` row patterns, Gilbert Ng Peyton column counts in O(|A| α), fundamental supernodes, tree height and flop counts
* `ordering.py`: Reverse Cuthill McKee with George Liu pseudo peripheral nodes; **approximate minimum degree** on a quotient graph with element absorption, aggressive absorption, supervariable detection and the AMD external degree bound; nested dissection with level structure separators and AMD on the leaves
* `numeric.py`: Up looking Cholesky, up looking LDL^T (no square roots, works on quasi definite KKT systems), dense and sparse right hand side triangular solves with Gilbert Peierls reach, Davis Hager rank one update and downdate
* `factor.py`: `analyze`, `cholesky`, `ldl`, factor objects with `solve`, `logdet`, `inertia`, `update`, `downdate`
* `problems.py`, `mmio.py`: 2D and 3D Laplacians, random SPD, arrowhead, saddle point matrices; Matrix Market reader and writer

## Running it

Python 3.8 or newer. Nothing to install.

```bash
git clone https://github.com/MohammadHossinzehi/sparse_cholesky_lab
cd sparse_cholesky_lab
python -m unittest discover -s tests        # 45 tests, under a second
python -m sparse_cholesky_lab bench --grid2d 60
python -m sparse_cholesky_lab bench --grid3d 12
python -m sparse_cholesky_lab spy --grid2d 6 --ordering nd
python -m sparse_cholesky_lab solve some_matrix.mtx --ordering amd
```

Any symmetric positive definite matrix from the SuiteSparse collection in Matrix Market format works with `solve` and `bench --mtx`.

As a library:

```python
from sparse_cholesky_lab import analyze, cholesky, ldl, problems

A = problems.laplacian_2d(50, 50)
sym = analyze(A, "amd")            # ordering + symbolic, pattern only
F = cholesky(A, symbolic=sym)      # numeric phase
x = F.solve([1.0] * A.ncols)
print(sym.lnz, sym.flops, F.logdet())

F.update({3: 0.5})                 # A + w w^T in place, no refactorisation

K = problems.kkt(40, 15)           # indefinite saddle point system
G = ldl(K, "nd")
print(G.inertia())                 # (40, 15, 0) by Sylvester's law
```

## Results

Output of `bench` on a 60 by 60 grid Laplacian (n = 3600), CPython 3.13 on one core. `fill` is nnz(L) relative to the natural order, `height` is the elimination tree height (lower means more parallelism) and `snodes` the number of fundamental supernodes:

```
ordering      nnz(L)    fill         flops  height  snodes  order s  factor s     resid
natural       216059    1.00      13104137    3600    3540    0.026     0.430   5.1e-16
rcm           149330    0.69       6915450    3600    3540    0.039     0.242   4.1e-16
amd            55852    0.26       1957796     256    2731    0.130     0.089   5.1e-16
nd             64961    0.30       2293449     191    2764    0.100     0.100   4.9e-16
```

And a 12 by 12 by 12 cube (n = 1728), where nested dissection overtakes minimum degree on flops even though it has slightly more fill:

```
ordering      nnz(L)    fill         flops  height  snodes  order s  factor s     resid
natural       231419    1.00      32558461    1728    1584    0.014     0.979   8.8e-16
rcm           143595    0.62      13472361    1728    1584    0.026     0.429   7.4e-16
amd            76007    0.33       8594229     325    1194    0.119     0.390   8.5e-16
nd             80690    0.35       7658008     267    1111    0.047     0.288   8.8e-16
```

A few things worth noticing. RCM shrinks the profile but leaves the elimination tree a single path, so it buys no parallelism at all. AMD costs the most to compute but is the best general purpose choice. Nested dissection produces the shortest, bushiest trees, which is why it is the default for large 3D problems and for parallel solvers. Residuals sit at machine precision for every ordering, as they should: Cholesky is backward stable regardless of the permutation.

## Design decisions

**Upper triangle in, up looking factorisation.** Every routine consumes triu(P A P^T). Column k of that matrix is exactly the right hand side of the triangular solve that produces row k of L, so the symbolic code (`ereach`) and the numeric code share one traversal. Ascending order of the row pattern is already topological because a node's ancestors always have larger indices, which removes the DFS stack that CSparse uses there.

**Symbolic and numeric phases are separate.** `analyze` never looks at values. Factoring a sequence of matrices with one pattern (Newton iterations, implicit time stepping) reuses the ordering and the column counts, and `cholesky` writes into storage of exactly the right size with no reallocation.

**AMD on a quotient graph.** The elimination graph can grow quadratically, so it is never built. Eliminated vertices become elements that stand for their cliques, absorbed elements disappear, and degrees use the AMD upper bound computed from |Le \ Lp| in one pass instead of exact set unions. Indistinguishable variables are found by hashing their (variable, element) adjacency and merged into weighted supervariables, which matters a lot on 3D meshes and on dense blocks.

**No recursion anywhere.** Elimination trees of banded matrices are paths of length n. Postorder, reach and nested dissection all use explicit stacks, and a test factors a 3000 long tridiagonal system to prove it.

**Pure Python, on purpose.** The goal is readability against the literature, not speed. Every loop maps to a few lines of Davis's book. The algorithms are the right ones, so the asymptotics are the same as the C originals; only the constant differs.

## Testing

The tests never trust the sparse code to check itself. `tests/oracle.py` holds deliberately naive dense implementations: dense Cholesky, Gaussian elimination with pivoting, a log determinant, and **graph elimination on a boolean matrix** that yields the exact structural pattern of L with no chance of numerical cancellation hiding an entry. Against those the suite checks:

* elimination tree, postorder validity, every row pattern and both column count algorithms, under the natural order and random permutations, on grids, cubes, arrowheads and a dozen random matrices
* L L^T == P A P^T entrywise and the stored pattern equals the symbolic prediction for every ordering
* solves, residuals and log determinants against the dense oracle
* LDL^T on quasi definite KKT systems under every ordering, including the inertia
* sparse triangular solves, plus the fact that reach(e_j) is the tree path from j
* update followed by downdate against fresh dense factorisations, and a downdate that destroys definiteness raising cleanly
* ordering quality bounds: AMD and ND well under natural fill on grids, zero fill on trees and arrowheads, RCM bandwidth on a scrambled grid, and separators that actually disconnect the graph

I also ran a few mutations (dropping the least common ancestor correction in the column counts, breaking the downdate recurrence) to make sure the suite notices; it does.

## References

* T. A. Davis, *Direct Methods for Sparse Linear Systems*, SIAM 2006
* J. W. H. Liu, The role of elimination trees in sparse factorization, SIAM J. Matrix Anal. Appl. 1990
* J. R. Gilbert, E. G. Ng, B. W. Peyton, An efficient algorithm to compute row and column counts for sparse Cholesky factorization, 1994
* P. R. Amestoy, T. A. Davis, I. S. Duff, An approximate minimum degree ordering algorithm, 1996
* A. George, Nested dissection of a regular finite element mesh, 1973
* T. A. Davis, W. W. Hager, Modifying a sparse Cholesky factorization, 1999
* R. J. Vanderbei, Symmetric quasi definite matrices, 1995

## License

MIT
