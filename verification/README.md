# Verification scripts — Arithmetic Tensor Geometry, Version 3

These are the computational verification scripts cited in the paper
(doi:10.5281/zenodo.25802873), with the result files they produced. They
are computational evidence. They are **not** part of the Lean
formalisation in the parent folder.

## Layout

* `verify_v3_*.py`: main verifiers. Most write `<name>_results.json`
  (the round-26 Lovitz–Petrov audit writes
  `verify_v3_round26_lovitz_petrov_audit.json`). `verify_v3_all.py` replays the
  master checks.
* `04_FINITE_COPY/ROUND_{I,II,III,IV}/files/`: finite-copy rounds
  (order-4 two-copy certificates, d ≥ 5 counterexamples, routing for
  Problem 10.2, height certificates for Problem 10.3, order-4 frontier scan).
  * `ROUND_IV/files/ATG_D4_FRONTIER_GMP.cpp` is the C++/GMP frontier scan that
    the paper cites as `ATG_D4_FRONTIER_GMP.c`. Its output is
    `ATG_D4_FRONTIER_GMP.csv`.

## Requirements

* Python 3 with `mpmath`, `numpy`, `scipy`, `sympy`. Many verifiers need only the
  standard library.
* `gcc` on Linux for rounds 19–26. These scripts compile a small C kernel and
  load it with `ctypes` (`.so`), so they do not run on Windows.
* C++ with GMP (`gmpxx`) for the frontier scan, for example:
  `g++ -O2 -std=c++17 ATG_D4_FRONTIER_GMP.cpp -lgmpxx -lgmp`.

## Running

Run the top-level scripts from this folder. Run each finite-copy script from
its own `files/` folder, because they import each other by plain file name.

The saved results came from non-default arguments in these cases:

| Script | Saved result |
|---|---|
| `ATG_D4_FRONTIER_GMP.cpp` | `K = 6000` (default 5000) |
| `ATG_COPY_02_frontier.py` | `kmax = 2000` (default 1000) |
| `ATG_D4_TAIL_REPAIR.py` | `kmax = 1000`, plus a second run with `T2 = 16` |

The floating-point Zero-LP frontier sweeps (rounds 13–25) are computationally
verified, not proved; see the paper for the status of each result.

## Changes from the original files

* `ATG_D4_TAIL_REPAIR.py`: removed an unused `sys.path` entry that pointed to a
  local working folder.
* Four docstrings that pointed to "the report" now point to the paper.
* The frontier scan source was renamed to `ATG_D4_FRONTIER_GMP.cpp`.
