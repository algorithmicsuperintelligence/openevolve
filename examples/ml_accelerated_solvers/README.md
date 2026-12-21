# ML-Accelerated Linear Solvers for Krylov Subspace Methods

Evolves Krylov solvers (CG, BiCGStab, GMRES) and their preconditioning and
restart strategies for PDE linear systems (issue #190). The learned component
is the solver policy: preconditioner construction from the matrix diagonal,
solver choice per problem, restart strategy and convergence handling.

## Problem Setup

The trusted evaluator (`evaluator.py`) builds three sparse 2D PDE problems and
exposes each matrix to the candidate through a matvec-only view:

| problem | character | what helps |
|---|---|---|
| `poisson_2d` | anisotropic 5-point Dirichlet Laplacian (SPD, constant diagonal) | solver-side tricks; Jacobi is a no-op here |
| `implicit_heat_2d` | one implicit Euler step, variable conductivity (SPD, varying diagonal) | Jacobi (diagonal) preconditioning |
| `advection_diffusion_2d` | upwind advection-diffusion in a recirculating field (nonsymmetric) | solver choice, restart length, preconditioning |

`solve(A, b, problem)` receives the view (`A @ v` counted, `A.diagonal()`,
`A.shape`; entries are not exposed), a right-hand side and a problem
descriptor, and must return `x` with true relative residual
`||b - A x|| / ||b|| <= tol` within the matvec budget.

## Scoring: What Stops Reward Hacking

The fitness is the geometric-mean matvec-count speedup over an
unpreconditioned baseline (CG for SPD problems, GMRES(30) otherwise); the
unmodified seed scores exactly 1.0. Everything the score depends on is
measured by the trusted evaluator, never reported by the candidate:

- Every matrix action passes through a closure-held, read-only counter; the
  matrix entries are not exposed, so there is no direct-solve shortcut.
- Each evaluation draws fresh randomized instances (grid jitter, anisotropy
  weights, conductivity and velocity fields, right-hand sides, and an unknown
  symmetric permutation of the unknowns), and the candidate is scored on two
  independent instances, worst ratio counting.
- The true residual is recomputed from the real matrix; per-problem lower
  bounds on the matvec count catch anything that bypassed the view; a failed
  problem scores a fixed penalty.

These defenses were earned: an early version of this example used
deterministic, unpermuted problems, and evolution immediately found a
"stencil rebuild" shortcut (probe one column of A, rebuild the
translation-invariant matrix, solve on an uncounted copy) that reported a 50x
speedup. `tests/test_ml_accelerated_solvers.py` reproduces that attack and
asserts it now scores the failure penalty.

Residual caveat: like every upstream OpenEvolve example, the evaluator runs
candidate code in the same process (issue #481). The design above stops every
shortcut an LLM realistically writes; full isolation requires running the
evaluator in a subprocess.

## Getting Started

```bash
pip install -r requirements.txt
cd examples/ml_accelerated_solvers
python ../../openevolve-run.py initial_program.py evaluator.py --config config.yaml
```

The committed config targets the Gemini API like the other examples; any
OpenAI-compatible endpoint works. After a run, check that gains generalize
beyond the training grid size:

```bash
python heldout_check.py best_program.py   # re-scores at n=96
```

## Results

40 iterations (GLM-5.3 and DeepSeek-V4.1-Flash behind an OpenAI-compatible
endpoint, seed score 1.0):

| problem | matvec speedup (n=64) | held out (n=96) | what the evolved solver does |
|---|---|---|---|
| `poisson_2d` | 1.00 | 1.00 | baseline CG; skips redundant verification matvecs |
| `implicit_heat_2d` | 1.13 | 1.08 | Jacobi (diagonal) preconditioned CG |
| `advection_diffusion_2d` | 2.13 | 1.85 | two-stage GMRES: long restart, Givens early stopping, reorthogonalized Arnoldi, right Jacobi preconditioning |
| **geometric mean** | **1.34** | **1.26** | |

The evolved `best_program.py` documents its own reasoning in docstrings,
including a numerical bug it found and fixed in its own GMRES rewrite (a
stale Hessenberg entry after the Givens rotation silently broke the
least-squares solve). Polynomial preconditioners, which need only matvecs and
are the natural "learned component" extension, remain open headroom on
`poisson_2d`.

## Extending

- Polynomial preconditioners with evolved coefficients (the ML component of
  the issue; needs no torch).
- Matrix-entry preconditioners (ILU, SSOR) require exposing entries, which
  reopens the direct-solve loophole under matvec-count scoring; they need a
  different cost model or process-level isolation.
- Neural preconditioner templates (torch) as a follow-up variant.
