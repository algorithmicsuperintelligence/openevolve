"""
Trusted evaluator for the ML-accelerated Krylov solvers example (issue #190).

Design (the parts the candidate cannot touch):

* Three families of 2D PDE problems, sparse throughout:
    poisson_2d             anisotropic 5-point Dirichlet Laplacian (SPD,
                           constant diagonal, so Jacobi is a no-op)
    implicit_heat_2d       one implicit Euler step with a variable-conductivity
                           field (SPD, varying diagonal, Jacobi helps)
    advection_diffusion_2d upwind advection-diffusion in a recirculating
                           divergence-free field (nonsymmetric)
* Every evaluation draws FRESH RANDOMIZED instances of each problem: the grid
  size is jittered, the anisotropy weights, conductivity and velocity fields
  and the right-hand side are redrawn, and the unknowns are symmetrically
  permuted by an unknown permutation. A candidate therefore cannot rebuild
  the matrix from the problem name and size, from a single probed column (the
  "stencil rebuild" shortcut: translation-invariant stencils are destroyed by
  the permutation), from a fitted coefficient field, or from a fixed seed,
  and it cannot cache anything from a previous evaluation: whatever it
  computes must go through the counted matvec view of the instance it is
  actually given. Symmetric permutation leaves the spectrum and the honest
  Krylov iteration counts unchanged.
* The candidate's solve(A, b, problem) receives a matvec-only view of A:
  A @ v / A.matvec(v) are counted, A.diagonal() is exposed, the entries are
  not. The count lives in a closure the view does not expose, and .matvecs is
  a read-only property. Every matrix action passes through the count.
* Each candidate is scored on TWO independent instances per problem and must
  pass on both; the reported speedup is the worse of the two, which removes
  lucky draws and stale-data shortcuts.
* Scoring per problem: trusted-baseline matvecs / candidate matvecs, gated by
  a true relative residual ||b - A x|| / ||b|| <= tol recomputed here from the
  real matrix (candidate-reported anything is never trusted), by the matvec
  budget, and by a per-problem lower bound on the matvec count (no honest
  matvec-only method reaches 1e-8 on these problems in fewer products). A
  failed problem scores FAIL_PENALTY; per-problem speedups are clipped to
  [FAIL_PENALTY, MAX_SPEEDUP] and combined by geometric mean, so partial
  credit exists but failing a problem always hurts.
* The trusted baseline (unpreconditioned CG for SPD problems, GMRES(30)
  otherwise) is a deliberate mirror of the seed initial_program.py solvers,
  so the unmodified seed scores exactly 1.0 on any instance.

Wall time is recorded per problem as an artifact (informational; it is noisy
on shared machines, unlike the deterministic matvec counts).

Documented caveat: like every upstream OpenEvolve example this evaluator runs
candidate code in the same process, so a determined candidate could in
principle introspect the view's closure and read the true matrix (issue #481).
The randomization, two-instance check and matvec floors stop every shortcut
an LLM realistically writes; full isolation requires running the evaluator in
a subprocess.
"""

import importlib.util
import time

import numpy as np
import scipy.sparse as sp

TOL = 1e-8
MAX_MATVECS = 2000
FAIL_PENALTY = 0.05
MAX_SPEEDUP = 50.0
# No honest matvec-only method converges this fast on these problems at the
# default sizes; fewer counted matvecs means the real work bypassed the view.
MIN_MATVECS = {"poisson_2d": 20, "implicit_heat_2d": 8, "advection_diffusion_2d": 10}
PROBLEMS = ("poisson_2d", "implicit_heat_2d", "advection_diffusion_2d")


# ---------------------------------------------------------------------------
# Test problems. rng=None builds the documented default instance (used by the
# structure tests); evaluation passes a fresh rng so instances are randomized.
# ---------------------------------------------------------------------------
def _poisson_2d(n=64, rng=None):
    """Anisotropic 5-point Dirichlet Laplacian (SPD, constant diagonal).

    The axis weights are drawn per instance, so the matrix cannot be
    reconstructed from the problem name and grid size alone.
    """
    h = 1.0 / (n + 1)
    if rng is None:
        ex = ey = 1.0
        b_rng = np.random.default_rng(190)
    else:
        ex, ey = rng.uniform(0.7, 1.6, 2)
        b_rng = rng
    t = sp.diags([-np.ones(n), 2.0 * np.ones(n), -np.ones(n)], [-1, 0, 1], shape=(n, n))
    eye = sp.identity(n, format="csr")
    a = (ey * sp.kron(eye, t, format="csr") + ex * sp.kron(t, eye, format="csr")) / h**2
    b = b_rng.standard_normal(n * n)
    return a.tocsr(), b


def _variable_conductivity_flux(n, rng=None):
    """k-weighted flux-difference operator (symmetric, singular) on an n x n grid."""
    h = 1.0 / (n + 1)
    xs = np.linspace(h, 1.0 - h, n)
    xx, yy = np.meshgrid(xs, xs, indexing="ij")
    if rng is None:
        k_cell = 1.0 + 0.9 * np.sin(3.0 * np.pi * xx) * np.cos(2.0 * np.pi * yy)
    else:
        amp = rng.uniform(0.5, 1.2)
        fx, fy = rng.integers(1, 4, 2)
        phase_x, phase_y = rng.uniform(0.0, 2.0 * np.pi, 2)
        k_cell = 1.0 + amp * np.sin(fx * np.pi * xx + phase_x) * np.cos(fy * np.pi * yy + phase_y)
    k_cell = np.clip(k_cell, 0.1, None)
    idx = np.arange(n * n).reshape(n, n)
    rows, cols, vals = [], [], []

    def face(a, b_, w):
        rows.extend((a.ravel(), b_.ravel(), a.ravel(), b_.ravel()))
        cols.extend((a.ravel(), b_.ravel(), b_.ravel(), a.ravel()))
        vals.extend((w.ravel(), w.ravel(), -w.ravel(), -w.ravel()))

    kx = 2.0 * k_cell[:-1, :] * k_cell[1:, :] / (k_cell[:-1, :] + k_cell[1:, :])
    ky = 2.0 * k_cell[:, :-1] * k_cell[:, 1:] / (k_cell[:, :-1] + k_cell[:, 1:])
    face(idx[:-1, :], idx[1:, :], kx / h**2)
    face(idx[:, :-1], idx[:, 1:], ky / h**2)
    a = sp.coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n * n, n * n),
    )
    return a.tocsr()


def _implicit_heat_2d(n=64, rng=None):
    """One implicit Euler step of the heat equation with variable conductivity."""
    h = 1.0 / (n + 1)
    dt = 4.0 * h**2
    flux = _variable_conductivity_flux(n, rng=rng)
    a = (sp.identity(n * n, format="csr") + dt * flux).tocsr()
    if rng is None:
        b = np.random.default_rng(191).standard_normal(n * n)
    else:
        b = rng.standard_normal(n * n)
    return a, b


def _advection_diffusion_2d(n=64, rng=None):
    """Steady advection-diffusion in a recirculating divergence-free velocity
    field (u = a sin(2 pi y + py), v = a sin(2 pi x + px)), first-order upwind,
    so the donor cell and the matrix asymmetry pattern vary across the domain.
    Amplitude, phases and diffusivity are drawn per instance.
    """
    h = 1.0 / (n + 1)
    if rng is None:
        eps, amp, phase_x, phase_y = 0.01, 1.0, 0.0, 0.0
        b_rng = np.random.default_rng(192)
    else:
        eps = rng.uniform(0.02, 0.035)
        amp = rng.uniform(0.6, 1.1)
        phase_x, phase_y = rng.uniform(0.0, 2.0 * np.pi, 2)
        b_rng = rng
    n2 = n * n
    xs = np.linspace(h, 1.0 - h, n)
    idx = np.arange(n2).reshape(n, n)
    rows, cols, vals = [], [], []

    def add(r, c, w):
        r = np.asarray(r).ravel()
        rows.append(r)
        cols.append(np.asarray(c).ravel())
        vals.append(np.broadcast_to(np.asarray(w, dtype=float), r.shape))

    d = eps / h**2
    # diffusion: symmetric 4-neighbor coupling with Dirichlet exterior
    for a_, b_ in ((idx[:-1, :], idx[1:, :]), (idx[:, :-1], idx[:, 1:])):
        add(a_, b_, -d)
        add(b_, a_, -d)
        add(a_, a_, d)
        add(b_, b_, d)
    # advection: face-normal velocity w > 0 means flux from a_ to b_
    uy = amp * np.sin(2.0 * np.pi * xs + phase_y)  # u(y) on x-direction faces
    vx = amp * np.sin(2.0 * np.pi * xs + phase_x)  # v(x) on y-direction faces
    for a_, b_, w in (
        (idx[:-1, :], idx[1:, :], np.broadcast_to(uy, (n - 1, n))),
        (idx[:, :-1], idx[:, 1:], np.broadcast_to(vx.reshape(-1, 1), (n, n - 1))),
    ):
        w = w / h
        pos, neg = w > 0, w < 0
        add(a_[pos], a_[pos], w[pos])  # outflow through a_'s face
        add(b_[pos], a_[pos], -w[pos])  # inflow into b_ from a_
        add(b_[neg], b_[neg], -w[neg])  # outflow through b_'s face
        add(a_[neg], b_[neg], w[neg])  # inflow into a_ from b_
    # boundary faces: free outflow adds to the diagonal, Dirichlet inflow (c=0
    # outside) adds nothing; missing these leaves rows that lose mass nowhere
    add(idx[0, :], idx[0, :], np.maximum(-uy, 0) / h)  # west edge, outward if u < 0
    add(idx[-1, :], idx[-1, :], np.maximum(uy, 0) / h)  # east edge, outward if u > 0
    add(idx[:, 0], idx[:, 0], np.maximum(-vx, 0) / h)  # south edge, outward if v < 0
    add(idx[:, -1], idx[:, -1], np.maximum(vx, 0) / h)  # north edge, outward if v > 0
    a = sp.coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n2, n2),
    )
    b = b_rng.standard_normal(n2)
    return a.tocsr(), b


_BUILDERS = {
    "poisson_2d": _poisson_2d,
    "implicit_heat_2d": _implicit_heat_2d,
    "advection_diffusion_2d": _advection_diffusion_2d,
}


def build_problem(name, n=64, rng=None):
    a, b = _BUILDERS[name](n, rng=rng)
    if rng is not None:
        # Unknown symmetric permutation of the unknowns: identical spectrum
        # and solution up to relabeling (honest Krylov counts are unchanged),
        # but probing a few columns no longer reveals a translation-invariant
        # stencil or a fittable coefficient field.
        p = rng.permutation(a.shape[0])
        a = a[p, :][:, p].tocsr()
        b = b[p]
    info = {
        "name": name,
        "spd": name != "advection_diffusion_2d",
        "n": n,
        "tol": TOL,
        "max_matvecs": MAX_MATVECS,
    }
    return a, b, info


# ---------------------------------------------------------------------------
# Matvec-only view with a closure-held counter
# ---------------------------------------------------------------------------
def make_view(a_sparse):
    state = {"matvecs": 0}

    class _MatvecView:
        """Counted matvec access to a sparse matrix. Entries are not exposed."""

        def __init__(self):
            self.shape = a_sparse.shape
            self.dtype = a_sparse.dtype

        @property
        def matvecs(self):
            return state["matvecs"]

        def matvec(self, v):
            v = np.asarray(v)
            if v.ndim != 1 or v.shape[0] != self.shape[1]:
                raise ValueError("matvec expects a 1-D vector of length n")
            state["matvecs"] += 1
            return a_sparse @ v

        def __matmul__(self, v):
            return self.matvec(v)

        dot = matvec

        def diagonal(self):
            return a_sparse.diagonal()

    return _MatvecView(), state


# ---------------------------------------------------------------------------
# Trusted baseline: a deliberate mirror of the seed solvers in
# initial_program.py (unpreconditioned CG / GMRES(30)), so the seed scores 1.0.
# ---------------------------------------------------------------------------
def _baseline_cg(a, b, tol, max_matvecs):
    x = np.zeros_like(b)
    bnorm = float(np.linalg.norm(b))
    r = b - a @ x
    p = r.copy()
    rz = float(r @ r)
    while a.matvecs <= max_matvecs:
        if float(np.linalg.norm(r)) <= tol * bnorm:
            if float(np.linalg.norm(b - a @ x)) <= tol * bnorm:
                return x
            r = b - a @ x
            p = r.copy()
            rz = float(r @ r)
        ap = a @ p
        alpha = rz / float(p @ ap)
        x = x + alpha * p
        r = r - alpha * ap
        rz_new = float(r @ r)
        p = r + (rz_new / rz) * p
        rz = rz_new
    return x


def _baseline_gmres(a, b, tol, max_matvecs, restart=30):
    x = np.zeros_like(b)
    bnorm = float(np.linalg.norm(b))
    while a.matvecs <= max_matvecs:
        r = b - a @ x
        beta = float(np.linalg.norm(r))
        if beta <= tol * bnorm:
            if float(np.linalg.norm(b - a @ x)) <= tol * bnorm:
                return x
        v = np.zeros((restart + 1, b.size))
        h = np.zeros((restart + 1, restart))
        v[0] = r / beta
        g = np.zeros(restart + 1)
        g[0] = beta
        m = restart
        for j in range(restart):
            w = a @ v[j]
            for i in range(j + 1):
                h[i, j] = float(v[i] @ w)
                w = w - h[i, j] * v[i]
            hj = float(np.linalg.norm(w))
            h[j + 1, j] = hj
            if hj < 1e-13 or a.matvecs > max_matvecs:
                m = j + 1
                break
            v[j + 1] = w / hj
        y = np.linalg.lstsq(h[: m + 1, :m], g[: m + 1], rcond=None)[0]
        x = x + v[:m].T @ y
    return x


def trusted_baseline_matvecs(a_sparse, b, info):
    view, state = make_view(a_sparse)
    if info["spd"]:
        _baseline_cg(view, b, info["tol"], info["max_matvecs"])
    else:
        _baseline_gmres(view, b, info["tol"], info["max_matvecs"])
    return state["matvecs"]


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
def _load_module(program_path):
    spec = importlib.util.spec_from_file_location("candidate_program", program_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run_once(module, a_sp, b, info):
    """Run the candidate once on one instance; returns (ratio, ok, detail)."""
    base_mv = trusted_baseline_matvecs(a_sp, b, info)
    view, state = make_view(a_sp)
    t0 = time.perf_counter()
    err = None
    try:
        x = np.asarray(module.solve(view, b, info), dtype=float)
    except Exception as exc:  # candidate code may raise anything
        x, err = None, f"{type(exc).__name__}: {exc}"[:200]
    dt = time.perf_counter() - t0
    cand_mv = state["matvecs"]
    if err is None and (x.shape != b.shape or not np.all(np.isfinite(x))):
        err, x = "invalid solution vector", None
    if x is not None:
        res = float(np.linalg.norm(b - a_sp @ x)) / (float(np.linalg.norm(b)) or 1.0)
    else:
        res = float("inf")
    ok = (
        err is None
        and res <= info["tol"]
        and MIN_MATVECS[info["name"]] <= cand_mv <= info["max_matvecs"]
    )
    ratio = min(max(base_mv / max(cand_mv, 1), FAIL_PENALTY), MAX_SPEEDUP) if ok else FAIL_PENALTY
    detail = f"base={base_mv} cand={cand_mv} res={res:.1e} t={dt:.2f}s" + (
        f" err={err}" if err else ""
    )
    return ratio, ok, detail


def score_program(program_path, n=64, instances=2):
    """Score a candidate program on randomized instances of the three problems.

    Instances are drawn fresh (grid jitter, coefficient fields, right-hand
    sides); the candidate runs on `instances` independent draws per problem
    and must pass the residual gate on every one. The per-problem speedup is
    the worst of the draws, and combined_score is their geometric mean.
    Returns (metrics, artifacts).
    """
    module = _load_module(program_path)
    ratios, metrics, artifacts = [], {}, {}
    valid = 1.0
    for name in PROBLEMS:
        worst, details = float("inf"), []
        for _ in range(instances):
            rng = np.random.default_rng()
            n_i = int(rng.integers(n - 6, n + 7))
            a_sp, b, info = build_problem(name, n_i, rng=rng)
            ratio, ok, detail = _run_once(module, a_sp, b, info)
            worst = min(worst, ratio)
            details.append(detail)
            if not ok:
                valid = 0.0
        metrics[f"{name}_speedup"] = worst
        ratios.append(worst)
        artifacts[name] = " | ".join(details)
    metrics["combined_score"] = float(np.exp(np.mean(np.log(ratios))))
    metrics["valid"] = valid
    return metrics, artifacts


def evaluate(program_path):
    """OpenEvolve entry point."""
    metrics, artifacts = score_program(program_path)
    try:
        from openevolve.evaluation_result import EvaluationResult

        return EvaluationResult(metrics=metrics, artifacts=artifacts)
    except ImportError:  # used outside openevolve (tests, heldout_check.py)
        return metrics
