"""
ML-accelerated Krylov solvers for PDE linear systems (issue #190).

The evaluator (evaluator.py) builds three 2D PDE problems and exposes each
matrix through a matvec-only view, so the true cost of a solve is exactly the
number of matrix-vector products it consumes. Everything inside the
EVOLVE-BLOCK markers can be rewritten by evolution: the base Krylov solvers
and the solve() policy that chooses a solver, builds a preconditioner, and
adapts parameters.

Interface (see evaluator.py for the trusted side):

    solve(A, b, problem) -> x

      A        matvec-only matrix view: A @ v and A.matvec(v) (each counted),
               A.diagonal(), A.shape, A.dtype, A.matvecs (read-only count so far)
      b        right-hand side, 1-D float array
      problem  {"name": str, "spd": bool, "n": int, "tol": float,
                "max_matvecs": int}

The matrix entries are deliberately NOT exposed: only matvecs and the
diagonal. That keeps the iteration count an honest cost measure (no direct
factorization shortcut) and restricts preconditioners to what can be built
from the diagonal and matvecs (Jacobi, polynomial, ...).

The evaluator recomputes the true relative residual ||b - A x|| / ||b|| of the
returned x; it must be <= tol or the candidate scores the failure penalty on
that problem. Cheating is not an option: report honest iteration behavior.
"""

import numpy as np


# EVOLVE-BLOCK-START
def conjugate_gradient(A, b, tol=1e-8, max_matvecs=2000, precon=None, x0=None):
    """Conjugate Gradient for SPD systems, costed by counted matvecs.

    Uses the standard recurrence residual internally, and verifies with one
    explicit residual matvec before returning (recurrence and true residual
    can drift apart; the evaluator checks the true one).
    """
    x = np.zeros_like(b) if x0 is None else np.asarray(x0, dtype=float).copy()
    bnorm = float(np.linalg.norm(b))
    if bnorm == 0.0:
        return x
    r = b - A @ x
    z = precon(r) if precon is not None else r
    p = z.copy()
    rz = float(r @ z)
    while A.matvecs <= max_matvecs:
        if float(np.linalg.norm(r)) <= tol * bnorm:
            if float(np.linalg.norm(b - A @ x)) <= tol * bnorm:
                return x
            r = b - A @ x  # refresh the recurrence from the true residual
            z = precon(r) if precon is not None else r
            p = z.copy()
            rz = float(r @ z)
        ap = A @ p
        denom = float(p @ ap)
        if not np.isfinite(denom) or abs(denom) < 1e-300:
            return x  # breakdown; the evaluator's residual gate decides
        alpha = rz / denom
        x = x + alpha * p
        r = r - alpha * ap
        z = precon(r) if precon is not None else r
        rz_new = float(r @ z)
        if not np.isfinite(rz_new) or rz_new == 0.0:
            return x
        p = z + (rz_new / rz) * p
        rz = rz_new
    return x


def bicgstab(A, b, tol=1e-8, max_matvecs=2000, precon=None, x0=None):
    """BiCGStab for general (including nonsymmetric) systems, counted matvecs."""
    x = np.zeros_like(b) if x0 is None else np.asarray(x0, dtype=float).copy()
    bnorm = float(np.linalg.norm(b))
    if bnorm == 0.0:
        return x
    r = b - A @ x
    r0 = r.copy()
    rho = alpha = omega = 1.0
    v = np.zeros_like(b)
    p = np.zeros_like(b)
    while A.matvecs <= max_matvecs:
        if float(np.linalg.norm(r)) <= tol * bnorm:
            if float(np.linalg.norm(b - A @ x)) <= tol * bnorm:
                return x
            r = b - A @ x
            r0 = r.copy()
            rho = alpha = omega = 1.0
            v = np.zeros_like(b)
            p = np.zeros_like(b)
        rho_new = float(r0 @ r)
        if not np.isfinite(rho_new) or abs(rho_new) < 1e-300:
            return x
        beta = (rho_new / rho) * (alpha / omega)
        p = r + beta * (p - omega * v)
        ph = precon(p) if precon is not None else p
        v = A @ ph
        denom = float(r0 @ v)
        if not np.isfinite(denom) or abs(denom) < 1e-300:
            return x
        alpha = rho_new / denom
        s = r - alpha * v
        sh = precon(s) if precon is not None else s
        t = A @ sh
        tt = float(t @ t)
        if not np.isfinite(tt) or abs(tt) < 1e-300:
            return x
        omega = float(t @ s) / tt
        if not np.isfinite(omega) or abs(omega) < 1e-300:
            return x
        x = x + alpha * ph + omega * sh
        r = s - omega * t
        rho = rho_new
    return x


def gmres(A, b, tol=1e-8, max_matvecs=2000, restart=30, precon=None, x0=None):
    """Restarted GMRES with modified Gram-Schmidt Arnoldi, counted matvecs.

    The residual is checked at each restart cycle (no Givens tracking), which
    costs one extra matvec per cycle and is identical in the evaluator's
    trusted baseline, so speedup ratios stay comparable.
    """
    x = np.zeros_like(b) if x0 is None else np.asarray(x0, dtype=float).copy()
    bnorm = float(np.linalg.norm(b))
    if bnorm == 0.0:
        return x
    while A.matvecs <= max_matvecs:
        r = b - A @ x
        beta = float(np.linalg.norm(r))
        if beta <= tol * bnorm:
            if float(np.linalg.norm(b - A @ x)) <= tol * bnorm:
                return x
        v = np.zeros((restart + 1, b.size))
        h = np.zeros((restart + 1, restart))
        v[0] = r / beta
        g = np.zeros(restart + 1)
        g[0] = beta
        m = restart
        for j in range(restart):
            w = A @ v[j]
            for i in range(j + 1):
                h[i, j] = float(v[i] @ w)
                w = w - h[i, j] * v[i]
            hj = float(np.linalg.norm(w))
            h[j + 1, j] = hj
            if hj < 1e-13 or A.matvecs > max_matvecs:
                m = j + 1
                break
            v[j + 1] = w / hj
        y = np.linalg.lstsq(h[: m + 1, :m], g[: m + 1], rcond=None)[0]
        x = x + v[:m].T @ y
    return x


def make_preconditioner(A, problem):
    """Build a preconditioner r -> z (approximately solving M z = r).

    Seed: none (identity). The only matrix information available is the
    diagonal (A.diagonal()) and matvecs (A @ v), so Jacobi-style and
    polynomial preconditioners are the natural targets; anything stronger
    needs entries the evaluator does not expose. Return None for no
    preconditioning.
    """
    return None


def solve(A, b, problem):
    """Solve A x = b for one of the evaluator's PDE problems. Returns x.

    Policy hooks worth evolving:
      * solver choice per problem: CG only for problem["spd"]; GMRES (restart
        length) vs BiCGStab for the nonsymmetric advection-diffusion case
      * make_preconditioner(): Jacobi from the diagonal where it varies,
        polynomial preconditioners from matvecs (their coefficients are
        genuinely learned components), scaled/filtered variants
      * parameters: tolerance scheduling, restart lengths, initial guesses
        from cheaper solves, matvec budget allocation
    The seed policy is the unpreconditioned baseline: CG for SPD problems,
    GMRES(30) otherwise, which scores exactly 1.0.
    """
    tol = problem["tol"]
    max_matvecs = problem["max_matvecs"]
    precon = make_preconditioner(A, problem)
    if problem["spd"]:
        return conjugate_gradient(A, b, tol=tol, max_matvecs=max_matvecs, precon=precon)
    return gmres(A, b, tol=tol, max_matvecs=max_matvecs, restart=30, precon=precon)


# EVOLVE-BLOCK-END
