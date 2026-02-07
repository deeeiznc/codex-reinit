"""ROF denoising utilities with smooth TV regularization."""

from __future__ import annotations

from time import perf_counter
from typing import Any

import numpy as np

try:
    from scipy.optimize import minimize
except Exception:  # pragma: no cover - handled at runtime by scipy_baseline
    minimize = None


def _as_float64_image(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D grayscale image, got shape={arr.shape}")
    return arr


def rescale(img: np.ndarray) -> np.ndarray:
    """Rescale an image to [0, 1] as float64."""
    x = _as_float64_image(img)
    x_min = float(np.min(x))
    x_max = float(np.max(x))
    if np.isclose(x_max, x_min):
        return np.zeros_like(x, dtype=np.float64)
    return (x - x_min) / (x_max - x_min)


def grad2d(x: np.ndarray) -> np.ndarray:
    """Periodic discrete differences with output shape (M, N, 2)."""
    x = _as_float64_image(x)
    diff_rows = x - np.roll(x, shift=1, axis=0)
    diff_cols = x - np.roll(x, shift=1, axis=1)
    return np.stack((diff_rows, diff_cols), axis=-1)


def smooth_tv(x: np.ndarray, epsilon: float) -> float:
    """Smooth total variation: sum sqrt(epsilon + ||Gx||^2)."""
    if epsilon <= 0:
        raise ValueError("epsilon must be strictly positive.")
    g = grad2d(x)
    sq_norm = np.sum(g * g, axis=-1)
    return float(np.sum(np.sqrt(epsilon + sq_norm)))


def grad_smooth_tv(x: np.ndarray, epsilon: float) -> np.ndarray:
    """Gradient of smooth total variation with periodic boundaries."""
    if epsilon <= 0:
        raise ValueError("epsilon must be strictly positive.")
    g = grad2d(x)
    sq_norm = np.sum(g * g, axis=-1)
    denom = np.sqrt(epsilon + sq_norm)
    z = -g / denom[..., None]
    z1 = z[..., 0]
    z2 = z[..., 1]
    return np.roll(z1, shift=-1, axis=0) - z1 + np.roll(z2, shift=-1, axis=1) - z2


def objective(x: np.ndarray, y: np.ndarray, lam: float, epsilon: float) -> float:
    """Objective J(x) = 0.5||x-y||^2 + lam * TV_eps(x)."""
    if lam <= 0:
        raise ValueError("lam must be strictly positive.")
    x = _as_float64_image(x)
    y = _as_float64_image(y)
    if x.shape != y.shape:
        raise ValueError(f"Shape mismatch: x={x.shape}, y={y.shape}")
    data_term = 0.5 * np.sum((x - y) ** 2)
    return float(data_term + lam * smooth_tv(x, epsilon))


def grad_objective(x: np.ndarray, y: np.ndarray, lam: float, epsilon: float) -> np.ndarray:
    """Gradient of J."""
    if lam <= 0:
        raise ValueError("lam must be strictly positive.")
    x = _as_float64_image(x)
    y = _as_float64_image(y)
    if x.shape != y.shape:
        raise ValueError(f"Shape mismatch: x={x.shape}, y={y.shape}")
    return (x - y) + lam * grad_smooth_tv(x, epsilon)


def gradient_descent(
    x0: np.ndarray,
    y: np.ndarray,
    lam: float,
    epsilon: float,
    max_iter: int = 2000,
    tol_rel_obj: float = 1e-8,
    tol_step: float = 1e-6,
    step_size: float | None = None,
    backtracking: bool = True,
) -> dict[str, Any]:
    """Gradient descent solver for the smooth ROF objective."""
    if max_iter <= 0:
        raise ValueError("max_iter must be positive.")
    if tol_rel_obj <= 0 or tol_step <= 0:
        raise ValueError("tol_rel_obj and tol_step must be positive.")

    x = _as_float64_image(x0).copy()
    y = _as_float64_image(y)
    if x.shape != y.shape:
        raise ValueError(f"Shape mismatch: x0={x.shape}, y={y.shape}")

    lipschitz_upper = 1.0 + 8.0 * lam / np.sqrt(epsilon)
    alpha = step_size if step_size is not None else 0.95 / lipschitz_upper
    if alpha <= 0:
        raise ValueError("step_size must be positive.")

    min_step = 1e-16
    obj = objective(x, y, lam, epsilon)
    obj_history: list[float] = [obj]
    converged = False
    backtracking_triggered = 0

    for _ in range(max_iter):
        grad = grad_objective(x, y, lam, epsilon)
        trial_alpha = alpha

        while True:
            x_new = x - trial_alpha * grad
            obj_new = objective(x_new, y, lam, epsilon)
            if not backtracking or obj_new <= obj or trial_alpha <= min_step:
                break
            trial_alpha *= 0.5
            backtracking_triggered += 1

        if backtracking and obj_new > obj:
            # Could not find a decreasing step; terminate safely.
            break

        step_norm = np.linalg.norm(x_new - x)
        x_norm = max(1.0, np.linalg.norm(x))
        rel_step = float(step_norm / x_norm)
        rel_obj = float(abs(obj - obj_new) / max(1.0, abs(obj)))

        x = x_new
        obj = obj_new
        alpha = trial_alpha
        obj_history.append(obj)

        if rel_obj < tol_rel_obj or rel_step < tol_step:
            converged = True
            break

    return {
        "x": x,
        "obj_history": np.asarray(obj_history, dtype=np.float64),
        "n_iter": len(obj_history) - 1,
        "converged": converged,
        "step_size": float(alpha),
        "lipschitz_upper": float(lipschitz_upper),
        "backtracking_count": int(backtracking_triggered),
    }


def mse(x_hat: np.ndarray, x_true: np.ndarray) -> float:
    """Mean squared error."""
    x_hat = _as_float64_image(x_hat)
    x_true = _as_float64_image(x_true)
    if x_hat.shape != x_true.shape:
        raise ValueError(f"Shape mismatch: x_hat={x_hat.shape}, x_true={x_true.shape}")
    return float(np.mean((x_hat - x_true) ** 2))


def scipy_baseline(
    x0: np.ndarray,
    y: np.ndarray,
    lam: float,
    epsilon: float,
    max_iter: int = 2000,
) -> dict[str, Any]:
    """L-BFGS-B baseline using SciPy with exact gradient."""
    if minimize is None:
        raise RuntimeError("SciPy is not available. Install scipy to use scipy_baseline.")

    x0 = _as_float64_image(x0)
    y = _as_float64_image(y)
    if x0.shape != y.shape:
        raise ValueError(f"Shape mismatch: x0={x0.shape}, y={y.shape}")

    shape = x0.shape
    x0_vec = x0.ravel()

    def fun(v: np.ndarray) -> float:
        return objective(v.reshape(shape), y, lam, epsilon)

    def jac(v: np.ndarray) -> np.ndarray:
        return grad_objective(v.reshape(shape), y, lam, epsilon).ravel()

    t0 = perf_counter()
    result = minimize(
        fun=fun,
        x0=x0_vec,
        jac=jac,
        method="L-BFGS-B",
        options={"maxiter": int(max_iter), "ftol": 1e-12, "gtol": 1e-8},
    )
    elapsed = perf_counter() - t0

    x_opt = result.x.reshape(shape)
    return {
        "x": x_opt,
        "objective": float(result.fun),
        "n_iter": int(getattr(result, "nit", 0)),
        "success": bool(result.success),
        "message": str(result.message),
        "time_sec": float(elapsed),
    }
