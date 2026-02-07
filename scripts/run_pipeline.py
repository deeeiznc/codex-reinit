#!/usr/bin/env python3
"""Run the full ROF denoising pipeline and export artifacts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from rof_denoising import (  # noqa: E402
    gradient_descent,
    grad2d,
    mse,
    objective,
    rescale,
    scipy_baseline,
)


def _save_image(path: Path, image: np.ndarray, cmap: str = "gray") -> None:
    plt.figure(figsize=(5, 5))
    plt.imshow(np.clip(image, 0.0, 1.0), cmap=cmap)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def _save_three_panel(
    path: Path,
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    title_a: str,
    title_b: str,
    title_c: str,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, img, title in zip(axes, (a, b, c), (title_a, title_b, title_c), strict=True):
        ax.imshow(np.clip(img, 0.0, 1.0), cmap="gray")
        ax.set_title(title)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _save_grad_components(path: Path, gx: np.ndarray, title_prefix: str) -> None:
    gx_row = gx[..., 0]
    gx_col = gx[..., 1]
    gx_norm = np.sqrt(np.sum(gx * gx, axis=-1))

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    im0 = axes[0].imshow(gx_row, cmap="coolwarm")
    axes[0].set_title(f"{title_prefix} grad rows")
    axes[0].axis("off")
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    im1 = axes[1].imshow(gx_col, cmap="coolwarm")
    axes[1].set_title(f"{title_prefix} grad cols")
    axes[1].axis("off")
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    im2 = axes[2].imshow(gx_norm, cmap="magma")
    axes[2].set_title(f"{title_prefix} ||G||")
    axes[2].axis("off")
    fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _save_objective_history(path: Path, history: np.ndarray) -> None:
    plt.figure(figsize=(7, 4))
    plt.plot(history, linewidth=1.8)
    plt.xlabel("Iteration")
    plt.ylabel("Objective J(x)")
    plt.title("Gradient Descent Objective Trend")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def _save_lambda_curve(path: Path, lambdas: np.ndarray, mses: np.ndarray, best_idx: int) -> None:
    plt.figure(figsize=(7, 4))
    plt.plot(lambdas, mses, marker="o", linewidth=1.4, markersize=4)
    plt.scatter([lambdas[best_idx]], [mses[best_idx]], c="red", s=60, label="Best lambda")
    plt.xlabel("lambda")
    plt.ylabel("MSE(denoised, clean)")
    plt.title("Lambda Sweep")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def _write_report(path: Path, metrics: dict[str, Any]) -> None:
    lines: list[str] = []
    lines.append("# ROF Denoising Lab Report")
    lines.append("")
    lines.append("## Setup")
    lines.append(f"- Image: `{metrics['image_path']}`")
    lines.append(f"- Shape: `{metrics['shape']}`")
    lines.append(f"- Noise: Gaussian mean 0, sigma {metrics['sigma']}, seed {metrics['seed']}")
    lines.append(
        f"- Optimization defaults: lambda={metrics['lambda_default']}, epsilon={metrics['epsilon']}, max_iter={metrics['max_iter']}"
    )
    lines.append("")

    lines.append("## Task 5 Observation (`Gx` on clean image)")
    lines.append(
        "- Gradient components mostly highlight edges and transitions, while smooth regions stay close to zero."
    )
    lines.append(
        f"- Mean ||Gx||: `{metrics['clean_grad_norm_mean']:.6f}`, std ||Gx||: `{metrics['clean_grad_norm_std']:.6f}`."
    )
    lines.append("")

    lines.append("## Task 7 Observation (`Gy` on noisy image)")
    lines.append(
        "- The noisy image shows stronger high-frequency gradients, visible as a denser and grainier gradient norm map."
    )
    lines.append(
        f"- Mean ||Gy||: `{metrics['noisy_grad_norm_mean']:.6f}` (increase of `{metrics['noisy_vs_clean_grad_mean_ratio']:.3f}x` over clean)."
    )
    lines.append("")

    lines.append("## Task 9 Observation (Objective through iterations)")
    lines.append(
        f"- Objective drops from `{metrics['gd_obj_start']:.6f}` to `{metrics['gd_obj_end']:.6f}` over `{metrics['gd_n_iter']}` iterations."
    )
    lines.append(
        f"- Monotonic non-increase check: `{metrics['gd_objective_nonincreasing']}`."
    )
    lines.append("")

    lines.append("## Task 10 MSE Comparison")
    lines.append(f"- MSE(noisy, clean) = `{metrics['mse_noisy_clean']:.8f}`")
    lines.append(f"- MSE(denoised, clean) = `{metrics['mse_denoised_clean']:.8f}`")
    lines.append(
        f"- Relative improvement = `{metrics['mse_improvement_percent']:.2f}%` (positive means denoising helped)."
    )
    lines.append("")

    lines.append("## Task 11 Lambda Sweep")
    lines.append(
        f"- Sweep range: `{metrics['lambda_min']}` to `{metrics['lambda_max']}` over `{metrics['lambda_count']}` values."
    )
    lines.append(
        f"- Best lambda by MSE: `{metrics['lambda_best']:.6f}` with MSE `{metrics['lambda_best_mse']:.8f}`."
    )
    lines.append(
        "- Typical behavior: very small lambda under-regularizes (residual noise), very large lambda over-smooths details."
    )
    lines.append("")

    lines.append("## Task 12 GD vs SciPy (`minimize`)")
    lines.append("| Method | Time (s) | Iterations | Final objective | Final MSE |")
    lines.append("|---|---:|---:|---:|---:|")
    lines.append(
        f"| Gradient descent | {metrics['gd_time_sec']:.4f} | {metrics['gd_n_iter']} | {metrics['gd_obj_end']:.6f} | {metrics['mse_denoised_clean']:.8f} |"
    )
    lines.append(
        f"| SciPy L-BFGS-B | {metrics['scipy_time_sec']:.4f} | {metrics['scipy_n_iter']} | {metrics['scipy_obj_end']:.6f} | {metrics['mse_scipy_clean']:.8f} |"
    )
    lines.append("")
    lines.append(
        f"- SciPy success: `{metrics['scipy_success']}`. Message: `{metrics['scipy_message']}`."
    )
    lines.append(
        "- Both methods optimize the same objective; runtime and final values may differ due to line-search and quasi-Newton curvature updates."
    )
    lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ROF denoising pipeline")
    parser.add_argument(
        "--image-path",
        type=Path,
        default=ROOT / "lena.jpg",
        help="Input grayscale image path",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs",
        help="Directory to save artifacts",
    )
    parser.add_argument("--lam", type=float, default=0.05, help="Regularization parameter")
    parser.add_argument("--epsilon", type=float, default=1e-6, help="Smooth TV epsilon")
    parser.add_argument("--sigma", type=float, default=0.1, help="Gaussian noise std dev")
    parser.add_argument("--seed", type=int, default=0, help="Noise RNG seed")
    parser.add_argument("--max-iter", type=int, default=2000, help="GD max iterations")
    parser.add_argument("--tol-rel-obj", type=float, default=1e-8, help="GD relative objective tolerance")
    parser.add_argument("--tol-step", type=float, default=1e-6, help="GD relative step tolerance")
    parser.add_argument("--sweep-max-iter", type=int, default=250, help="GD max iterations per lambda in sweep")
    parser.add_argument("--lambda-min", type=float, default=0.005, help="Minimum lambda in sweep")
    parser.add_argument("--lambda-max", type=float, default=0.2, help="Maximum lambda in sweep")
    parser.add_argument("--lambda-count", type=int, default=20, help="Number of lambdas in sweep")
    parser.add_argument("--scipy-max-iter", type=int, default=2000, help="SciPy max iterations")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    image = Image.open(args.image_path).convert("L")
    clean_u8 = np.asarray(image, dtype=np.float64)
    clean = rescale(clean_u8)

    gx_clean = grad2d(clean)
    gx_clean_norm = np.sqrt(np.sum(gx_clean * gx_clean, axis=-1))
    _save_grad_components(args.output_dir / "clean_grad_components.png", gx_clean, "Clean")
    _save_image(args.output_dir / "clean_grad_norm.png", gx_clean_norm / (np.max(gx_clean_norm) + 1e-12), cmap="magma")

    rng = np.random.default_rng(args.seed)
    noise = rng.normal(loc=0.0, scale=args.sigma, size=clean.shape)
    noisy = clean + noise

    _save_three_panel(
        args.output_dir / "clean_noisy_comparison.png",
        clean,
        noisy,
        np.clip(noisy, 0.0, 1.0),
        "Clean",
        "Noisy (raw)",
        "Noisy (clipped)",
    )

    gy_noisy = grad2d(noisy)
    gy_noisy_norm = np.sqrt(np.sum(gy_noisy * gy_noisy, axis=-1))
    _save_grad_components(args.output_dir / "noisy_grad_components.png", gy_noisy, "Noisy")
    _save_image(args.output_dir / "noisy_grad_norm.png", gy_noisy_norm / (np.max(gy_noisy_norm) + 1e-12), cmap="magma")

    x0 = noisy.copy()
    t0 = perf_counter()
    gd = gradient_descent(
        x0=x0,
        y=noisy,
        lam=args.lam,
        epsilon=args.epsilon,
        max_iter=args.max_iter,
        tol_rel_obj=args.tol_rel_obj,
        tol_step=args.tol_step,
        step_size=None,
        backtracking=True,
    )
    gd_time = perf_counter() - t0
    denoised = gd["x"]

    _save_three_panel(
        args.output_dir / "denoising_result.png",
        clean,
        noisy,
        denoised,
        "Clean",
        "Noisy",
        "Denoised (GD)",
    )
    _save_image(args.output_dir / "denoised_gd.png", denoised)
    _save_objective_history(args.output_dir / "objective_history.png", gd["obj_history"])

    mse_noisy_clean = mse(noisy, clean)
    mse_denoised_clean = mse(denoised, clean)
    mse_improvement_percent = 100.0 * (mse_noisy_clean - mse_denoised_clean) / mse_noisy_clean

    lambdas = np.linspace(args.lambda_min, args.lambda_max, args.lambda_count)
    lambda_mses: list[float] = []
    for lam in lambdas:
        gd_l = gradient_descent(
            x0=noisy,
            y=noisy,
            lam=float(lam),
            epsilon=args.epsilon,
            max_iter=args.sweep_max_iter,
            tol_rel_obj=args.tol_rel_obj,
            tol_step=args.tol_step,
            step_size=None,
            backtracking=True,
        )
        lambda_mses.append(mse(gd_l["x"], clean))
    lambda_mses_arr = np.asarray(lambda_mses, dtype=np.float64)
    best_idx = int(np.argmin(lambda_mses_arr))
    _save_lambda_curve(args.output_dir / "lambda_sweep.png", lambdas, lambda_mses_arr, best_idx)

    scipy = scipy_baseline(
        x0=x0,
        y=noisy,
        lam=args.lam,
        epsilon=args.epsilon,
        max_iter=args.scipy_max_iter,
    )
    scipy_x = scipy["x"]
    scipy_obj_end = objective(scipy_x, noisy, args.lam, args.epsilon)
    mse_scipy_clean = mse(scipy_x, clean)
    _save_image(args.output_dir / "denoised_scipy.png", scipy_x)

    obj_history = gd["obj_history"]
    obj_diffs = np.diff(obj_history)
    gd_noninc = bool(np.all(obj_diffs <= 1e-10))

    metrics: dict[str, Any] = {
        "image_path": str(args.image_path),
        "shape": [int(clean.shape[0]), int(clean.shape[1])],
        "sigma": float(args.sigma),
        "seed": int(args.seed),
        "lambda_default": float(args.lam),
        "epsilon": float(args.epsilon),
        "max_iter": int(args.max_iter),
        "clean_grad_norm_mean": float(np.mean(gx_clean_norm)),
        "clean_grad_norm_std": float(np.std(gx_clean_norm)),
        "noisy_grad_norm_mean": float(np.mean(gy_noisy_norm)),
        "noisy_grad_norm_std": float(np.std(gy_noisy_norm)),
        "noisy_vs_clean_grad_mean_ratio": float(np.mean(gy_noisy_norm) / (np.mean(gx_clean_norm) + 1e-12)),
        "gd_obj_start": float(obj_history[0]),
        "gd_obj_end": float(obj_history[-1]),
        "gd_n_iter": int(gd["n_iter"]),
        "gd_converged": bool(gd["converged"]),
        "gd_step_size_final": float(gd["step_size"]),
        "gd_backtracking_count": int(gd["backtracking_count"]),
        "gd_time_sec": float(gd_time),
        "gd_objective_nonincreasing": gd_noninc,
        "mse_noisy_clean": float(mse_noisy_clean),
        "mse_denoised_clean": float(mse_denoised_clean),
        "mse_improvement_percent": float(mse_improvement_percent),
        "lambda_min": float(args.lambda_min),
        "lambda_max": float(args.lambda_max),
        "lambda_count": int(args.lambda_count),
        "lambda_values": [float(v) for v in lambdas],
        "lambda_mse_values": [float(v) for v in lambda_mses_arr],
        "lambda_best": float(lambdas[best_idx]),
        "lambda_best_mse": float(lambda_mses_arr[best_idx]),
        "scipy_obj_end": float(scipy_obj_end),
        "scipy_n_iter": int(scipy["n_iter"]),
        "scipy_success": bool(scipy["success"]),
        "scipy_message": str(scipy["message"]),
        "scipy_time_sec": float(scipy["time_sec"]),
        "mse_scipy_clean": float(mse_scipy_clean),
    }

    metrics_path = args.output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    _write_report(args.output_dir / "report.md", metrics)

    print("Pipeline complete.")
    print(f"Artifacts written to: {args.output_dir}")
    print(f"MSE noisy vs clean: {mse_noisy_clean:.8f}")
    print(f"MSE denoised (GD) vs clean: {mse_denoised_clean:.8f}")
    print(f"MSE denoised (SciPy) vs clean: {mse_scipy_clean:.8f}")


if __name__ == "__main__":
    main()
