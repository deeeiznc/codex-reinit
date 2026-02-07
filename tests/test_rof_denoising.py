from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from rof_denoising import (  # noqa: E402
    gradient_descent,
    grad2d,
    grad_smooth_tv,
    objective,
    mse,
    rescale,
    scipy_baseline,
)


class TestRofDenoising(unittest.TestCase):
    def test_grad2d_periodic_boundary(self) -> None:
        x = np.array([[1.0, 2.0], [3.0, 4.0]])
        g = grad2d(x)
        expected_rows = np.array([[-2.0, -2.0], [2.0, 2.0]])
        expected_cols = np.array([[-1.0, 1.0], [-1.0, 1.0]])
        self.assertEqual(g.shape, (2, 2, 2))
        np.testing.assert_allclose(g[..., 0], expected_rows, atol=0.0)
        np.testing.assert_allclose(g[..., 1], expected_cols, atol=0.0)

    def test_grad2d_constant_is_zero(self) -> None:
        x = np.full((8, 7), 3.14, dtype=np.float64)
        g = grad2d(x)
        np.testing.assert_allclose(g, 0.0, atol=0.0)

    def test_grad_smooth_tv_shape_and_finite(self) -> None:
        rng = np.random.default_rng(42)
        x = rng.normal(size=(15, 17))
        grad_tv = grad_smooth_tv(x, epsilon=1e-6)
        self.assertEqual(grad_tv.shape, x.shape)
        self.assertTrue(np.isfinite(grad_tv).all())

    def test_gradient_descent_objective_nonincrease(self) -> None:
        rng = np.random.default_rng(1)
        y = rng.normal(size=(32, 32))
        x0 = y.copy()
        result = gradient_descent(
            x0=x0,
            y=y,
            lam=0.05,
            epsilon=1e-6,
            max_iter=120,
            tol_rel_obj=1e-10,
            tol_step=1e-8,
            backtracking=True,
        )
        obj_hist = result["obj_history"]
        self.assertGreaterEqual(len(obj_hist), 2)
        self.assertTrue(np.all(np.diff(obj_hist) <= 1e-10))

    def test_lena_denoised_mse_beats_noisy(self) -> None:
        image_path = ROOT / "lena.jpg"
        clean_u8 = np.asarray(Image.open(image_path).convert("L"), dtype=np.float64)
        clean = rescale(clean_u8)
        rng = np.random.default_rng(0)
        noisy = clean + rng.normal(0.0, 0.1, size=clean.shape)

        result = gradient_descent(
            x0=noisy,
            y=noisy,
            lam=0.05,
            epsilon=1e-6,
            max_iter=160,
            tol_rel_obj=1e-8,
            tol_step=1e-6,
            backtracking=True,
        )
        denoised = result["x"]
        self.assertLess(mse(denoised, clean), mse(noisy, clean))

    def test_scipy_baseline_close_to_gradient_descent(self) -> None:
        image_path = ROOT / "lena.jpg"
        clean_u8 = np.asarray(Image.open(image_path).convert("L"), dtype=np.float64)
        clean = rescale(clean_u8)
        clean_small = clean[::8, ::8]
        rng = np.random.default_rng(0)
        noisy_small = clean_small + rng.normal(0.0, 0.1, size=clean_small.shape)
        lam = 0.05
        eps = 1e-6

        gd = gradient_descent(
            x0=noisy_small,
            y=noisy_small,
            lam=lam,
            epsilon=eps,
            max_iter=1000,
            tol_rel_obj=1e-9,
            tol_step=1e-7,
            backtracking=True,
        )
        gd_obj = objective(gd["x"], noisy_small, lam, eps)

        scipy_res = scipy_baseline(
            x0=noisy_small,
            y=noisy_small,
            lam=lam,
            epsilon=eps,
            max_iter=300,
        )
        scipy_obj = objective(scipy_res["x"], noisy_small, lam, eps)

        rel_gap = abs(gd_obj - scipy_obj) / max(1.0, abs(scipy_obj))
        self.assertTrue(np.isfinite(rel_gap))
        self.assertLess(rel_gap, 1e-2)

    def test_pipeline_smoke_generates_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir) / "outputs"
            cmd = [
                sys.executable,
                str(ROOT / "scripts" / "run_pipeline.py"),
                "--output-dir",
                str(out_dir),
                "--max-iter",
                "120",
                "--sweep-max-iter",
                "60",
                "--lambda-count",
                "6",
                "--scipy-max-iter",
                "120",
            ]
            subprocess.run(cmd, check=True, cwd=ROOT)

            expected_files = [
                out_dir / "clean_grad_components.png",
                out_dir / "clean_noisy_comparison.png",
                out_dir / "noisy_grad_norm.png",
                out_dir / "objective_history.png",
                out_dir / "lambda_sweep.png",
                out_dir / "metrics.json",
                out_dir / "report.md",
            ]
            for path in expected_files:
                self.assertTrue(path.exists(), f"Missing artifact: {path}")

            metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
            self.assertIn("mse_noisy_clean", metrics)
            self.assertIn("mse_denoised_clean", metrics)
            self.assertLess(metrics["mse_denoised_clean"], metrics["mse_noisy_clean"])


if __name__ == "__main__":
    unittest.main()
