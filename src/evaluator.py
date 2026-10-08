"""
src/evaluator.py
----------------
Loads saved models, evaluates on the test split, and produces:
  - MAE / MSE / RMSE / R² / MAPE table (all errors in kg)
  - Side-by-side model comparison
  - Within ±25 kg accuracy check
  - Scatter + residual plots (PNG)
  - Prediction CSV
  - Text comparison report
"""

import os
import csv
import numpy as np

from src.data_loader      import load_dataset, discover_labelled_images
from src.regression_model import RegressionModel
from src.cnn_model        import CNNModel
from src.metrics          import (
    compute_all, print_metrics, compare_models, within_tolerance
)


class Evaluator:

    def __init__(self, data_dir: str = "data/", output_dir: str = "outputs/",
                 max_total: int = None):
        self.data_dir   = data_dir
        self.output_dir = output_dir
        self.max_total  = max_total
        self._ds        = None
        os.makedirs(output_dir, exist_ok=True)

    def _load(self):
        if self._ds is not None:
            return
        self._ds = load_dataset(self.data_dir, max_total=self.max_total)

    # ── Main evaluate ─────────────────────────────────────────────

    def evaluate(self, model: str = "both"):
        self._load()
        ds      = self._ds
        results = {}

        if model in ("regression", "both"):
            reg = RegressionModel(output_dir=self.output_dir)
            try:
                reg.load()
            except FileNotFoundError:
                print("  Regression model not found — training now…")
                reg.fit(ds["X_train_feat"], ds["y_train"])

            y_pred = reg.predict(ds["X_test_feat"])
            m      = compute_all(ds["y_test"], y_pred)
            print_metrics(m, "Regression")
            results["Regression"] = m
            self._save_csv(ds["y_test"], y_pred, "regression_predictions.csv")
            self._save_plots(ds["y_test"], y_pred, "regression",
                             weight_classes=ds.get("weight_classes"))
            self._accuracy_check(ds["y_test"], y_pred, "Regression")

        if model in ("cnn", "both"):
            cnn = CNNModel(output_dir=self.output_dir)
            try:
                cnn.load()
            except FileNotFoundError:
                print("  CNN model not found — training now…")
                cnn.fit(ds["X_train_img"], ds["y_train"],
                        X_val=ds["X_test_img"], y_val=ds["y_test"])

            y_pred = cnn.predict(ds["X_test_img"])
            m      = compute_all(ds["y_test"], y_pred)
            print_metrics(m, "CNN")
            results["CNN"] = m
            self._save_csv(ds["y_test"], y_pred, "cnn_predictions.csv")
            self._save_plots(ds["y_test"], y_pred, "cnn",
                             weight_classes=ds.get("weight_classes"))
            self._accuracy_check(ds["y_test"], y_pred, "CNN")

        if len(results) == 2:
            table = compare_models(results)
            self._save_report(results, table, ds.get("weight_classes", []))

    # ── Accuracy check ────────────────────────────────────────────

    def _accuracy_check(self, y_true, y_pred, name: str, tol_kg: float = 25.0):
        """
        Check what % of predictions land within ±tol_kg.
        25 kg is ~10% of a 250 kg animal — a reasonable field tolerance.
        """
        pct    = within_tolerance(y_true, y_pred, tol_kg)
        status = "✓ PASSED" if pct >= 70.0 else "✗ BELOW TARGET"
        print(f"  Within ±{tol_kg:.0f} kg: {pct:.1f}%  "
              f"(target ≥70%)  {status}\n")

    # ── CSV ───────────────────────────────────────────────────────

    def _save_csv(self, y_true, y_pred, filename: str):
        path = os.path.join(self.output_dir, filename)
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["actual_kg", "predicted_kg",
                        "abs_error_kg", "pct_error"])
            for yt, yp in zip(y_true, y_pred):
                ae = abs(yt - yp)
                pe = ae / (abs(yt) + 1e-6) * 100.0
                w.writerow([f"{yt:.1f}", f"{yp:.1f}",
                             f"{ae:.1f}", f"{pe:.2f}"])
        print(f"  Predictions → {path}")

    # ── Plots ─────────────────────────────────────────────────────

    def _save_plots(self, y_true, y_pred, prefix: str,
                    weight_classes=None):
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            print("  matplotlib not installed — skipping plots.")
            return

        fig, axes = plt.subplots(1, 3, figsize=(17, 5))
        fig.suptitle(f"{prefix.upper()} — Cattle Weight Estimation (kg)",
                     fontsize=13)

        ax1, ax2, ax3 = axes

        # ── Scatter: actual vs predicted ──────────────────────────
        lo = min(y_true.min(), y_pred.min()) * 0.95
        hi = max(y_true.max(), y_pred.max()) * 1.05
        ax1.scatter(y_true, y_pred, alpha=0.5, edgecolors="steelblue", s=30)
        ax1.plot([lo, hi], [lo, hi], "r--", lw=1.5, label="Perfect")
        ax1.set_xlim(lo, hi); ax1.set_ylim(lo, hi)
        ax1.set_xlabel("Actual Weight (kg)")
        ax1.set_ylabel("Predicted Weight (kg)")
        ax1.set_title("Actual vs Predicted")
        ax1.legend()

        # ── Residuals ─────────────────────────────────────────────
        res = y_pred - y_true
        ax2.scatter(y_pred, res, alpha=0.5, edgecolors="coral", s=30)
        ax2.axhline(0, color="red", linestyle="--", lw=1.5)
        ax2.set_xlabel("Predicted Weight (kg)")
        ax2.set_ylabel("Residual (kg)")
        ax2.set_title("Residual Plot")

        # ── Error distribution per weight class ───────────────────
        if weight_classes:
            class_mae = {}
            for wc in weight_classes:
                mask = y_true == wc
                if mask.sum() > 0:
                    class_mae[wc] = float(np.mean(np.abs(y_true[mask] - y_pred[mask])))
            if class_mae:
                labels = [f"{int(k)}kg" for k in sorted(class_mae)]
                values = [class_mae[k] for k in sorted(class_mae)]
                ax3.bar(labels, values, color="steelblue", alpha=0.7)
                ax3.set_xlabel("Weight Class")
                ax3.set_ylabel("MAE (kg)")
                ax3.set_title("MAE per Weight Class")
                ax3.tick_params(axis="x", rotation=45)
        else:
            ax3.hist(res, bins=30, color="steelblue", alpha=0.7, edgecolor="white")
            ax3.axvline(0, color="red", linestyle="--", lw=1.5)
            ax3.set_xlabel("Residual (kg)")
            ax3.set_ylabel("Count")
            ax3.set_title("Residual Distribution")

        plt.tight_layout()
        path = os.path.join(self.output_dir, f"{prefix}_evaluation.png")
        plt.savefig(path, dpi=120)
        plt.close()
        print(f"  Plot → {path}")

    # ── Report ────────────────────────────────────────────────────

    def _save_report(self, results: dict, table: str,
                     weight_classes: list):
        path = os.path.join(self.output_dir, "comparison_report.txt")
        wc_str = ", ".join(f"{int(w)}kg" for w in weight_classes) if weight_classes else "N/A"
        with open(path, "w", encoding="utf-8") as f:
            f.write("Cattle Weight Estimation — Model Comparison\n")
            f.write("=" * 55 + "\n")
            f.write("Dataset  : sadhliroomyprime/cattle-weight-detection-model-dataset-12k\n")
            f.write("Target   : live cattle weight (kg)\n")
            f.write(f"Classes  : {wc_str}\n\n")
            f.write(table.replace("◀", "<--") + "\n\n")
            for name, m in results.items():
                f.write(f"{name}\n" + "-" * 30 + "\n")
                units = {"MAE": "kg", "MSE": "kg²", "RMSE": "kg", "R2": "", "MAPE": "%"}
                for k, v in m.items():
                    f.write(f"  {k:<8}  {v:.4f} {units.get(k, '')}\n")
                f.write("\n")
            names = list(results.keys())
            best  = min(names, key=lambda n: results[n]["MAE"])
            f.write(f"Lowest MAE: {best}\n")
        print(f"  Report → {path}")