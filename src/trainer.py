"""
src/trainer.py
--------------
Orchestrates data loading and model training for the cattle weight
estimation pipeline.

Data source: Kaggle dataset
  sadhliroomyprime/cattle-weight-detection-model-dataset-12k
Labels: live weight in kg, derived from dataset folder names.
"""

import os
import glob
from src.data_loader      import load_dataset
from src.regression_model import RegressionModel
from src.cnn_model        import CNNModel
from src.metrics          import compute_all, print_metrics


class Trainer:

    def __init__(self, data_dir: str = "data/", output_dir: str = "outputs/",
                 max_total: int = None):
        self.data_dir   = data_dir
        self.output_dir = output_dir
        self.max_total  = max_total
        self._ds        = None

    def _load(self):
        if self._ds is not None:
            return
        print("\n  Loading dataset…")
        self._ds = load_dataset(self.data_dir, max_total=self.max_total)

    # ── Regression ────────────────────────────────────────────────

    def train_regression(self) -> RegressionModel:
        self._load()
        ds  = self._ds
        reg = RegressionModel(output_dir=self.output_dir)
        reg.fit(ds["X_train_feat"], ds["y_train"])

        y_pred  = reg.predict(ds["X_test_feat"])
        metrics = compute_all(ds["y_test"], y_pred)
        print_metrics(metrics, "Regression — test set")

        imp = reg.feature_importances(ds["feature_names"])
        if imp:
            top = list(imp.items())[:5]
            max_score = max(s for _, s in top) or 1.0
            print("  Top-5 features:")
            for feat, score in top:
                bar = "█" * max(1, int(score / max_score * 30))
                print(f"    {feat:<22}  {score:.4f}  {bar}")
            print()
        return reg

    # ── CNN ───────────────────────────────────────────────────────

    def train_cnn(self) -> CNNModel:
        self._load()
        ds  = self._ds
        cnn = CNNModel(
            output_dir=self.output_dir,
            weight_min=float(ds["y_train"].min()),
            weight_max=float(ds["y_train"].max()),
        )
        cnn.fit(
            ds["X_train_img"], ds["y_train"],
            X_val=ds["X_test_img"], y_val=ds["y_test"],
        )

        y_pred  = cnn.predict(ds["X_test_img"])
        metrics = compute_all(ds["y_test"], y_pred)
        print_metrics(metrics, "CNN — test set")

        if cnn.history_:
            self._save_history(cnn.history_)
        return cnn

    def _save_history(self, history: dict):
        path = os.path.join(self.output_dir, "cnn_training_history.txt")
        losses  = history.get("loss", [])
        vlosses = history.get("val_loss", [])
        with open(path, "w", encoding="utf-8") as f:
            f.write("Cattle Weight CNN — Training History\n")
            f.write("Epoch | Train MAE (kg) | Val MAE (kg)\n")
            f.write("-" * 40 + "\n")
            for ep, (l, vl) in enumerate(zip(losses, vlosses), 1):
                f.write(f"  {ep:>3}  |  {l:>12.2f}  |  {vl:>10.2f}\n")
        print(f"  Training history → {path}")