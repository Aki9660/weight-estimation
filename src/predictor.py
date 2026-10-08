"""
src/predictor.py
----------------
Single-image cattle weight prediction using saved models.
Outputs estimated live weight in kg.
"""

import os
import numpy as np
from src.data_loader      import load_image, extract_features, FEATURE_NAMES
from src.regression_model import RegressionModel
from src.cnn_model        import CNNModel


class Predictor:

    def __init__(self, output_dir: str = "outputs/"):
        self.output_dir = output_dir

    def predict(self, image_path: str, model: str = "both"):
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")

        print(f"\n  Image : {image_path}")
        print("  " + "─" * 50)
        print("  Cattle Weight Estimator")
        print("  Output: estimated live weight (kg)")
        print("  " + "─" * 50)

        reg_score = None
        cnn_score = None

        if model in ("regression", "both"):
            reg_score = self._reg_predict(image_path)
        if model in ("cnn", "both"):
            cnn_score = self._cnn_predict(image_path)

        # Ensemble average when both are available
        if reg_score is not None and cnn_score is not None:
            ensemble = (reg_score + cnn_score) / 2.0
            print(f"\n  ── Ensemble average : {ensemble:.1f} kg ──")

    def _reg_predict(self, path: str) -> float | None:
        feats = extract_features(path)
        X     = np.array([[feats[k] for k in FEATURE_NAMES]], dtype=np.float32)
        reg   = RegressionModel(output_dir=self.output_dir)
        try:
            reg.load()
        except FileNotFoundError:
            print("  Regression model not trained yet. Run --mode train first.")
            return None
        score = reg.predict(X)[0]
        print(f"  Regression estimate : {score:.1f} kg")
        return float(score)

    def _cnn_predict(self, path: str) -> float | None:
        img = load_image(path)
        X   = np.expand_dims(img, 0)
        cnn = CNNModel(output_dir=self.output_dir)
        try:
            cnn.load()
        except FileNotFoundError:
            print("  CNN model not trained yet. Run --mode train first.")
            return None
        score = cnn.predict(X)[0]
        print(f"  CNN estimate        : {score:.1f} kg")
        return float(score)