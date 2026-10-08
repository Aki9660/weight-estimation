"""
src/regression_model.py  –  area-feature regression pipeline
"""

import os, pickle
import numpy as np
from sklearn.pipeline        import Pipeline
from sklearn.preprocessing   import StandardScaler
from sklearn.linear_model    import Ridge
from sklearn.ensemble        import GradientBoostingRegressor, RandomForestRegressor
from sklearn.model_selection import cross_val_score
from src.data_loader import WEIGHT_MIN_KG, WEIGHT_MAX_KG


class RegressionModel:
    MODEL_FILE = "regression_model.pkl"

    def __init__(self, output_dir="outputs/"):
        self.output_dir  = output_dir
        self.pipeline_   = None
        self.model_name_ = ""
        os.makedirs(output_dir, exist_ok=True)

    def fit(self, X_train, y_train):
        candidates = {
            "Ridge": Pipeline([("sc", StandardScaler()), ("m", Ridge(alpha=1.0))]),
            "GBR":   Pipeline([("sc", StandardScaler()), ("m", GradientBoostingRegressor(
                                n_estimators=200, max_depth=4, learning_rate=0.05,
                                subsample=0.8, random_state=42))]),
            "RF":    Pipeline([("sc", StandardScaler()), ("m", RandomForestRegressor(
                                n_estimators=300, min_samples_leaf=2,
                                random_state=42, n_jobs=-1))]),
        }
        best_mae, best_name, best_pipe = np.inf, "", None
        cv = min(5, len(y_train))
        print(f"  CV ({cv}-fold):")
        for name, pipe in candidates.items():
            mae = -cross_val_score(pipe, X_train, y_train,
                                   cv=cv, scoring="neg_mean_absolute_error",
                                   n_jobs=-1).mean()
            print(f"    {name:<6}  MAE = {mae:.2f} kg")
            if mae < best_mae:
                best_mae, best_name, best_pipe = mae, name, pipe

        best_pipe.fit(X_train, y_train)
        self.pipeline_, self.model_name_ = best_pipe, best_name
        print(f"  Best: {best_name}  (MAE={best_mae:.2f} kg)")
        self.save()
        return self

    def predict(self, X):
        if self.pipeline_ is None:
            raise RuntimeError("Not fitted.")
        return np.clip(self.pipeline_.predict(X), WEIGHT_MIN_KG, WEIGHT_MAX_KG)

    def feature_importances(self, names):
        est = self.pipeline_.named_steps["m"]
        if hasattr(est, "feature_importances_"):
            imp = est.feature_importances_
        elif hasattr(est, "coef_"):
            imp = np.abs(est.coef_)
        else:
            return {}
        return dict(sorted(zip(names, imp), key=lambda x: -x[1]))

    def save(self):
        path = os.path.join(self.output_dir, self.MODEL_FILE)
        with open(path, "wb") as f:
            pickle.dump({"pipeline": self.pipeline_, "name": self.model_name_}, f)
        print(f"  Saved → {path}")

    def load(self):
        path = os.path.join(self.output_dir, self.MODEL_FILE)
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        with open(path, "rb") as f:
            d = pickle.load(f)
        self.pipeline_, self.model_name_ = d["pipeline"], d["name"]
        return self