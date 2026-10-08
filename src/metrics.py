"""
src/metrics.py
--------------
Evaluation metrics for cattle weight prediction (kg):
  MAE   – Mean Absolute Error (kg)
  MSE   – Mean Squared Error (kg²)
  RMSE  – Root Mean Squared Error (kg)
  R²    – Coefficient of Determination
  MAPE  – Mean Absolute Percentage Error (%)

Also includes a tolerance-accuracy check:
  within_tolerance(y_true, y_pred, tol_kg) → % predictions within ±tol_kg
"""

import numpy as np
from typing import Dict


def mae(y_true, y_pred) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))

def mse(y_true, y_pred) -> float:
    return float(np.mean((y_true - y_pred) ** 2))

def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(mse(y_true, y_pred)))

def r2(y_true, y_pred) -> float:
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return float(1.0 - ss_res / (ss_tot + 1e-9))

def mape(y_true, y_pred) -> float:
    return float(np.mean(np.abs((y_true - y_pred) / (np.abs(y_true) + 1e-6))) * 100.0)


def compute_all(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "MAE":  mae(y_true,  y_pred),
        "MSE":  mse(y_true,  y_pred),
        "RMSE": rmse(y_true, y_pred),
        "R2":   r2(y_true,   y_pred),
        "MAPE": mape(y_true, y_pred),
    }


def print_metrics(metrics: Dict[str, float], model_name: str = ""):
    title = f"  ── {model_name} ──" if model_name else "  ── Metrics ──"
    print(title)
    units = {
        "MAE":  " (kg)",
        "MSE":  " (kg²)",
        "RMSE": " (kg)",
        "R2":   "",
        "MAPE": " (%)",
    }
    for k, v in metrics.items():
        print(f"    {k + units.get(k, ''):<14}  {v:.4f}")
    print()


def compare_models(results: Dict[str, Dict[str, float]]) -> str:
    names   = list(results.keys())
    metrics = list(next(iter(results.values())).keys())
    col     = 14
    nw      = 12

    header = f"\n  {'Metric':<{nw}}" + "".join(f"{n:>{col}}" for n in names)
    sep    = "  " + "─" * (nw + col * len(names))
    lines  = ["\n  ══ Model Comparison ══", sep, header, sep]

    for k in metrics:
        vals = [results[n][k] for n in names]
        best = max(vals) if k == "R2" else min(vals)
        row  = f"  {k:<{nw}}"
        for v in vals:
            mark = " ◀" if v == best else "  "
            row += f"{v:>{col - 2}.4f}{mark}"
        lines.append(row)

    lines.append(sep)
    lines.append("  ◀ = best\n")
    table = "\n".join(lines)
    print(table)
    return table


def within_tolerance(y_true, y_pred, tol_kg: float = 25.0) -> float:
    """
    % of predictions within ±tol_kg of the true weight.
    Default tolerance is 25 kg (~10% of a typical 250 kg animal).
    """
    return float(np.mean(np.abs(y_true - y_pred) <= tol_kg) * 100.0)