"""Compare individual models on the leave-one-gravity-out task."""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from features import RAW_COLS, build_features  # noqa: E402
from transforms import (  # noqa: E402
    LOG_TARGETS, LOGIT_TARGETS, forward as t_forward, inverse as t_inverse,
)

DATA_DIR = ROOT / "Boom-Challenge-Datasets" / "forward_prediction"
TARGETS = ["P80", "fines_frac", "oversize_frac", "R95", "R50_fines", "R50_oversize"]

DROP_RAW_GRAVITY = True  # toggle: hide raw `gravity` so model relies on physics terms


def make_models():
    return {
        "lgb": lgb.LGBMRegressor(n_estimators=1500, learning_rate=0.03, num_leaves=63,
                                  min_child_samples=12, feature_fraction=0.85,
                                  bagging_fraction=0.85, bagging_freq=5,
                                  reg_lambda=0.5, random_state=42, n_jobs=-1, verbose=-1),
        "gbr": GradientBoostingRegressor(n_estimators=600, max_depth=4,
                                          learning_rate=0.04, subsample=0.85, random_state=42),
        "mlp": Pipeline([
            ("sc", StandardScaler()),
            ("mlp", MLPRegressor(hidden_layer_sizes=(96, 64, 32), activation="relu",
                                  learning_rate_init=2e-3, max_iter=2000,
                                  early_stopping=True, validation_fraction=0.15,
                                  n_iter_no_change=40, random_state=42, alpha=1e-3)),
        ]),
        "ridge": Pipeline([("sc", StandardScaler()), ("ridge", Ridge(alpha=1.0))]),
    }


def metrics(y_true, y_pred, target):
    err = y_pred - y_true
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    if target in LOG_TARGETS:
        rmsle = float(np.sqrt(np.mean(
            (np.log(np.maximum(y_pred, 1e-9)) - np.log(np.maximum(y_true, 1e-9))) ** 2
        )))
    else:
        rmsle = float("nan")
    denom = np.var(y_true)
    r2 = float(1.0 - np.var(err) / denom) if denom > 0 else float("nan")
    return rmse, mae, rmsle, r2


def main():
    X_raw = pd.read_csv(DATA_DIR / "train.csv")
    Y     = pd.read_csv(DATA_DIR / "train_labels.csv")
    X = build_features(X_raw[RAW_COLS])
    if DROP_RAW_GRAVITY:
        X = X.drop(columns=["gravity"])

    rows = []
    gravities = sorted(X_raw["gravity"].unique())
    for held in gravities:
        mask = (X_raw["gravity"] == held).values
        X_tr, X_va = X.loc[~mask], X.loc[mask]
        for target in TARGETS:
            y_tr_raw = Y.loc[~mask, target].values
            y_va_raw = Y.loc[mask, target].values
            y_tr = t_forward(y_tr_raw, target)
            for name, m in make_models().items():
                m.fit(X_tr, y_tr)
                p_t = m.predict(X_va)
                p = t_inverse(p_t, target)
                if target in LOGIT_TARGETS:
                    p = np.clip(p, 0, 1)
                rmse, mae, rmsle, r2 = metrics(y_va_raw, p, target)
                rows.append({
                    "held_g": held, "model": name, "target": target,
                    "rmsle": rmsle, "r2": r2, "mae": mae, "rmse": rmse,
                })

    rep = pd.DataFrame(rows)
    print(f"\n[DROP_RAW_GRAVITY={DROP_RAW_GRAVITY}]")
    print("\nPer (target, model) — mean across held-out gravities:")
    pivot_r2 = rep.groupby(["target", "model"])["r2"].mean().unstack().round(3)
    print("\nR^2 (raw scale, leave-one-gravity-out, mean):")
    print(pivot_r2)
    pivot_rmsle = rep.groupby(["target", "model"])["rmsle"].mean().unstack().round(3)
    print("\nRMSLE (mean):")
    print(pivot_rmsle)


if __name__ == "__main__":
    main()
