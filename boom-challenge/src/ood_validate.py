"""
OOD-aware validation: hold out one gravity level at a time.

Since the test set uses gravity values absent from the training set
({1.02, 1.38, 4.91, 7.03, 10.47} vs train {1.62, 3.71, 9.81}), measuring
"leave-one-gravity-out" performance is a much better proxy for true test
performance than ordinary K-fold CV.

This script reports per-target, per-held-out-gravity RMSLE / R^2 on raw scale
for the same blended model used in `train_forward.py`.
"""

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
    LOG_TARGETS,
    LOGIT_TARGETS,
    forward as t_forward,
    inverse as t_inverse,
)

DATA_DIR = ROOT / "Boom-Challenge-Datasets" / "forward_prediction"
TARGETS = ["P80", "fines_frac", "oversize_frac", "R95", "R50_fines", "R50_oversize"]


def make_models():
    return {
        "lgb": lgb.LGBMRegressor(
            n_estimators=1500,
            learning_rate=0.03,
            num_leaves=63,
            min_child_samples=12,
            feature_fraction=0.85,
            bagging_fraction=0.85,
            bagging_freq=5,
            reg_lambda=0.5,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        ),
        "gbr": GradientBoostingRegressor(
            n_estimators=600, max_depth=4, learning_rate=0.04,
            subsample=0.85, random_state=42,
        ),
        "mlp": Pipeline([
            ("sc", StandardScaler()),
            ("mlp", MLPRegressor(hidden_layer_sizes=(96, 64, 32), activation="relu",
                                  learning_rate_init=2e-3, max_iter=2000,
                                  early_stopping=True, validation_fraction=0.15,
                                  n_iter_no_change=40, random_state=42, alpha=1e-3)),
        ]),
        "ridge": Pipeline([("sc", StandardScaler()), ("ridge", Ridge(alpha=1.0))]),
    }


def main():
    X_raw = pd.read_csv(DATA_DIR / "train.csv")
    Y     = pd.read_csv(DATA_DIR / "train_labels.csv")
    X = build_features(X_raw[RAW_COLS])
    if "gravity" in X.columns:
        X = X.drop(columns=["gravity"])

    gravities = sorted(X_raw["gravity"].unique())
    print(f"Gravities present in train: {gravities}\n")

    rows = []
    for held in gravities:
        mask = X_raw["gravity"] == held
        X_tr, X_va = X.loc[~mask], X.loc[mask]
        for target in TARGETS:
            y_tr_raw = Y.loc[~mask, target]
            y_va_raw = Y.loc[mask, target]
            y_tr = t_forward(y_tr_raw.values, target)

            preds_va_t = []
            for name, m in make_models().items():
                m.fit(X_tr, y_tr)
                preds_va_t.append(m.predict(X_va))
            blend_t = np.mean(preds_va_t, axis=0)
            blend_raw = t_inverse(blend_t, target)
            if target in LOGIT_TARGETS:
                blend_raw = np.clip(blend_raw, 0.0, 1.0)

            err = blend_raw - y_va_raw.values
            rmse = float(np.sqrt(np.mean(err ** 2)))
            mae = float(np.mean(np.abs(err)))
            if target in LOG_TARGETS:
                rmsle = float(
                    np.sqrt(
                        np.mean((np.log(np.maximum(blend_raw, 1e-9))
                                 - np.log(np.maximum(y_va_raw.values, 1e-9))) ** 2)
                    )
                )
            else:
                rmsle = float("nan")
            denom = np.var(y_va_raw.values)
            r2 = float(1.0 - np.var(err) / denom) if denom > 0 else float("nan")
            rows.append({
                "held_g": held, "n_held": int(mask.sum()), "target": target,
                "rmse": rmse, "mae": mae, "rmsle": rmsle, "r2": r2,
            })

    rep = pd.DataFrame(rows)
    print(rep.to_string(index=False))

    print("\n--- Aggregated across held-out gravities (mean) ---")
    agg = rep.groupby("target")[["rmse", "mae", "rmsle", "r2"]].mean().round(4)
    print(agg)


if __name__ == "__main__":
    main()
