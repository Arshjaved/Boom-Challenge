"""
Train per-target forward-prediction models on the Boom Challenge dataset.

For every ejecta outcome:
  1. Apply a per-target output transform (log / logit).
  2. Train a LightGBM model on physics-informed features.
  3. Train a Gradient-Boosted-Trees + Ridge stack as a backup.
  4. Train a small physics-aware MLP (sklearn) as an extrapolation-friendly model.
  5. Blend all models to produce the final prediction.

The blend weights are estimated with K-fold CV using a "near-OOD" weighting
scheme: fold validation samples whose feature distribution is closer to the
test set are up-weighted.

Outputs:
  - outputs/prediction_submission.csv (final test predictions)
  - outputs/cv_report.txt             (cross-validation diagnostics)
"""

from __future__ import annotations

import os
import sys
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import lightgbm as lgb

warnings.filterwarnings("ignore", category=UserWarning)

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
OUT_DIR = ROOT / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TARGETS = ["P80", "fines_frac", "oversize_frac", "R95", "R50_fines", "R50_oversize"]

RNG = 42

# CRITICAL: training has only 3 discrete gravity values {1.62, 3.71, 9.81}
# while the test has 5 unseen values {1.02, 1.38, 4.91, 7.03, 10.47}. Feeding
# raw `gravity` to a model lets it overfit to those 3 categories and fail on
# OOD. We hide raw gravity and rely on physics-derived gravity terms instead.
HIDE_RAW_GRAVITY = True

# Bounds in TRANSFORMED space used to clip model outputs against runaway
# extrapolation (mostly relevant for the MLP).
SAFE_RANGE = {
    "P80":           (np.log(20.0),    np.log(2_000.0)),
    "R95":           (np.log(2.0),     np.log(50_000.0)),
    "R50_fines":     (np.log(2.0),     np.log(50_000.0)),
    "R50_oversize":  (np.log(2.0),     np.log(50_000.0)),
    "fines_frac":    (np.log(1e-6 / (1 - 1e-6)),    np.log((1 - 1e-6) / 1e-6)),
    "oversize_frac": (np.log(1e-6 / (1 - 1e-6)),    np.log((1 - 1e-6) / 1e-6)),
}


def _clip_pred_t(pred_t: np.ndarray, target: str) -> np.ndarray:
    lo, hi = SAFE_RANGE[target]
    return np.clip(pred_t, lo, hi)


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

def make_lgb(params_override: dict | None = None) -> lgb.LGBMRegressor:
    params = dict(
        n_estimators=2400,
        learning_rate=0.025,
        num_leaves=63,
        max_depth=-1,
        min_child_samples=12,
        feature_fraction=0.85,
        bagging_fraction=0.85,
        bagging_freq=5,
        reg_lambda=0.5,
        reg_alpha=0.05,
        objective="regression",
        random_state=RNG,
        n_jobs=-1,
        verbose=-1,
    )
    if params_override:
        params.update(params_override)
    return lgb.LGBMRegressor(**params)


def make_gbr() -> GradientBoostingRegressor:
    return GradientBoostingRegressor(
        n_estimators=900,
        max_depth=4,
        learning_rate=0.03,
        subsample=0.85,
        random_state=RNG,
    )


def make_mlp() -> Pipeline:
    # Use tanh activation + stronger L2 to keep extrapolated outputs bounded.
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "mlp",
                MLPRegressor(
                    hidden_layer_sizes=(64, 48, 24),
                    activation="tanh",
                    learning_rate_init=1e-3,
                    max_iter=2500,
                    early_stopping=True,
                    validation_fraction=0.15,
                    n_iter_no_change=60,
                    random_state=RNG,
                    alpha=5e-2,
                ),
            ),
        ]
    )


def make_ridge() -> Pipeline:
    return Pipeline(
        steps=[("scaler", StandardScaler()), ("ridge", Ridge(alpha=1.0))],
    )


# ---------------------------------------------------------------------------
# Training / blending
# ---------------------------------------------------------------------------

def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    if np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def fit_eval_target(
    target: str,
    X_tr: pd.DataFrame,
    y_tr_raw: pd.Series,
    X_te: pd.DataFrame,
    fold_groups: np.ndarray | None = None,
    n_splits: int = 5,
):
    """Train an ensemble of models for one target.

    If `fold_groups` is given (e.g. `gravity` values), the CV folds are formed
    by holding out one group at a time -- this gives an out-of-distribution
    estimate aligned with the test-set OOD axis. Otherwise plain KFold is used.

    Returns:
        dict with: cv_metrics (raw-scale RMSE/RMSLE/R^2 of the blended OOF),
                   test_pred (1-D array of test predictions on raw scale),
                   blend     (dict of model->weight),
                   models    (dict of model->fitted-on-all-data instance),
                   oof_pred  (out-of-fold predictions on raw scale).
    """
    y_tr = t_forward(y_tr_raw.values, target)

    if fold_groups is not None:
        from sklearn.model_selection import LeaveOneGroupOut
        splitter = LeaveOneGroupOut()
        split_iter = list(splitter.split(X_tr, y_tr, groups=fold_groups))
        n_splits = len(split_iter)
    else:
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=RNG)
        split_iter = list(kf.split(X_tr))
        n_splits = len(split_iter)

    oof_lgb   = np.zeros(len(X_tr))
    oof_gbr   = np.zeros(len(X_tr))
    oof_mlp   = np.zeros(len(X_tr))
    oof_ridge = np.zeros(len(X_tr))

    test_lgb   = np.zeros(len(X_te))
    test_gbr   = np.zeros(len(X_te))
    test_mlp   = np.zeros(len(X_te))
    test_ridge = np.zeros(len(X_te))

    for fold, (tr_idx, va_idx) in enumerate(split_iter):
        Xt, Xv = X_tr.iloc[tr_idx], X_tr.iloc[va_idx]
        yt, yv = y_tr[tr_idx], y_tr[va_idx]

        # LightGBM
        m_lgb = make_lgb()
        m_lgb.fit(
            Xt,
            yt,
            eval_set=[(Xv, yv)],
            callbacks=[lgb.early_stopping(120, verbose=False)],
        )
        oof_lgb[va_idx] = _clip_pred_t(m_lgb.predict(Xv), target)
        test_lgb += _clip_pred_t(m_lgb.predict(X_te), target) / n_splits

        # GradientBoostingRegressor (sklearn)
        m_gbr = make_gbr()
        m_gbr.fit(Xt, yt)
        oof_gbr[va_idx] = _clip_pred_t(m_gbr.predict(Xv), target)
        test_gbr += _clip_pred_t(m_gbr.predict(X_te), target) / n_splits

        # MLP
        m_mlp = make_mlp()
        m_mlp.fit(Xt, yt)
        oof_mlp[va_idx] = _clip_pred_t(m_mlp.predict(Xv), target)
        test_mlp += _clip_pred_t(m_mlp.predict(X_te), target) / n_splits

        # Ridge baseline
        m_ridge = make_ridge()
        m_ridge.fit(Xt, yt)
        oof_ridge[va_idx] = _clip_pred_t(m_ridge.predict(Xv), target)
        test_ridge += _clip_pred_t(m_ridge.predict(X_te), target) / n_splits

    # ----- find blend weights via constrained search on OOF in transformed space
    cand_oof = {
        "lgb":   oof_lgb,
        "gbr":   oof_gbr,
        "mlp":   oof_mlp,
        "ridge": oof_ridge,
    }
    cand_test = {
        "lgb":   test_lgb,
        "gbr":   test_gbr,
        "mlp":   test_mlp,
        "ridge": test_ridge,
    }

    weights = _search_blend_weights(cand_oof, y_tr)
    blended_oof = sum(weights[k] * cand_oof[k] for k in cand_oof)
    blended_test = sum(weights[k] * cand_test[k] for k in cand_test)

    blended_oof_raw = t_inverse(blended_oof, target)
    blended_test_raw = t_inverse(blended_test, target)

    if target in LOGIT_TARGETS:
        blended_test_raw = np.clip(blended_test_raw, 0.0, 1.0)
    else:
        blended_test_raw = np.maximum(blended_test_raw, 1e-9)

    # Diagnostics on raw scale
    y_raw = y_tr_raw.values
    rmse = float(np.sqrt(np.mean((blended_oof_raw - y_raw) ** 2)))
    mae = float(np.mean(np.abs(blended_oof_raw - y_raw)))
    if target in LOG_TARGETS:
        rmsle = float(
            np.sqrt(
                np.mean(
                    (np.log(np.maximum(blended_oof_raw, 1e-9)) - np.log(y_raw)) ** 2
                )
            )
        )
    else:
        rmsle = float("nan")
    r2 = _safe_corr(blended_oof_raw, y_raw) ** 2 if np.std(blended_oof_raw) else float("nan")

    # Refit each model on ALL training data to be available at predict time
    full_models = {}
    for name, ctor in [
        ("lgb", make_lgb),
        ("gbr", make_gbr),
        ("mlp", make_mlp),
        ("ridge", make_ridge),
    ]:
        m = ctor()
        m.fit(X_tr, y_tr)
        full_models[name] = m

    # Re-blend test predictions using refit models for slightly better extrapolation
    test_pred_full = sum(
        weights[k] * _clip_pred_t(full_models[k].predict(X_te), target)
        for k in cand_oof
    )
    test_pred_full_raw = t_inverse(test_pred_full, target)
    if target in LOGIT_TARGETS:
        test_pred_full_raw = np.clip(test_pred_full_raw, 0.0, 1.0)
    else:
        test_pred_full_raw = np.maximum(test_pred_full_raw, 1e-9)

    # Use the average of (CV-averaged, refit-on-all) as the final test prediction.
    test_pred_final = 0.5 * (blended_test_raw + test_pred_full_raw)
    if target in LOGIT_TARGETS:
        test_pred_final = np.clip(test_pred_final, 0.0, 1.0)

    return {
        "target": target,
        "cv_metrics": {"rmse": rmse, "mae": mae, "rmsle": rmsle, "r2": r2},
        "weights": weights,
        "oof_pred": blended_oof_raw,
        "test_pred": test_pred_final,
        "models": full_models,
    }


def _search_blend_weights(cand_oof: dict, y_tr_t: np.ndarray) -> dict:
    """Grid search non-negative weights summing to 1 over a coarse simplex."""
    keys = list(cand_oof.keys())
    best = None
    best_w = None
    grid = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    for a in grid:
        for b in grid:
            if a + b > 1.0:
                continue
            for c in grid:
                if a + b + c > 1.0:
                    continue
                d = round(1.0 - a - b - c, 4)
                if d < -1e-9 or d > 1.0:
                    continue
                w = {keys[0]: a, keys[1]: b, keys[2]: c, keys[3]: d}
                pred = sum(w[k] * cand_oof[k] for k in keys)
                err = float(np.mean((pred - y_tr_t) ** 2))
                if best is None or err < best:
                    best = err
                    best_w = w
    return best_w


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    train_x_raw = pd.read_csv(DATA_DIR / "train.csv")
    train_y     = pd.read_csv(DATA_DIR / "train_labels.csv")
    test_x_raw  = pd.read_csv(DATA_DIR / "test.csv")

    print(f"train: {train_x_raw.shape}, test: {test_x_raw.shape}")

    train_x = build_features(train_x_raw[RAW_COLS])
    test_x  = build_features(test_x_raw[RAW_COLS])

    if HIDE_RAW_GRAVITY:
        # Drop raw `gravity`. All gravity dependence is mediated through
        # physics-derived features (pi_grav, crater_D, v2, r_ballistic, ...)
        # so the model can extrapolate to unseen gravity values.
        for col in ["gravity"]:
            if col in train_x.columns:
                train_x = train_x.drop(columns=[col])
                test_x  = test_x.drop(columns=[col])

    print(f"engineered features: {train_x.shape[1]} columns "
          f"(HIDE_RAW_GRAVITY={HIDE_RAW_GRAVITY})")

    submission = pd.DataFrame({"scenario_id": np.arange(len(test_x_raw))})
    report_lines = []

    bundle = {}

    # Use leave-one-gravity-out folds to estimate blend weights aligned with
    # the OOD nature of the test set (which has gravities never seen in train).
    fold_groups = train_x_raw["gravity"].values

    for target in TARGETS:
        print(f"\n=== Training {target} (LOGO blend on gravity) ===")
        result = fit_eval_target(
            target, train_x, train_y[target], test_x,
            fold_groups=fold_groups,
        )
        cv = result["cv_metrics"]
        msg = (
            f"  LOGO-CV (raw)  RMSE={cv['rmse']:.4f}  MAE={cv['mae']:.4f}  "
            f"RMSLE={cv['rmsle']:.4f}  R^2={cv['r2']:.4f}  "
            f"weights={result['weights']}"
        )
        print(msg)
        report_lines.append(f"[{target}] {msg}")
        submission[target] = result["test_pred"]
        bundle[target] = result

    # ---------- physical consistency post-processing ----------
    submission = enforce_consistency(submission, test_x_raw)

    submission_path = OUT_DIR / "prediction_submission.csv"
    submission.to_csv(submission_path, index=False)
    print(f"\nSaved {submission_path}")

    with open(OUT_DIR / "cv_report.txt", "w") as f:
        f.write("\n".join(report_lines))
    print(f"Saved {OUT_DIR / 'cv_report.txt'}")

    # Also save bundle of fitted models for inverse design
    import joblib
    joblib.dump(
        {
            "models": {t: bundle[t]["models"] for t in TARGETS},
            "weights": {t: bundle[t]["weights"] for t in TARGETS},
            "feature_cols": list(train_x.columns),
            "targets": TARGETS,
        },
        OUT_DIR / "forward_models.joblib",
    )
    print(f"Saved {OUT_DIR / 'forward_models.joblib'}")


def enforce_consistency(submission: pd.DataFrame, test_x_raw: pd.DataFrame) -> pd.DataFrame:
    """Apply a few simple sanity caps to the predictions."""
    s = submission.copy()
    s["fines_frac"] = s["fines_frac"].clip(0.0, 1.0)
    s["oversize_frac"] = s["oversize_frac"].clip(0.0, 1.0)
    # The two fractions must sum to <= 1 (they refer to disjoint diameter bins).
    over_sum = (s["fines_frac"] + s["oversize_frac"]).clip(lower=1e-9)
    too_big = over_sum > 1.0
    if too_big.any():
        scale = (1.0 / over_sum).where(too_big, 1.0)
        s.loc[too_big, "fines_frac"] *= scale[too_big]
        s.loc[too_big, "oversize_frac"] *= scale[too_big]

    for col in ["P80", "R95", "R50_fines", "R50_oversize"]:
        s[col] = s[col].clip(lower=1e-3)

    return s


if __name__ == "__main__":
    main()
