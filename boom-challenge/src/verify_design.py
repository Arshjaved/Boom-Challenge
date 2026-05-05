"""Cross-check the design submission against several model variants
(ridge-only, lgb-only, gbr-only, full blend) and a simple physics formula."""

import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from features import RAW_COLS, build_features  # noqa: E402
from transforms import LOGIT_TARGETS, inverse as t_inverse  # noqa: E402

OUT = ROOT / "outputs"


def predict_with_model(bundle, X_raw_df, model_name=None):
    feature_cols = bundle["feature_cols"]
    X = build_features(X_raw_df[RAW_COLS])
    for c in feature_cols:
        if c not in X.columns:
            X[c] = 0.0
    X = X[feature_cols]
    out = {}
    for t in bundle["targets"]:
        if model_name is None:
            t_pred = np.zeros(len(X))
            for n, w in bundle["weights"][t].items():
                if w == 0.0:
                    continue
                t_pred = t_pred + w * bundle["models"][t][n].predict(X)
        else:
            m = bundle["models"][t].get(model_name)
            if m is None:
                t_pred = np.full(len(X), np.nan)
            else:
                t_pred = m.predict(X)
        raw = t_inverse(t_pred, t)
        if t in LOGIT_TARGETS:
            raw = np.clip(raw, 0.0, 1.0)
        else:
            raw = np.maximum(raw, 1e-9)
        out[t] = raw
    return pd.DataFrame(out)


def main():
    bundle = joblib.load(OUT / "forward_models.joblib")
    sub = pd.read_csv(OUT / "design_submission.csv")
    cols = ["porosity", "atmosphere", "gravity", "coupling",
            "strength", "shape_factor", "energy", "angle_rad"]
    X = sub[cols].copy()

    blend  = predict_with_model(bundle, X)
    ridge  = predict_with_model(bundle, X, "ridge")
    lgb_   = predict_with_model(bundle, X, "lgb")
    gbr    = predict_with_model(bundle, X, "gbr")
    mlp    = predict_with_model(bundle, X, "mlp")
    print("\n[Per-model P80] blend / ridge / lgb / gbr / mlp")
    for i in range(min(5, len(X))):
        print(f"  scen {i+1:2d}: "
              f"blend={blend['P80'].iloc[i]:7.2f}  ridge={ridge['P80'].iloc[i]:7.2f}  "
              f"lgb={lgb_['P80'].iloc[i]:7.2f}  gbr={gbr['P80'].iloc[i]:7.2f}  "
              f"mlp={mlp['P80'].iloc[i]:7.2f}")

    print(f"\nDesign submission ({len(sub)} scenarios)")
    print("Columns: BLEND vs RIDGE vs LGB vs GBR predictions for P80 & R95\n")
    rows = []
    for i in range(len(sub)):
        rows.append({
            "id": int(sub.loc[i, "submission_id"]),
            "energy": float(sub.loc[i, "energy"]),
            "gravity": float(sub.loc[i, "gravity"]),
            "P80_blend":  float(blend["P80"].iloc[i]),
            "P80_ridge":  float(ridge["P80"].iloc[i]),
            "P80_lgb":    float(lgb_["P80"].iloc[i]),
            "P80_gbr":    float(gbr["P80"].iloc[i]),
            "R95_blend":  float(blend["R95"].iloc[i]),
            "R95_ridge":  float(ridge["R95"].iloc[i]),
            "R95_lgb":    float(lgb_["R95"].iloc[i]),
            "R95_gbr":    float(gbr["R95"].iloc[i]),
        })
    df = pd.DataFrame(rows)
    print(df.round(2).to_string(index=False))

    # Constraint checks across all model variants
    print("\nConstraint satisfaction across model variants:")
    for col, model in [
        ("BLEND", "blend"), ("RIDGE", "ridge"), ("LGB", "lgb"), ("GBR", "gbr"),
    ]:
        ok_p80 = ((df[f"P80_{model}"] >= 96.0) & (df[f"P80_{model}"] <= 101.0)).sum()
        ok_r95 = (df[f"R95_{model}"] <= 175.0).sum()
        print(f"  {col:6s}  P80 in [96,101]: {ok_p80}/20    R95 <= 175: {ok_r95}/20")

    # Spread / agreement
    print("\nP80 disagreement (max - min across models, per scenario):")
    p80_cols = [c for c in df.columns if c.startswith("P80_")]
    r95_cols = [c for c in df.columns if c.startswith("R95_")]
    print(f"  P80 spread: median={(df[p80_cols].max(axis=1) - df[p80_cols].min(axis=1)).median():.2f}, "
          f"max={(df[p80_cols].max(axis=1) - df[p80_cols].min(axis=1)).max():.2f}")
    print(f"  R95 spread: median={(df[r95_cols].max(axis=1) - df[r95_cols].min(axis=1)).median():.2f}, "
          f"max={(df[r95_cols].max(axis=1) - df[r95_cols].min(axis=1)).max():.2f}")


if __name__ == "__main__":
    main()
