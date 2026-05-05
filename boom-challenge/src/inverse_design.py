"""
Inverse design: propose 20 impact scenarios such that
   96 ≤ P80 ≤ 101  and  R95 ≤ 175
while minimising impact energy and ejecta range R95 (small-impact score).

Strategy:
  1) Massive Latin-Hypercube sample of the input space.
  2) Predict P80, R95 (and the auxiliary outputs) with the trained
     forward ensemble (loaded from outputs/forward_models.joblib).
  3) Filter to those that satisfy the constraints with safety margin.
  4) For each surviving candidate, run a local SciPy minimisation that
     pushes energy & R95 down while staying inside the constraints
     (penalty-based objective).
  5) Greedy diversity selection: pick 20 candidates that are spread out
     across parameter space (so we don't just submit one tight cluster).
  6) Final cross-check against the forward model.
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats.qmc import LatinHypercube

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

OUT_DIR = ROOT / "outputs"
DATA_DIR = ROOT / "Boom-Challenge-Datasets"
DESIGN_OUT = ROOT / "Boom-Challenge-Datasets" / "inverse_design" / "design_submission.csv"

CONSTRAINTS_PATH = DATA_DIR / "inverse_design" / "constraints.json"

P80_LO, P80_HI = 96.0, 101.0
R95_MAX = 175.0

# Safety margins so that the average of stochastic outcomes still satisfies
# the constraints (the forward model is a deterministic point estimate).
P80_TARGET_LO, P80_TARGET_HI = 97.0, 100.0
R95_TARGET = 165.0   # aim a bit below the cap

RNG_SEED = 0


# ---------------------------------------------------------------------------
# Forward predictor (loaded from training)
# ---------------------------------------------------------------------------

class ForwardPredictor:
    """Wraps the trained forward bundle.

    For inverse design we use a CONSERVATIVE ensemble that EXCLUDES the MLP
    because the MLP is unreliable when extrapolating to low-energy /
    novel-gravity regions (the inverse-design space is doubly OOD: lower
    energy than any training sample AND gravity values absent from train).
    Verified disagreement: MLP predicts P80 ~20 mm there, while ridge/lgb/gbr
    predict ~100-125 mm. Trusting the MLP would let the optimizer chase a
    fake feasibility region.
    """

    SAFE_MODELS = ("ridge", "lgb", "gbr")  # MLP excluded for OOD safety

    def __init__(self, bundle_path: Path):
        bundle = joblib.load(bundle_path)
        self.models: Dict[str, Dict[str, object]] = bundle["models"]
        self.weights: Dict[str, Dict[str, float]] = bundle["weights"]
        self.feature_cols: List[str] = bundle["feature_cols"]
        self.targets: List[str] = bundle["targets"]

    def _features(self, X_raw: pd.DataFrame) -> pd.DataFrame:
        X = build_features(X_raw[RAW_COLS])
        for c in self.feature_cols:
            if c not in X.columns:
                X[c] = 0.0
        return X[self.feature_cols]

    def predict_per_model(self, X_raw: pd.DataFrame) -> Dict[str, pd.DataFrame]:
        """Return {model_name: dataframe of raw predictions per target}."""
        X = self._features(X_raw)
        per_model = {}
        for name in self.SAFE_MODELS:
            out = {}
            for t in self.targets:
                if name not in self.models[t]:
                    out[t] = np.full(len(X), np.nan)
                    continue
                m = self.models[t][name]
                p_t = m.predict(X)
                raw = t_inverse(p_t, t)
                if t in LOGIT_TARGETS:
                    raw = np.clip(raw, 0.0, 1.0)
                else:
                    raw = np.maximum(raw, 1e-9)
                out[t] = raw
            per_model[name] = pd.DataFrame(out)
        return per_model

    def predict_raw_inputs(self, X_raw: pd.DataFrame) -> pd.DataFrame:
        """OOD-safe ensemble: equal-weighted geometric mean of {ridge, lgb, gbr}.

        Geometric mean (= mean in log space) is the right aggregator for the
        log-transformed targets (P80, R95, R50_*) and degrades gracefully for
        the logit targets too.
        """
        per_model = self.predict_per_model(X_raw)
        out = {}
        for t in self.targets:
            stack = np.vstack([per_model[m][t].values for m in self.SAFE_MODELS])
            if t in LOG_TARGETS:
                logs = np.log(np.maximum(stack, 1e-9))
                out[t] = np.exp(np.mean(logs, axis=0))
            elif t in LOGIT_TARGETS:
                clipped = np.clip(stack, 1e-6, 1 - 1e-6)
                logits = np.log(clipped / (1 - clipped))
                m = np.mean(logits, axis=0)
                out[t] = 1.0 / (1.0 + np.exp(-m))
            else:
                out[t] = np.mean(stack, axis=0)
        return pd.DataFrame(out)

    def predict_with_bounds(self, X_raw: pd.DataFrame) -> pd.DataFrame:
        """Return ensemble mean PLUS the per-target min/max across SAFE_MODELS.
        Useful for conservative constraint checking (require all-models-agree)."""
        per_model = self.predict_per_model(X_raw)
        result = {}
        for t in self.targets:
            stack = np.vstack([per_model[m][t].values for m in self.SAFE_MODELS])
            if t in LOG_TARGETS:
                logs = np.log(np.maximum(stack, 1e-9))
                result[t]            = np.exp(np.mean(logs, axis=0))
                result[f"{t}_min"]   = np.min(stack, axis=0)
                result[f"{t}_max"]   = np.max(stack, axis=0)
            elif t in LOGIT_TARGETS:
                clipped = np.clip(stack, 1e-6, 1 - 1e-6)
                logits = np.log(clipped / (1 - clipped))
                m = np.mean(logits, axis=0)
                result[t]            = 1.0 / (1.0 + np.exp(-m))
                result[f"{t}_min"]   = np.min(stack, axis=0)
                result[f"{t}_max"]   = np.max(stack, axis=0)
            else:
                result[t]            = np.mean(stack, axis=0)
                result[f"{t}_min"]   = np.min(stack, axis=0)
                result[f"{t}_max"]   = np.max(stack, axis=0)
        return pd.DataFrame(result)


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------

def load_bounds() -> dict:
    with open(CONSTRAINTS_PATH) as f:
        return json.load(f)["input_bounds"]


def lhs_sample(n: int, bounds: dict, seed: int = RNG_SEED) -> pd.DataFrame:
    """Latin-Hypercube sample of size n inside the given bounds."""
    cols = list(bounds.keys())
    sampler = LatinHypercube(d=len(cols), seed=seed)
    u = sampler.random(n)
    df = pd.DataFrame(u, columns=cols)
    for c in cols:
        lo, hi = bounds[c]["min"], bounds[c]["max"]
        df[c] = lo + df[c] * (hi - lo)
    return df


def biased_sample(n: int, bounds: dict, seed: int = RNG_SEED) -> pd.DataFrame:
    """Bias the sample towards configurations that *should* satisfy constraints
    (low energy, high gravity, low atmosphere, intermediate strength) while
    keeping each axis inside its bounds and still covering the space."""
    rng = np.random.default_rng(seed)
    cols = list(bounds.keys())

    def betw(lo, hi, alpha, beta, n):
        return lo + (hi - lo) * rng.beta(alpha, beta, n)

    energy   = betw(bounds["energy"]["min"],   bounds["energy"]["max"],   1.5, 6.0, n)
    angle    = betw(bounds["angle_rad"]["min"], bounds["angle_rad"]["max"], 4.0, 4.0, n)
    coupling = betw(bounds["coupling"]["min"], bounds["coupling"]["max"],  3.0, 3.0, n)
    strength = betw(bounds["strength"]["min"], bounds["strength"]["max"],  3.0, 3.0, n)
    porosity = betw(bounds["porosity"]["min"], bounds["porosity"]["max"],  3.0, 3.0, n)
    gravity  = betw(bounds["gravity"]["min"],  bounds["gravity"]["max"],   5.0, 1.5, n)
    atmosph  = betw(bounds["atmosphere"]["min"], bounds["atmosphere"]["max"], 1.5, 4.0, n)
    shape    = betw(bounds["shape_factor"]["min"], bounds["shape_factor"]["max"], 3.0, 3.0, n)

    return pd.DataFrame({
        "porosity": porosity, "atmosphere": atmosph, "gravity": gravity,
        "coupling": coupling, "strength": strength, "shape_factor": shape,
        "energy": energy, "angle_rad": angle,
    })


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def small_impact_score(energy: np.ndarray, r95: np.ndarray) -> np.ndarray:
    """
    Approximation of the official small-impact score: smaller energy and
    smaller R95 give higher scores. We use a simple inverse functional form
    that we'll only use for ranking among feasible candidates.
    """
    return 1.0 / (1.0 + 0.5 * energy + 0.005 * r95)


# ---------------------------------------------------------------------------
# Local refinement
# ---------------------------------------------------------------------------

def local_refine(seed_row: pd.Series, predictor: ForwardPredictor, bounds: dict,
                 trade_R95: float = 0.4) -> pd.Series:
    """Tweak a candidate to lower energy & R95 while staying inside the
    P80 corridor & R95 ceiling. trade_R95 weights R95 vs energy in the
    objective (1.0 = R95 only, 0.0 = energy only)."""
    cols = list(bounds.keys())
    lo = np.array([bounds[c]["min"] for c in cols])
    hi = np.array([bounds[c]["max"] for c in cols])
    x0 = np.array([seed_row[c] for c in cols])
    x0 = np.clip(x0, lo, hi)

    def to_df(x):
        return pd.DataFrame([dict(zip(cols, x))])

    def objective(x):
        x = np.clip(x, lo, hi)
        df = to_df(x)
        pred = predictor.predict_with_bounds(df).iloc[0]
        p80      = float(pred["P80"])
        p80_min  = float(pred["P80_min"])
        p80_max  = float(pred["P80_max"])
        r95_max  = float(pred["R95_max"])
        r95      = float(pred["R95"])
        e = x[cols.index("energy")]

        # Penalties — use the MIN/MAX across the safe ensemble so the
        # optimiser cannot exploit a single-model fluke.
        pen = 0.0
        if p80_min < P80_LO:
            pen += 200.0 * (P80_LO - p80_min) ** 2
        if p80_max > P80_HI:
            pen += 200.0 * (p80_max - P80_HI) ** 2
        if r95_max > R95_MAX:
            pen += 5.0 * (r95_max - R95_MAX) ** 2

        # Reward: low energy + small ejecta range
        reward = (1.0 - trade_R95) * e + trade_R95 * 0.01 * r95
        return reward + pen

    bnds = list(zip(lo, hi))
    try:
        res = minimize(objective, x0, method="Powell", bounds=bnds,
                       options={"maxiter": 200, "xtol": 1e-3, "ftol": 1e-4})
        x_opt = np.clip(res.x, lo, hi)
    except Exception:
        x_opt = x0

    out = pd.Series(dict(zip(cols, x_opt)))
    return out


# ---------------------------------------------------------------------------
# Diversity selection
# ---------------------------------------------------------------------------

def normalise_inputs(df: pd.DataFrame, bounds: dict) -> np.ndarray:
    cols = list(bounds.keys())
    arr = df[cols].values.astype(float)
    lo = np.array([bounds[c]["min"] for c in cols])
    hi = np.array([bounds[c]["max"] for c in cols])
    return (arr - lo) / np.maximum(hi - lo, 1e-12)


def greedy_diverse(df: pd.DataFrame, bounds: dict, k: int,
                   score: np.ndarray, min_dist: float = 0.18) -> List[int]:
    """Greedy: at each step, take the highest-scoring candidate whose
    normalised distance to all already-selected ones exceeds min_dist."""
    Xn = normalise_inputs(df, bounds)
    order = np.argsort(-score)
    chosen = []
    chosen_arr = np.empty((0, Xn.shape[1]))
    for idx in order:
        cand = Xn[idx]
        if len(chosen_arr) > 0:
            d = np.min(np.linalg.norm(chosen_arr - cand, axis=1))
            if d < min_dist:
                continue
        chosen.append(int(idx))
        chosen_arr = np.vstack([chosen_arr, cand])
        if len(chosen) >= k:
            break

    if len(chosen) < k:
        # Relax min_dist progressively to fill the rest
        for relax in [0.12, 0.08, 0.04, 0.0]:
            for idx in order:
                if idx in chosen:
                    continue
                cand = Xn[idx]
                if len(chosen_arr) == 0:
                    d = np.inf
                else:
                    d = np.min(np.linalg.norm(chosen_arr - cand, axis=1))
                if d >= relax:
                    chosen.append(int(idx))
                    chosen_arr = np.vstack([chosen_arr, cand])
                    if len(chosen) >= k:
                        break
            if len(chosen) >= k:
                break
    return chosen[:k]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("Loading forward predictor...")
    predictor = ForwardPredictor(OUT_DIR / "forward_models.joblib")
    bounds = load_bounds()

    n_lhs = 200_000
    n_biased = 200_000
    print(f"Sampling {n_lhs:,} LHS + {n_biased:,} biased candidates...")
    cand_lhs = lhs_sample(n_lhs, bounds, seed=1)
    cand_bias = biased_sample(n_biased, bounds, seed=2)
    cand = pd.concat([cand_lhs, cand_bias], ignore_index=True)
    cand = cand[RAW_COLS]   # standard column order

    print("Predicting (per-model bounds)...")
    pred = predictor.predict_with_bounds(cand)
    cand = pd.concat([cand, pred.add_prefix("pred_")], axis=1)

    # CONSERVATIVE filter: require ALL safe models to satisfy the constraints.
    print("Filtering with multi-model agreement on the original constraints "
          f"P80∈[{P80_LO},{P80_HI}], R95<={R95_MAX} ...")
    feas = cand[
        (cand["pred_P80_min"] >= P80_LO)      # every model says P80 >= 96
        & (cand["pred_P80_max"] <= P80_HI)    # every model says P80 <= 101
        & (cand["pred_R95_max"] <= R95_MAX)   # every model says R95 <= 175
    ].copy()
    print(f"  feasible (all 3 models agree on constraints): {len(feas):,} / {len(cand):,}")

    if len(feas) < 20:
        print("Relaxing P80 corridor agreement to 'mean in [96,101]' "
              "with bounded disagreement...")
        feas = cand[
            (cand["pred_P80"] >= P80_LO + 0.5)
            & (cand["pred_P80"] <= P80_HI - 0.5)
            & (cand["pred_R95_max"] <= R95_MAX)
            & ((cand["pred_P80_max"] - cand["pred_P80_min"]) < 7.0)
        ].copy()
        print(f"  feasible (relaxed): {len(feas):,} / {len(cand):,}")

    if len(feas) == 0:
        raise RuntimeError("No feasible candidates found — increase sampling or relax margins.")

    # Score: prioritise low energy, then low R95
    feas["score"] = small_impact_score(feas["energy"].values, feas["pred_R95"].values)

    # ---------- Pick a diverse top-tier first
    feas = feas.sort_values("score", ascending=False).reset_index(drop=True)
    print(f"  best raw score: {feas['score'].max():.4f} "
          f"(energy={feas.iloc[0]['energy']:.3f}, R95={feas.iloc[0]['pred_R95']:.3f}, "
          f"P80={feas.iloc[0]['pred_P80']:.3f})")
    top_pool = feas.head(min(len(feas), 5000))
    chosen_idx = greedy_diverse(top_pool, bounds, k=20, score=top_pool["score"].values,
                                 min_dist=0.20)
    chosen = top_pool.iloc[chosen_idx].copy().reset_index(drop=True)
    print(f"  diverse pool selected: {len(chosen)}")

    # ---------- Local refine each
    print("Refining each scenario locally...")
    refined_rows = []
    for i, row in chosen.iterrows():
        cand_a = local_refine(row[RAW_COLS], predictor, bounds, trade_R95=0.2)
        cand_b = local_refine(row[RAW_COLS], predictor, bounds, trade_R95=0.5)
        cand_c = local_refine(row[RAW_COLS], predictor, bounds, trade_R95=0.0)
        for c in (cand_a, cand_b, cand_c, row[RAW_COLS]):
            preds = predictor.predict_with_bounds(pd.DataFrame([c[RAW_COLS]])).iloc[0]
            sc = float(small_impact_score(np.array([c["energy"]]),
                                           np.array([preds["R95"]]))[0])
            # ALL safe models must agree on constraint satisfaction
            feasible = (
                (P80_LO <= preds["P80_min"]) and (preds["P80_max"] <= P80_HI)
                and (preds["R95_max"] <= R95_MAX)
            )
            row_out = c.to_dict() | {
                "pred_P80": preds["P80"],
                "pred_P80_min": preds["P80_min"], "pred_P80_max": preds["P80_max"],
                "pred_R95": preds["R95"],
                "pred_R95_max": preds["R95_max"],
                "pred_fines_frac": preds["fines_frac"],
                "pred_oversize_frac": preds["oversize_frac"],
                "pred_R50_fines": preds["R50_fines"],
                "pred_R50_oversize": preds["R50_oversize"],
                "score": sc, "feasible": feasible,
            }
            refined_rows.append((i, row_out))

    # For each seed, choose the best feasible refinement
    best_per_seed = {}
    for seed_id, row in refined_rows:
        if not row["feasible"]:
            continue
        if seed_id not in best_per_seed or row["score"] > best_per_seed[seed_id]["score"]:
            best_per_seed[seed_id] = row

    # Fall back: if a seed has NO feasible refinement, use the non-refined original
    for i, original in chosen.iterrows():
        if i in best_per_seed:
            continue
        preds = predictor.predict_with_bounds(pd.DataFrame([original[RAW_COLS]])).iloc[0]
        feasible = (
            (P80_LO <= preds["P80_min"]) and (preds["P80_max"] <= P80_HI)
            and (preds["R95_max"] <= R95_MAX)
        )
        if feasible:
            sc = float(small_impact_score(np.array([original["energy"]]),
                                           np.array([preds["R95"]]))[0])
            best_per_seed[i] = original.to_dict() | {
                "pred_P80": preds["P80"],
                "pred_P80_min": preds["P80_min"], "pred_P80_max": preds["P80_max"],
                "pred_R95": preds["R95"],
                "pred_R95_max": preds["R95_max"],
                "pred_fines_frac": preds["fines_frac"],
                "pred_oversize_frac": preds["oversize_frac"],
                "pred_R50_fines": preds["R50_fines"],
                "pred_R50_oversize": preds["R50_oversize"],
                "score": sc, "feasible": True,
            }

    final = pd.DataFrame(list(best_per_seed.values()))
    if len(final) < 20:
        # Top up from the un-refined feasible pool, ensuring diversity
        remaining = 20 - len(final)
        topup_pool = feas.iloc[~feas.index.isin([])].copy()
        already_norm = normalise_inputs(final[RAW_COLS], bounds)
        for idx, row in topup_pool.iterrows():
            cand_norm = normalise_inputs(pd.DataFrame([row[RAW_COLS]]), bounds)[0]
            if len(already_norm) and np.min(np.linalg.norm(already_norm - cand_norm, axis=1)) < 0.10:
                continue
            preds = row[[f"pred_{t}" for t in ["P80","fines_frac","oversize_frac","R95","R50_fines","R50_oversize"]]]
            final = pd.concat([final, pd.DataFrame([row.to_dict() | {"feasible": True}])], ignore_index=True)
            already_norm = np.vstack([already_norm, cand_norm])
            if len(final) >= 20:
                break

    final = final.head(20).copy().reset_index(drop=True)
    final["submission_id"] = np.arange(1, len(final) + 1)

    print(f"\nFinal scenarios (count={len(final)}):")
    cols_show = ["submission_id", "energy", "gravity", "angle_rad", "coupling",
                 "strength", "porosity", "atmosphere", "shape_factor",
                 "pred_P80", "pred_P80_min", "pred_P80_max",
                 "pred_R95", "pred_R95_max", "score", "feasible"]
    cols_show = [c for c in cols_show if c in final.columns]
    print(final[cols_show].round(4).to_string(index=False))

    # ---------- Write submission
    sub_cols = ["submission_id", "energy", "angle_rad", "coupling",
                "strength", "porosity", "gravity", "atmosphere", "shape_factor"]
    submission = final[sub_cols].copy()
    DESIGN_OUT.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(DESIGN_OUT, index=False)
    submission.to_csv(OUT_DIR / "design_submission.csv", index=False)
    print(f"\nWrote {DESIGN_OUT}")
    print(f"Wrote {OUT_DIR / 'design_submission.csv'}")

    # ---------- Diagnostics
    n_feas = int(final["feasible"].sum())
    print(f"\nFeasible / total: {n_feas}/{len(final)}")
    print(f"Energy stats:  min={final['energy'].min():.3f}, "
          f"mean={final['energy'].mean():.3f}, max={final['energy'].max():.3f}")
    print(f"R95 stats:     min={final['pred_R95'].min():.3f}, "
          f"mean={final['pred_R95'].mean():.3f}, max={final['pred_R95'].max():.3f}")
    print(f"P80 stats:     min={final['pred_P80'].min():.3f}, "
          f"mean={final['pred_P80'].mean():.3f}, max={final['pred_P80'].max():.3f}")


if __name__ == "__main__":
    main()
