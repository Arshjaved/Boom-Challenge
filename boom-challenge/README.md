# Boom: Trajectory Unknown — Solution

A physics-informed ML solution to the
[Boom Challenge](https://www.freelancer.com/boom). The challenge has two parts:

1. **Forward Prediction** — given 8 impact parameters, predict 6 ejecta outcomes.
2. **Inverse Design** — propose 20 impact scenarios such that
   `96 ≤ P80 ≤ 101 mm` and `R95 ≤ 175 m`, while minimising impact energy
   and ejecta range (small-impact score).

---

## 1. Key data observation that drives the whole approach

The training set has **only three discrete gravity values**
`{1.62, 3.71, 9.81}` (Moon, Mars, Earth) but the test set introduces **five
unseen values** `{1.02, 1.38, 4.91, 7.03, 10.47}`. In other words, every
test scenario is in a **gravity regime that the model has never seen**.

The R-class outputs (R95, R50_fines, R50_oversize) have Spearman correlation
≈ −0.9 with gravity (ballistic range scales like `v²/g`), so a model that
treats gravity as a categorical-looking input fails catastrophically on the
test set. We confirmed this with a leave-one-gravity-out diagnostic:

| held-out gravity | tree models on raw `gravity` | with raw `gravity` removed + physics features |
|------------------|------------------------------|-----------------------------------------------|
| any              | R² ≪ 0 (e.g. **−500** for R95) | R² ≈ 0.78 (Ridge), 0.95+ for size targets |

So the foundation of the solution is:

1. **Drop raw `gravity`** from the feature set.
2. Inject gravity through **physics-derived combinations** that allow
   smooth extrapolation:
   - gravity-regime crater scaling: `pi_grav = E·η/g`, `crater_D = pi_grav^(1/4)`,
   - ejecta velocity proxy: `v² = g·crater_D`,
   - ballistic range proxy: `r_ballistic = crater_D·sin(2θ)`,
   - atmospheric drag: `atm_drag = ρ_atm · v`,
   - `1/g`, `√g`, `log g` etc. as additional smooth bases.

See [`src/features.py`](src/features.py) for the full set (49 engineered
features built from the 8 raw inputs).

---

## 2. Forward prediction model

For each of the 6 targets we train an **ensemble** of four models in
target-specific transformed space:

| target                    | transform | dominant model after LOGO blend |
|---------------------------|-----------|---------------------------------|
| `P80`                     | log       | tree + ridge mix                |
| `fines_frac`              | logit     | trees                           |
| `oversize_frac`           | logit     | trees                           |
| `R95`                     | log       | **ridge (90 %)**                |
| `R50_fines`               | log       | **ridge (80 %)**                |
| `R50_oversize`            | log       | **ridge (100 %)**               |

The four base models are: **LightGBM**, **scikit-learn GradientBoosting**,
**a small `tanh`-MLP**, and **a Ridge regressor on standardised features**.

### Blend weights are tuned with leave-one-gravity-out (LOGO) CV

Standard K-fold CV gives misleadingly optimistic weights because random
folds keep the gravity distribution stable. Instead we form folds by
holding out one of the three training gravity values at a time, then
search the simplex of non-negative weights summing to 1 by minimising the
mean-squared transformed-space error on the LOGO out-of-fold predictions.

This makes the blend pick **ridge-heavy weights for ballistic targets**
(R95, R50_fines, R50_oversize), which is exactly what the physics
predicts: ballistic range is a smooth power-law in the engineered
features, so a linear model in log-space extrapolates correctly to unseen
gravities.

### LOGO-CV scores (raw scale)

| target          | RMSE     | RMSLE  | R²    |
|-----------------|----------|--------|-------|
| `P80`           | 10.41    | 0.057  | 0.976 |
| `fines_frac`    | 0.014    | —      | 0.958 |
| `oversize_frac` | 0.037    | —      | 0.990 |
| `R95`           | 77.27    | 0.243  | 0.918 |
| `R50_fines`     | 80.29    | 0.241  | 0.898 |
| `R50_oversize`  | 48.31    | 0.312  | 0.860 |

These numbers are **after** the model has been forced to extrapolate to
unseen gravity values, so they are a realistic lower bound on what the
true test set should score.

### Producing `prediction_submission.csv`

```bash
python src/train_forward.py
```

Outputs:
- `outputs/prediction_submission.csv`  — submission file (492 × 7).
- `outputs/cv_report.txt`               — LOGO-CV diagnostics.
- `outputs/forward_models.joblib`       — trained models + weights, used
                                          by the inverse-design step.

A consistency post-processor enforces:
- `fines_frac, oversize_frac ∈ [0, 1]`,
- `fines_frac + oversize_frac ≤ 1`,
- all R/P80 ≥ tiny positive number.

---

## 3. Inverse design

### The "extrapolation chase" pitfall (and why we guard against it)

The inverse-design region is **doubly OOD**: the optimiser is allowed to
go to `energy = 0.5` (training min was `2.6`) and to `gravity = 10.47`.
We discovered the `tanh`-MLP — perfectly reasonable inside the LOGO range
— hallucinates `P80 ≈ 20 mm` in this corner of input space, while ridge
and the trees agree on `P80 ≈ 110-125 mm`. With the MLP only weighted at
0.1, the *blend* still drops to `P80 ≈ 98 mm`, and a naive optimiser
happily exploits that spot.

The fix is two-fold:

1. **Drop the MLP from the inverse-design ensemble.** We use a
   `SAFE_MODELS = (ridge, lgb, gbr)` geometric-mean predictor instead.
2. **Require all three safe models to agree on constraint satisfaction.**
   For each candidate we predict with each safe model and only accept
   it if *every* model says `96 ≤ P80 ≤ 101` and `R95 ≤ 175`.

### Search procedure ([`src/inverse_design.py`](src/inverse_design.py))

1. Generate 200 000 Latin-Hypercube candidates plus 200 000 biased
   candidates (Beta sampling that favours low energy, high gravity, low
   atmosphere).
2. Predict per-model for each candidate; filter to the multi-model-agreed
   feasible set.
3. Greedy diverse selection of 20 seeds from the feasible top tier
   (normalised-distance ≥ 0.20 in input space).
4. Local refinement of each seed with SciPy `Powell` minimisation under a
   penalty objective:
   `(1−α)·energy + α·R95 + λ·(p80_min<96)² + λ·(p80_max>101)² + μ·(R95_max>175)²`.
   We try three values of α to balance energy vs R95 trade-offs.
5. Keep, per seed, the refinement with the highest small-impact score
   that still passes multi-model agreement.

### Result

20 scenarios where **all three OOD-safe models** confirm constraint
satisfaction:

- **Energy**: min 0.62, mean **1.29**, max 1.71  (bounds [0.5, 5.0])
- **R95**:    min 65,   mean **76**,  max 102    (cap 175)
- **P80**:    min 96.5, mean 98.8,    max 100.5  (corridor [96, 101])

Common pattern in the winning scenarios — exactly what the physics
predicts:
- High gravity (≈ 8–10.5)
- Low energy (~0.6–1.7)
- Low porosity & low strength (small fragments)
- Variable angle and atmosphere

### Producing `design_submission.csv`

```bash
python src/inverse_design.py
```

Outputs both:
- `Boom-Challenge-Datasets/inverse_design/design_submission.csv` (in-place
  with the original repository so reviewers can find it).
- `outputs/design_submission.csv`.

---

## 4. Diagnostic scripts

| script                        | purpose                                           |
|-------------------------------|---------------------------------------------------|
| `src/ood_validate.py`         | leave-one-gravity-out blended-CV diagnostic.      |
| `src/ood_per_model.py`        | leave-one-gravity-out, **per individual model**.  |
| `src/verify_design.py`        | predict the design submission with each model     |
|                               | individually and report constraint satisfaction.  |

---

## 5. Reproducing everything

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Forward prediction (writes prediction_submission.csv)
python src/train_forward.py

# Inverse design (writes design_submission.csv)
python src/inverse_design.py

# Optional cross-checks
python src/verify_design.py
python src/ood_per_model.py
```

LightGBM on macOS additionally needs `brew install libomp`.

---

## 6. Why this should generalise

- **Physics-grounded features.** Every gravity-dependent quantity enters
  through dimensionless pi-groups or known scaling laws (Holsapple-Housen
  cratering, ballistic range, drag), so the model can interpolate
  smoothly across the *physically meaningful* axes rather than memorising
  three discrete planet labels.
- **OOD-aware blend selection.** Weights are chosen on leave-one-gravity-
  out folds, not on random K-fold folds, so the ensemble is biased
  towards models that demonstrably extrapolate rather than over-fit.
- **Defensive inverse design.** The optimiser cannot exploit any single
  model's failure mode because we only accept candidates that are
  feasible according to all three independent OOD-safe models
  simultaneously.
