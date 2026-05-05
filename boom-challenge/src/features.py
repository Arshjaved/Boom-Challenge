"""
Physics-informed feature engineering for the Boom Challenge.

Reference physics (cratering / ejecta scaling, Holsapple-Housen pi-group theory):
  - Ballistic range:   r_ballistic ~ v_ej^2 * sin(2*theta) / g
  - Gravity-regime crater volume: V ~ (E * eta / g)        => crater radius D ~ (E*eta/g)^{1/4}
  - Ejecta velocity:   v_ej ~ sqrt(g * D_crater) at rim,
                       so v_ej^2 ~ g * (E*eta/g)^{1/4} = (E*eta)^{1/4} * g^{3/4}
  - Hence R_typical    ~ v_ej^2 / g ~ (E*eta)^{1/4} * g^{-1/4}
  - Fragment size:     P_x ~ strength^{a} / (porosity^{b} * coupling^{c} * angle^{d})
                       (size distribution governed by material properties / impact angle)
  - Atmospheric drag:  small fragments more decelerated (~ d / (rho_atm * v))

Because the test set extrapolates to GRAVITY values absent from training
({1.02, 1.38, 4.91, 7.03, 10.47} vs {1.62, 3.71, 9.81}), we feed the model
features in which gravity enters in physics-meaningful combinations
(rather than as a raw categorical-looking input).
"""

import numpy as np
import pandas as pd


RAW_COLS = [
    "porosity",
    "atmosphere",
    "gravity",
    "coupling",
    "strength",
    "shape_factor",
    "energy",
    "angle_rad",
]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add physics-informed features to the raw inputs.

    The output keeps original columns first (so models that ignore engineered
    features still work) and appends derived ones.
    """
    x = df.copy()

    # Convenience aliases.
    E = x["energy"].astype(float)
    g = x["gravity"].astype(float)
    eta = x["coupling"].astype(float)         # energy transfer efficiency
    Y = x["strength"].astype(float)           # material strength
    phi = x["porosity"].astype(float)
    sf = x["shape_factor"].astype(float)
    rho = x["atmosphere"].astype(float)       # atmospheric density
    th = x["angle_rad"].astype(float)         # impact angle (from horizon)

    eps = 1e-9
    log = lambda a: np.log(np.maximum(a, eps))

    sin_t = np.sin(th)
    cos_t = np.cos(th)
    sin2 = np.sin(2.0 * th)            # ballistic range coefficient
    sin_t2 = sin_t ** 2                 # vertical fraction of energy
    cos_t2 = cos_t ** 2                 # horizontal / shear fraction

    # --- Energy partitioning ---
    x["E_coupled"] = E * eta                  # energy actually transferred to surface
    x["E_vert"]    = E * sin_t2               # penetrating component
    x["E_horiz"]   = E * cos_t2               # tangential component
    x["E_coupled_vert"] = E * eta * sin_t2

    # --- Gravity-regime cratering scale ---
    pi_grav = E * eta / np.maximum(g, eps)    # gravity pi-group
    x["pi_grav"] = pi_grav
    x["log_pi_grav"] = log(pi_grav)

    crater_D = np.power(np.maximum(pi_grav, eps), 0.25)
    x["crater_D"] = crater_D
    x["log_crater_D"] = log(crater_D)

    # Ejecta velocity proxy: v^2 ~ g * D_crater
    v2 = g * crater_D
    x["v2"] = v2
    x["log_v2"] = log(v2)
    x["v"] = np.sqrt(np.maximum(v2, eps))

    # --- Ballistic range proxies (the dominant driver of R95/R50_*) ---
    #   r ~ v^2 * sin(2θ) / g   ~  crater_D * sin(2θ)   (since v^2 = g * D_crater)
    x["r_ballistic"] = crater_D * sin2
    x["log_r_ballistic"] = log(np.maximum(x["r_ballistic"], eps))

    # Alternative: ranges including angle/coupling effects more directly
    x["r_ball_alt"] = (E * eta) ** 0.5 * sin2 / np.maximum(g, eps) ** 0.5
    x["log_r_ball_alt"] = log(np.maximum(x["r_ball_alt"], eps))

    # Range-versus-vertical-energy for fines (which tend to go highest/farthest)
    x["r_fines_proxy"] = (E * eta) ** 0.4 * sin_t * np.maximum(g, eps) ** -0.6
    x["log_r_fines_proxy"] = log(np.maximum(x["r_fines_proxy"], eps))

    # --- Atmospheric drag effects (decelerate fines more than oversize) ---
    # drag scales like rho_atm * v / d  → drag deceleration ratio
    x["atm_drag"] = rho * x["v"]
    x["atm_drag_g"] = rho * x["v"] / np.maximum(g, eps)
    x["log_1p_atm"] = np.log1p(rho)
    x["atm_x_E"] = rho * E

    # --- Fragment size-distribution drivers ---
    # Larger strength → larger pieces; higher porosity / coupling / shape_factor → smaller pieces
    x["frag_size_proxy"] = Y / (np.maximum(phi, 1e-3) ** 0.3 * np.maximum(eta, eps) ** 0.3 * sf)
    x["log_frag_size_proxy"] = log(np.maximum(x["frag_size_proxy"], eps))

    x["strength_per_E"] = Y / np.maximum(E * eta, eps)
    x["log_strength_per_E"] = log(np.maximum(x["strength_per_E"], eps))

    x["porosity_x_atm"] = phi * rho
    x["porosity_p_atm"] = phi + rho

    # --- Direct logs / nonlinear transforms of raw inputs ---
    x["log_E"]        = log(E)
    x["log_g"]        = log(g)
    x["log_strength"] = log(Y)
    x["log_eta"]      = log(eta)
    x["inv_g"]        = 1.0 / np.maximum(g, eps)
    x["inv_sqrt_g"]   = 1.0 / np.sqrt(np.maximum(g, eps))
    x["sqrt_g"]       = np.sqrt(np.maximum(g, eps))

    # Trig features
    x["sin_t"]   = sin_t
    x["cos_t"]   = cos_t
    x["sin_2t"]  = sin2
    x["sin_t_sq"] = sin_t2

    # Some interaction shortcuts that gradient boosting still appreciates
    x["E_x_eta"] = E * eta
    x["Y_x_phi"] = Y * (1.0 - phi)
    x["phi_minus_1"] = (1.0 - phi)

    # Clean numerics: replace inf/-inf/NaN with finite numbers and clip extreme magnitudes.
    # This protects the linear (ridge) and MLP models from blowing up on engineered terms
    # that may take extreme values for the OOD test set.
    x = x.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    # cap finite values that may still be huge
    for c in x.columns:
        if c in RAW_COLS:
            continue
        col = x[c].values
        if col.dtype.kind == "f":
            cap = 1e8
            col = np.clip(col, -cap, cap)
            x[c] = col
    return x


def feature_columns() -> list:
    """Return a stable ordered list of feature columns built by build_features."""
    sample = pd.DataFrame(
        {
            "porosity":     [0.1],
            "atmosphere":   [0.3],
            "gravity":      [3.71],
            "coupling":     [0.8],
            "strength":     [2.5],
            "shape_factor": [1.0],
            "energy":       [3.0],
            "angle_rad":    [0.9],
        }
    )
    return list(build_features(sample).columns)
