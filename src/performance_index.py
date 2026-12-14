"""Indice de performance (0 à 100) : forme du jour construite à partir de trois blocs.

Bloc bien-être (40 %) : questionnaire du matin (Saw et al., 2016 ; readiness, fatigue, humeur, stress, sommeil, douleurs).
Bloc récupération (30 %) : score de sommeil, durée de sommeil, FC de repos (Buchheit, 2014 ; Plews et al., 2013).
Bloc charge (30 %) : position du ratio aigu/chronique dans la zone cible 0,8 à 1,3 (Gabbett, 2016).
Chaque variable est comparée à l'historique passé du même athlète (z-score sur moyenne expansive décalée d'un jour).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

WELLNESS_COLS = ["readiness", "fatigue", "mood", "stress", "sleep_quality", "soreness"]


def expanding_z(s: pd.Series, min_periods: int = 14) -> pd.Series:
    mu = s.expanding(min_periods=min_periods).mean().shift(1)
    sd = s.expanding(min_periods=min_periods).std().shift(1)
    return (s - mu) / sd.where(sd > 1e-9)


def sweet_spot(acwr, low=0.8, high=1.3, floor=0.5, ceil=2.0):
    """1 dans la zone cible, décroissance linéaire jusqu'à 0 aux bornes floor et ceil."""
    a = np.asarray(acwr, dtype=float)
    out = np.where(a < low, (a - floor) / (low - floor), np.where(a <= high, 1.0, (ceil - a) / (ceil - high)))
    return np.clip(out, 0, 1)


def infer_polarity(df: pd.DataFrame, cols=WELLNESS_COLS, ref: str = "readiness") -> dict:
    """Signe de chaque échelle par rapport à `readiness` (0 = pas prêt, 10 = en forme). Corrélation intra-athlète."""
    pol = {}
    for c in cols:
        if c == ref or c not in df or ref not in df:
            pol[c] = 1
            continue
        d = df[["participant_id", c, ref]].dropna()
        a = d[c] - d.groupby("participant_id")[c].transform("mean")
        b = d[ref] - d.groupby("participant_id")[ref].transform("mean")
        rho = a.corr(b, method="spearman") if len(d) > 20 else np.nan
        pol[c] = -1 if (pd.notna(rho) and rho < -0.05) else 1
    return pol


def weighted_nanmean(Z: pd.DataFrame, weights: dict, min_valid: int) -> pd.Series:
    if Z.shape[1] == 0:
        return pd.Series(np.nan, index=Z.index)
    w = np.array([weights[c] for c in Z.columns], dtype=float)
    vals = Z.to_numpy(float)
    valid = ~np.isnan(vals)
    num = np.nansum(vals * w, axis=1)
    den = (valid * w).sum(axis=1)
    out = np.where(valid.sum(axis=1) >= min_valid, num / np.where(den > 0, den, np.nan), np.nan)
    return pd.Series(out, index=Z.index)


def z_to_score(z: pd.Series, min_periods: int = 14) -> pd.Series:
    """Restandardise le composite (sa variance est plus faible que 1) puis passe à un centile 0-100."""
    sd = z.expanding(min_periods=min_periods).std().shift(1)
    return pd.Series(100 * norm.cdf((z / sd.where(sd > 1e-9)).to_numpy()), index=z.index)


def compute_performance_index(df: pd.DataFrame, cfg: dict, polarity: dict | None = None) -> pd.DataFrame:
    pc = cfg["performance_index"]
    mp = pc["baseline_min_days"]
    pol = polarity or infer_polarity(df)
    w_well = {c: (pc["readiness_weight"] if c == "readiness" else 1.0) for c in WELLNESS_COLS}
    parts = []
    for _, g in df.sort_values(["participant_id", "date"]).groupby("participant_id", sort=False):
        g = g.copy()
        Zw = pd.DataFrame({c: expanding_z(g[c], mp) * pol[c] for c in WELLNESS_COLS if c in g}, index=g.index)
        zw = weighted_nanmean(Zw, w_well, min_valid=3)
        rec = {}
        if "ss_overall_score" in g:
            rec["ss_overall_score"] = expanding_z(g["ss_overall_score"], mp)
        if "sleep_min_best" in g:
            rec["sleep_min_best"] = expanding_z(g["sleep_min_best"], mp)
        if "rhr" in g:
            rec["rhr"] = -expanding_z(g["rhr"], mp)      # FC de repos élevée = récupération moins bonne
        Zr = pd.DataFrame(rec, index=g.index)
        zr = weighted_nanmean(Zr, {c: 1.0 for c in Zr.columns}, min_valid=2)
        g["pi_wellness"] = z_to_score(zw, mp)
        g["pi_recovery"] = z_to_score(zr, mp)
        acwr_start_of_day = g["acwr_ewma"].shift(1)     # charge connue avant la séance du jour
        g["pi_load"] = 100 * sweet_spot(acwr_start_of_day.to_numpy(), **pc["sweet_spot"])
        comps = g[["pi_wellness", "pi_recovery", "pi_load"]].copy()
        comps.columns = ["wellness", "recovery", "load"]
        g["pi"] = weighted_nanmean(comps, pc["weights"], min_valid=1)
        g.loc[g[["pi_wellness", "pi_recovery"]].isna().all(axis=1), "pi"] = np.nan
        parts.append(g)
    return pd.concat(parts).reset_index(drop=True)