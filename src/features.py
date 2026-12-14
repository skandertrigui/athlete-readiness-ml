"""Charge d'entraînement, variables temporelles (passé uniquement) et cibles."""
from __future__ import annotations

import numpy as np
import pandas as pd

SIGNALS = ["pi", "readiness", "fatigue", "mood", "stress", "sleep_quality", "soreness", "sleep_min_best",
           "ss_overall_score", "rhr", "hr_mean", "steps", "calories_day", "srpe_duration_min", "weight_kg"]
NON_FEATURES = {"participant_id", "date", "pi_next", "injury_next", "day_idx", "n_days", "outlier_multivar",
                "injury_text", "srpe_activities", "pi_wellness", "pi_recovery", "pi_load"}
NUTRITION_COLS = {"n_food_photos", "kcal_est", "protein_g", "carbs_g", "fat_g", "nutrition_confidence",
                  "nutrition_method", "exif_fallback_share", "nutrition_complete"}


def _per_participant(df: pd.DataFrame, fn) -> pd.DataFrame:
    df = df.sort_values(["participant_id", "date"])
    parts = [fn(g.copy()) for _, g in df.groupby("participant_id", sort=False)]
    return pd.concat(parts).reset_index(drop=True)


def _load_metrics(g: pd.DataFrame) -> pd.DataFrame:
    n = len(g)
    load = g["srpe_load"].fillna(0.0) if "srpe_load" in g else pd.Series(0.0, index=g.index)
    acute = load.rolling(7, min_periods=7).mean()
    chronic = load.rolling(28, min_periods=14).mean()
    g["load_acute_7d"], g["load_chronic_28d"] = acute, chronic
    g["acwr_rolling"] = acute / chronic.where(chronic > 0)
    ea = load.ewm(alpha=2 / 8, adjust=False).mean()          # EWMA 7 jours (Williams et al., 2017)
    ec = load.ewm(alpha=2 / 29, adjust=False).mean()         # EWMA 28 jours
    acwr = ea / ec.where(ec > 0)
    acwr.iloc[:27] = np.nan                                  # période de chauffe de l'EWMA
    g["acwr_ewma"] = acwr
    m7, s7 = load.rolling(7, min_periods=7).mean(), load.rolling(7, min_periods=7).std()
    g["monotony_7d"] = m7 / s7.where(s7 > 0)                 # Foster (1998)
    g["strain_7d"] = load.rolling(7, min_periods=7).sum() * g["monotony_7d"]
    prev = load.shift(7).rolling(7, min_periods=7).sum()
    g["load_week_change"] = load.rolling(7, min_periods=7).sum() / prev.where(prev > 0) - 1
    fitness = load.ewm(alpha=1 - np.exp(-1 / 42), adjust=False).mean()   # Banister
    fatigue = load.ewm(alpha=1 - np.exp(-1 / 7), adjust=False).mean()
    g["fitness_42d"], g["fatigue_7d"], g["form_tsb"] = fitness, fatigue, fitness - fatigue
    g["day_idx"] = np.arange(n)
    g["n_days"] = n
    return g


def add_load_metrics(df: pd.DataFrame) -> pd.DataFrame:
    return _per_participant(df, _load_metrics)


def _days_since(event: pd.Series) -> pd.Series:
    idx = np.arange(len(event))
    last = pd.Series(np.where(event.to_numpy() > 0, idx, np.nan), index=event.index).ffill()
    return idx - last


def _temporal(g: pd.DataFrame) -> pd.DataFrame:
    new = {}
    for c in SIGNALS:
        if c not in g:
            continue
        s = g[c]
        new[f"{c}__lag1"] = s.shift(1)
        new[f"{c}__roll3"] = s.rolling(3, min_periods=2).mean()
        new[f"{c}__roll7"] = s.rolling(7, min_periods=3).mean()
        new[f"{c}__std7"] = s.rolling(7, min_periods=4).std()
        new[f"{c}__dev28"] = s - s.shift(1).rolling(28, min_periods=7).mean()
    if "srpe_load" in g:
        new["srpe_load__lag1"] = g["srpe_load"].shift(1)
        new["srpe_load__lag2"] = g["srpe_load"].shift(2)
        new["days_since_session"] = _days_since((g["srpe_load"].fillna(0) > 0).astype(int))
    onset = g["injury_onset"].fillna(0) if "injury_onset" in g else pd.Series(0, index=g.index)
    new["days_since_injury"] = _days_since(onset)
    new["n_injuries_cum"] = onset.cumsum()
    new["injuries_last_90d"] = onset.rolling(90, min_periods=1).sum()
    dow = g["date"].dt.dayofweek
    new["dow_sin"], new["dow_cos"] = np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7)
    return pd.concat([g, pd.DataFrame(new, index=g.index)], axis=1)


def add_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    return _per_participant(df, _temporal)


def add_targets(df: pd.DataFrame, horizon: int = 7) -> pd.DataFrame:
    """pi_next : indice de demain. injury_next : au moins une blessure entre t+1 et t+horizon."""
    def _t(g):
        onset = (g["injury_onset"].fillna(0) > 0).astype(float)
        future = onset.shift(-1)
        g["injury_next"] = future[::-1].rolling(horizon, min_periods=horizon).max()[::-1]
        g["pi_next"] = g["pi"].shift(-1)
        return g
    return _per_participant(df, _t)


def select_feature_columns(df: pd.DataFrame, cfg: dict) -> list:
    cols = [c for c in df.columns if c not in NON_FEATURES and not c.startswith("static_")
            and pd.api.types.is_numeric_dtype(df[c])]
    if not cfg["nutrition"]["use_as_features"]:
        cols = [c for c in cols if c not in NUTRITION_COLS]
    return cols