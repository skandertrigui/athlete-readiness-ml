"""Typage, valeurs aberrantes et valeurs manquantes."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.linear_model import BayesianRidge

ID_COLS = ["participant_id", "date"]
TEXT_COLS = ["srpe_activities", "injury_text", "nutrition_method"]

# Bornes physiologiques ou de l'échelle de mesure : au-delà, la valeur est impossible, donc supprimée.
BOUNDS = {
    "steps": (0, 60000), "calories_day": (800, 8000), "distance_km": (0, 80),
    "hr_mean": (35, 180), "hr_min": (25, 150), "hr_max": (60, 230),
    "rhr": (30, 120), "ss_resting_heart_rate": (30, 120),
    "sleep_minutes_asleep": (60, 900), "sleep_duration_h": (1, 16), "ss_overall_score": (0, 100),
    "srpe_rpe_mean": (0, 10), "srpe_duration_min": (0, 480), "srpe_load": (0, 4800),
    "fatigue": (1, 5), "mood": (1, 5), "stress": (1, 5), "sleep_quality": (1, 5),
    "soreness": (1, 5), "readiness": (0, 10),
    "weight_kg": (30, 200), "fluid_glasses": (0, 40),
}
WINSOR_COLS = ["steps", "calories_day", "distance_km", "hr_mean", "hr_max", "rhr", "sleep_minutes_asleep",
               "srpe_load", "srpe_duration_min", "ex_duration_min", "ex_calories", "weight_kg"]
ZERO_INFLATED = {"srpe_load", "srpe_duration_min", "ex_duration_min", "ex_calories"}
INDICATOR_COLS = ["readiness", "fatigue", "sleep_quality", "ss_overall_score", "rhr",
                  "sleep_min_best", "weight_kg", "hr_mean", "steps", "calories_day"]
MV_COLS = ["steps", "calories_day", "hr_mean", "rhr", "sleep_min_best", "srpe_load", "readiness"]


def enforce_types(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["participant_id"] = df["participant_id"].astype("string")
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    for c in df.columns:
        if c in ID_COLS or c in TEXT_COLS or c.startswith("static_"):
            continue
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in ("injury_onset", "injury_severity", "injury_n_events"):
        if c in df and df[c].notna().all():
            df[c] = df[c].astype("int16")
    return df.sort_values(ID_COLS).reset_index(drop=True)


def apply_hard_bounds(df: pd.DataFrame):
    df = df.copy()
    counts = {}
    for c, (lo, hi) in BOUNDS.items():
        if c in df:
            m = (df[c] < lo) | (df[c] > hi)
            counts[c] = int(m.sum())
            df.loc[m, c] = np.nan
    return df, counts


def harmonize_sources(df: pd.DataFrame) -> pd.DataFrame:
    """Une seule colonne de durée de sommeil et de FC repos, en combinant les sources."""
    df = df.copy()
    nan = pd.Series(np.nan, index=df.index)
    fitbit = df["sleep_minutes_asleep"] if "sleep_minutes_asleep" in df else nan
    declared = df["sleep_duration_h"] * 60 if "sleep_duration_h" in df else nan
    df["sleep_min_best"] = fitbit.fillna(declared)
    if "rhr" in df and "ss_resting_heart_rate" in df:
        df["rhr"] = df["rhr"].fillna(df["ss_resting_heart_rate"])
    return df


def winsorize_robust(df: pd.DataFrame, cols, z: float = 4.0):
    """Écrête au-delà de z écarts robustes (médiane et MAD) par participant."""
    df = df.copy()
    counts = {}
    for c in cols:
        if c not in df:
            continue
        n_clip = 0
        for _, idx in df.groupby("participant_id").groups.items():
            s = df.loc[idx, c]
            ref = (s[s > 0] if c in ZERO_INFLATED else s).dropna()
            if len(ref) < 20:
                continue
            med = ref.median()
            mad = 1.4826 * (ref - med).abs().median()
            if not np.isfinite(mad) or mad == 0:
                continue
            lo = -np.inf if c in ZERO_INFLATED else med - z * mad
            hi = med + z * mad
            n_clip += int(((s < lo) | (s > hi)).sum())
            df.loc[idx, c] = s.clip(lo, hi)
        counts[c] = n_clip
    return df, counts


def flag_multivariate_outliers(df: pd.DataFrame, cols, random_state: int = 42, contamination: float = 0.01):
    """Signalement seul (aucune suppression) des jours atypiques dans l'espace multivarié."""
    df = df.copy()
    cols = [c for c in cols if c in df]
    df["outlier_multivar"] = 0
    if len(cols) >= 3:
        X = df[cols].apply(lambda s: s.fillna(s.median()))
        pred = IsolationForest(n_estimators=200, contamination=contamination,
                               random_state=random_state).fit_predict(X)
        df["outlier_multivar"] = (pred == -1).astype("int8")
    return df


def add_missing_indicators(df: pd.DataFrame, cols=INDICATOR_COLS, lo: float = 0.02, hi: float = 0.98):
    df = df.copy()
    for c in cols:
        if c in df:
            rate = df[c].isna().mean()
            if lo < rate < hi:
                df[f"{c}__miss"] = df[c].isna().astype("int8")
    return df


def causal_ffill(df: pd.DataFrame, limits: dict):
    """Report de la dernière valeur connue, sur une durée limitée. N'utilise jamais le futur."""
    df = df.copy()
    for c, lim in limits.items():
        if c in df:
            df[c] = df.groupby("participant_id")[c].ffill(limit=lim)
    return df


def missing_report(df: pd.DataFrame, cols=None) -> pd.DataFrame:
    cols = cols or [c for c in df.columns if c not in ID_COLS + TEXT_COLS]
    rep = pd.DataFrame({"n_missing": df[cols].isna().sum(), "pct_missing": (df[cols].isna().mean() * 100).round(1)})
    by_p = df.groupby("participant_id")[cols].apply(lambda g: g.isna().mean() * 100).T.round(1)
    return rep.join(by_p).sort_values("pct_missing", ascending=False)


# --- Approches d'imputation à comparer (de la plus simple à la plus avancée) -------------
def impute_complete_case(df: pd.DataFrame, cols) -> pd.DataFrame:
    """Niveau 1 : on supprime les lignes incomplètes."""
    return df.dropna(subset=[c for c in cols if c in df])


def impute_interpolate_noncausal(df: pd.DataFrame, cols, limit: int = 3) -> pd.DataFrame:
    """Niveau 2 (descriptif seulement) : interpolation linéaire. Utilise le futur, donc interdite pour la prévision."""
    df = df.copy()
    for c in cols:
        if c in df:
            df[c] = df.groupby("participant_id")[c].transform(
                lambda s: s.interpolate(method="linear", limit=limit, limit_area="inside"))
    return df


def make_imputer(kind: str, random_state: int = 42):
    """Niveau 3 : imputeurs multivariés, à placer dans un Pipeline pour éviter toute fuite."""
    if kind == "median":
        return SimpleImputer(strategy="median", add_indicator=True)
    if kind == "knn":
        return KNNImputer(n_neighbors=5, weights="distance", add_indicator=True)
    if kind == "iterative":
        return IterativeImputer(estimator=BayesianRidge(), max_iter=10, random_state=random_state, add_indicator=True)
    raise ValueError(f"Imputeur inconnu : {kind}")


def evaluate_imputers_masking(df: pd.DataFrame, cols, frac: float = 0.1, random_state: int = 42) -> pd.DataFrame:
    """Masque artificiellement des valeurs connues et mesure l'erreur de reconstruction (unités standardisées)."""
    cols = [c for c in cols if c in df]
    complete = df[["participant_id"] + cols].dropna()
    if len(complete) < 60:
        print("Trop peu de lignes complètes pour l'expérience de masquage.")
        return pd.DataFrame()
    rng = np.random.default_rng(random_state)
    X = complete[cols].to_numpy(float)
    sd = X.std(0)
    sd[sd == 0] = 1
    Z = (X - X.mean(0)) / sd
    mask = rng.random(Z.shape) < frac
    Zm = Z.copy()
    Zm[mask] = np.nan
    pid = complete["participant_id"].to_numpy()

    def err(Zh):
        return float(np.sqrt(np.mean((Zh[mask] - Z[mask]) ** 2)))

    results = {"mediane_globale": err(SimpleImputer(strategy="median").fit_transform(Zm))}
    Zp = Zm.copy()
    for p in np.unique(pid):
        r = pid == p
        med = np.nanmedian(Zm[r], axis=0)
        med = np.where(np.isnan(med), np.nanmedian(Zm, axis=0), med)
        sub = Zp[r]
        idx = np.isnan(sub)
        sub[idx] = np.take(med, np.where(idx)[1])
        Zp[r] = sub
    results["mediane_par_participant"] = err(Zp)
    results["knn_5"] = err(KNNImputer(n_neighbors=5).fit_transform(Zm))
    results["iterative_bayesridge"] = err(IterativeImputer(estimator=BayesianRidge(), max_iter=10,
                                                            random_state=random_state).fit_transform(Zm))
    return pd.Series(results, name="rmse_standardise").sort_values().to_frame()


def run_preprocessing(df: pd.DataFrame, cfg: dict):
    pp = cfg["preprocessing"]
    report = {}
    df = enforce_types(df)
    df, report["hard_bounds_set_to_nan"] = apply_hard_bounds(df)
    df = harmonize_sources(df)
    if "hr_minutes" in df:
        df["low_wear_day"] = (df["hr_minutes"] < pp["low_wear_minutes"]).astype("int8")
    df, report["winsorized_values"] = winsorize_robust(df, WINSOR_COLS, pp["robust_z_threshold"])
    df = add_missing_indicators(df)
    df = causal_ffill(df, pp["ffill_limits"])
    df = flag_multivariate_outliers(df, MV_COLS, cfg["random_state"])
    report["multivariate_outliers"] = int(df["outlier_multivar"].sum())
    report["missing_pct_after"] = {c: round(float(v), 1) for c, v in df.isna().mean().mul(100).items() if v > 0}
    return df, report