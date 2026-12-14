"""Deux modèles supervisés : indice de performance (régression) et risque de blessure (classification)."""
from __future__ import annotations

import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from lightgbm import LGBMClassifier, LGBMRegressor  # noqa: E402
from sklearn.linear_model import LogisticRegression, Ridge  # noqa: E402
from sklearn.metrics import (average_precision_score, brier_score_loss, fbeta_score, mean_absolute_error,  # noqa: E402
                             mean_squared_error, precision_recall_curve, precision_score, r2_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import ParameterSampler  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from .preprocessing import make_imputer  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)

LGBM_REG_DIST = {"n_estimators": [100, 200, 400], "learning_rate": [0.02, 0.05, 0.1], "num_leaves": [4, 8, 16],
                 "min_child_samples": [10, 20, 40], "subsample": [0.7, 0.9, 1.0],
                 "colsample_bytree": [0.5, 0.7, 1.0], "reg_lambda": [0.0, 1.0, 10.0]}
LGBM_CLF_DIST = {"n_estimators": [100, 200, 300], "learning_rate": [0.03, 0.05, 0.1], "num_leaves": [3, 5, 8],
                 "min_child_samples": [5, 10, 20], "subsample": [0.7, 1.0], "colsample_bytree": [0.5, 0.8],
                 "reg_lambda": [1.0, 10.0]}


# ----------------------------------------------------------------------------
# Métriques
# ----------------------------------------------------------------------------
def rmse(y, p) -> float:
    return float(np.sqrt(mean_squared_error(y, p)))


def regression_metrics(y, p) -> dict:
    return {"rmse": rmse(y, p), "mae": float(mean_absolute_error(y, p)), "r2": float(r2_score(y, p))}


def pr_auc_safe(y, p) -> float:
    y = np.asarray(y)
    return float(average_precision_score(y, p)) if len(np.unique(y)) > 1 else np.nan


def best_threshold_f2(y, p):
    y = np.asarray(y)
    best_f, best_t = 0.0, 0.5
    for t in np.unique(np.quantile(p, np.linspace(0.5, 0.995, 100))):
        f = fbeta_score(y, (p >= t).astype(int), beta=2, zero_division=0)
        if f > best_f:
            best_f, best_t = f, float(t)
    return best_t, float(best_f)


def classification_metrics(y, p, thr) -> dict:
    y = np.asarray(y).astype(int)
    pred = (p >= thr).astype(int)
    two = len(np.unique(y)) > 1
    return {"n": int(len(y)), "n_pos": int(y.sum()), "prevalence": float(y.mean()),
            "pr_auc": pr_auc_safe(y, p), "roc_auc": float(roc_auc_score(y, p)) if two else np.nan,
            "brier": float(brier_score_loss(y, p)), "threshold": float(thr),
            "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred, zero_division=0)),
            "f2": float(fbeta_score(y, pred, beta=2, zero_division=0)), "alert_rate": float(pred.mean())}


class _PlattCalibrator:
    """Calibreur sigmoïde sérialisable par joblib."""

    def __init__(self, lr: LogisticRegression | None = None):
        self.lr = lr

    @staticmethod
    def _logit(s) -> np.ndarray:
        arr = np.clip(np.asarray(s, dtype=float), 1e-6, 1.0 - 1e-6)
        return np.log(arr / (1.0 - arr)).reshape(-1, 1)

    def __call__(self, s) -> np.ndarray:
        if self.lr is None:
            return np.asarray(s, dtype=float)
        return self.lr.predict_proba(self._logit(s))[:, 1]


def fit_platt(scores, y):
    """Calibration sigmoïde (Platt) ajustée sur des prédictions hors échantillon."""
    y_arr = np.asarray(y)
    if len(np.unique(y_arr)) < 2:
        return _PlattCalibrator(lr=None)
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(_PlattCalibrator._logit(scores), y_arr)
    return _PlattCalibrator(lr=lr)


# ----------------------------------------------------------------------------
# Découpages temporels
# ----------------------------------------------------------------------------
def split_dev_holdout(df: pd.DataFrame, holdout_fraction: float, gap_days: int):
    n = df["n_days"].to_numpy()
    frac = df["day_idx"].to_numpy() / n
    cut = 1 - holdout_fraction
    dev = frac < (cut - gap_days / n)
    test = frac >= cut
    return np.where(dev)[0], np.where(test)[0]


def chronological_folds(dev: pd.DataFrame, n_splits: int, gap_days: int, cut: float, first_train: float = 0.4):
    """Validation en avant (forward chaining) par participant, avec un gap pour les cibles prospectives."""
    n = dev["n_days"].to_numpy()
    frac = dev["day_idx"].to_numpy() / n
    gapf = gap_days / n
    edges = np.linspace(first_train * cut, cut, n_splits + 1)
    folds = []
    for a, b in zip(edges[:-1], edges[1:]):
        te = np.where((frac >= a) & (frac < b))[0]
        tr = np.where(frac < a - gapf)[0]
        if len(te) and len(tr):
            folds.append((tr, te))
    if not folds:
        raise ValueError("Pas assez de données pour construire des plis de validation.")
    return folds


# ----------------------------------------------------------------------------
# Modèles et recherche d'hyperparamètres
# ----------------------------------------------------------------------------
def make_lgbm(task: str, random_state: int = 42, **params):
    base = dict(random_state=random_state, n_jobs=1, verbose=-1, subsample_freq=1)
    base.update(params)
    if task == "clf":
        return LGBMClassifier(class_weight="balanced", **base)
    return LGBMRegressor(**base)


def make_ridge(kind: str, alpha: float, random_state: int = 42):
    return Pipeline([("sc", StandardScaler()), ("imp", make_imputer(kind, random_state)),
                     ("model", Ridge(alpha=alpha))])


def make_logit(kind: str, C: float, random_state: int = 42):
    return Pipeline([("sc", StandardScaler()), ("imp", make_imputer(kind, random_state)),
                     ("model", LogisticRegression(C=C, class_weight="balanced", max_iter=3000))])


def prepare_X(X: pd.DataFrame) -> pd.DataFrame:
    return X.replace([np.inf, -np.inf], np.nan).astype(float)


def usable_features(dev: pd.DataFrame, cols) -> list:
    keep = []
    for c in cols:
        if c in dev and dev[c].notna().sum() > 20 and dev[c].nunique(dropna=True) > 1:
            keep.append(c)
    return keep


def cv_search(make_model, candidates, X, y, folds, metric, greater_is_better=True, proba=False):
    rows, best = [], None
    for params in candidates:
        scores, oof = [], np.full(len(y), np.nan)
        for tr, te in folds:
            m = make_model(**params)
            m.fit(X.iloc[tr], y.iloc[tr])
            p = m.predict_proba(X.iloc[te])[:, 1] if proba else m.predict(X.iloc[te])
            oof[te] = p
            scores.append(metric(y.iloc[te].to_numpy(), p))
        arr = np.array(scores, float)
        s = float(np.nanmean(arr)) if np.isfinite(arr).any() else np.nan
        rows.append({**params, "cv_score": s})
        if np.isnan(s):
            continue
        if best is None or (s > best[1] if greater_is_better else s < best[1]):
            best = (params, s, oof)
    if best is None:
        raise ValueError("Aucune configuration n'a pu être évaluée.")
    table = pd.DataFrame(rows).sort_values("cv_score", ascending=not greater_is_better)
    return best[0], best[1], table, best[2]


# ----------------------------------------------------------------------------
# Interprétabilité
# ----------------------------------------------------------------------------
def explain(model, X: pd.DataFrame, y, scoring: str, fig_prefix: Path):
    """SHAP pour les arbres, importance par permutation sinon. Retourne (importance, valeurs SHAP ou None)."""
    fig_prefix = Path(fig_prefix)
    if hasattr(model, "booster_"):
        try:
            import shap
            sv = shap.TreeExplainer(model).shap_values(X)
            if isinstance(sv, list):
                sv = sv[-1]
            sv = np.asarray(sv)
            if sv.ndim == 3:
                sv = sv[:, :, -1]
            imp = pd.Series(np.abs(sv).mean(0), index=X.columns).sort_values(ascending=False)
            for kind, suffix in (("bar", "bar"), ("dot", "beeswarm")):
                plt.figure()
                shap.summary_plot(sv, X, plot_type=kind, max_display=15, show=False)
                plt.tight_layout()
                plt.savefig(f"{fig_prefix}_shap_{suffix}.png", dpi=130)
                plt.close()
            return imp, sv
        except ImportError:
            pass
    from sklearn.inspection import permutation_importance
    r = permutation_importance(model, X, y, n_repeats=20, random_state=42, scoring=scoring)
    imp = pd.Series(r.importances_mean, index=X.columns).sort_values(ascending=False)
    plt.figure(figsize=(7, 5))
    imp.head(15)[::-1].plot.barh()
    plt.title("Importance par permutation")
    plt.tight_layout()
    plt.savefig(f"{fig_prefix}_permutation.png", dpi=130)
    plt.close()
    return imp, None


# ----------------------------------------------------------------------------
# Modèle 1 : indice de performance
# ----------------------------------------------------------------------------
def _build_reg(name: str, params: dict, rs: int):
    return make_lgbm("reg", rs, **params) if name == "lightgbm" else make_ridge(rs=rs, **params) if False else (
        make_ridge(params["kind"], params["alpha"], rs))


def train_performance_model(table: pd.DataFrame, feature_cols, cfg: dict, reports_dir: Path, models_dir: Path):
    rs, mc = cfg["random_state"], cfg["modeling"]
    figs = Path(reports_dir) / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    Path(models_dir).mkdir(parents=True, exist_ok=True)
    d = table[table["pi_next"].notna() & table["pi"].notna() & (table["day_idx"] >= mc["min_history_days"])]
    d = d.reset_index(drop=True)
    cut = 1 - mc["holdout_fraction"]
    dev_i, test_i = split_dev_holdout(d, mc["holdout_fraction"], gap_days=1)
    dev, test = d.iloc[dev_i].reset_index(drop=True), d.iloc[test_i].reset_index(drop=True)
    cols = usable_features(dev, feature_cols)
    Xdev, ydev = prepare_X(dev[cols]), dev["pi_next"].astype(float)
    Xte, yte = prepare_X(test[cols]), test["pi_next"].astype(float)
    folds = chronological_folds(dev, mc["n_cv_splits"], gap_days=1, cut=cut)

    lgbm_c = list(ParameterSampler(LGBM_REG_DIST, mc["n_search_iter"], random_state=rs))
    lg_p, lg_cv, lg_tab, _ = cv_search(lambda **p: make_lgbm("reg", rs, **p), lgbm_c, Xdev, ydev, folds, rmse, False)
    ridge_c = [{"kind": k, "alpha": a} for k in ("median", "knn", "iterative") for a in (10.0, 300.0)]
    rg_p, rg_cv, rg_tab, _ = cv_search(lambda kind, alpha: make_ridge(kind, alpha, rs), ridge_c, Xdev, ydev,
                                       folds, rmse, False)
    cv_base = {"persistance": float(np.mean([rmse(ydev.iloc[te], dev["pi"].iloc[te]) for _, te in folds])),
               "moyenne_mobile_7j": float(np.nanmean([rmse(ydev.iloc[te], dev["pi__roll7"].iloc[te].fillna(
                   dev["pi"].iloc[te])) for _, te in folds]))}

    models = {"lightgbm": make_lgbm("reg", rs, **lg_p).fit(Xdev, ydev),
              "ridge_imputation": make_ridge(rg_p["kind"], rg_p["alpha"], rs).fit(Xdev, ydev)}
    holdout = {name: regression_metrics(yte, m.predict(Xte)) for name, m in models.items()}
    holdout["persistance"] = regression_metrics(yte, test["pi"])
    holdout["moyenne_mobile_7j"] = regression_metrics(yte, test["pi__roll7"].fillna(test["pi"]))
    holdout["moyenne_train"] = regression_metrics(yte, np.full(len(yte), ydev.mean()))

    final_name = "lightgbm" if lg_cv <= rg_cv else "ridge_imputation"
    final = models[final_name]
    pred = final.predict(Xte)
    per_participant = {str(pid): {"rmse_model": rmse(yte[idx], pred[idx]),
                                  "rmse_persistance": rmse(yte[idx], test["pi"].to_numpy()[idx]), "n": int(len(idx))}
                       for pid, idx in test.groupby("participant_id").indices.items() if len(idx) > 5}

    lopo = {}
    best_params = lg_p if final_name == "lightgbm" else rg_p
    for pid in d["participant_id"].unique():
        tr, te = d[d["participant_id"] != pid], d[d["participant_id"] == pid]
        if len(tr) < 50 or len(te) < 20:
            continue
        m = (make_lgbm("reg", rs, **best_params) if final_name == "lightgbm"
             else make_ridge(best_params["kind"], best_params["alpha"], rs))
        m.fit(prepare_X(tr[cols]), tr["pi_next"])
        lopo[str(pid)] = {"rmse_model": rmse(te["pi_next"], m.predict(prepare_X(te[cols]))),
                          "rmse_persistance": rmse(te["pi_next"], te["pi"]), "n": int(len(te))}

    imp, sv = explain(final, Xte, yte, "neg_root_mean_squared_error", figs / "perf")
    plt.figure(figsize=(5, 5))
    plt.scatter(yte, pred, s=10, alpha=0.6)
    plt.plot([0, 100], [0, 100], "k--", lw=1)
    plt.xlabel("Indice observé (J+1)")
    plt.ylabel("Indice prédit")
    plt.title(f"Hold-out : {final_name}")
    plt.tight_layout()
    plt.savefig(figs / "perf_pred_vs_obs.png", dpi=130)
    plt.close()
    joblib.dump({"model": final, "features": cols}, Path(models_dir) / "performance_model.joblib")

    results = {"n_dev": len(dev), "n_holdout": len(test), "n_features": len(cols), "final_model": final_name,
               "best_params": {"lightgbm": lg_p, "ridge": rg_p}, "cv_rmse": {"lightgbm": lg_cv, "ridge": rg_cv, **cv_base},
               "holdout": holdout, "holdout_per_participant": per_participant, "leave_one_participant_out": lopo,
               "top_features": imp.head(15).round(4).to_dict()}
    art = {"model": final, "X_test": Xte, "y_test": yte, "pred": pred, "test_meta": test[["participant_id", "date"]],
           "shap_values": sv, "importance": imp, "cv_tables": {"lightgbm": lg_tab, "ridge": rg_tab}}
    return results, art


# ----------------------------------------------------------------------------
# Modèle 2 : risque de blessure
# ----------------------------------------------------------------------------
def train_injury_model(table: pd.DataFrame, feature_cols, cfg: dict, reports_dir: Path, models_dir: Path):
    rs, mc = cfg["random_state"], cfg["modeling"]
    k = mc["injury_horizon_days"]
    figs = Path(reports_dir) / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    d = table[table["injury_next"].notna() & (table["day_idx"] >= mc["min_history_days"])]
    d = d[~(d["days_since_injury"] <= mc["post_injury_exclusion_days"])].reset_index(drop=True)
    cut = 1 - mc["holdout_fraction"]
    dev_i, test_i = split_dev_holdout(d, mc["holdout_fraction"], gap_days=k)
    dev, test = d.iloc[dev_i].reset_index(drop=True), d.iloc[test_i].reset_index(drop=True)
    info = {"horizon_days": k, "n_rows": len(d), "n_pos_total": int(d["injury_next"].sum()),
            "n_pos_dev": int(dev["injury_next"].sum()), "n_pos_holdout": int(test["injury_next"].sum())}
    if info["n_pos_dev"] < 3 or info["n_pos_holdout"] < 1:
        info["status"] = "positifs insuffisants pour entraîner et évaluer de façon fiable"
        print("ATTENTION injury:", info)
        return info, None

    cols = usable_features(dev, feature_cols)
    Xdev, ydev = prepare_X(dev[cols]), dev["injury_next"].astype(int)
    Xte, yte = prepare_X(test[cols]), test["injury_next"].astype(int)
    folds = chronological_folds(dev, mc["n_cv_splits"], gap_days=k, cut=cut)

    lgbm_c = list(ParameterSampler(LGBM_CLF_DIST, mc["n_search_iter"], random_state=rs))
    lg_p, lg_cv, lg_tab, lg_oof = cv_search(lambda **p: make_lgbm("clf", rs, **p), lgbm_c, Xdev, ydev, folds,
                                            pr_auc_safe, True, proba=True)
    lr_c = [{"kind": kd, "C": c} for kd in ("median", "iterative") for c in (0.01, 0.1)]
    lr_p, lr_cv, lr_tab, lr_oof = cv_search(lambda kind, C: make_logit(kind, C, rs), lr_c, Xdev, ydev, folds,
                                            pr_auc_safe, True, proba=True)
    final_name = "lightgbm" if lg_cv >= lr_cv else "logistique_imputation"
    oof = lg_oof if final_name == "lightgbm" else lr_oof
    ok = ~np.isnan(oof)
    thr_raw, f2_cv = best_threshold_f2(ydev.to_numpy()[ok], oof[ok])
    platt = fit_platt(oof[ok], ydev.to_numpy()[ok])

    models = {"lightgbm": make_lgbm("clf", rs, **lg_p).fit(Xdev, ydev),
              "logistique_imputation": make_logit(lr_p["kind"], lr_p["C"], rs).fit(Xdev, ydev)}
    raw = {n: m.predict_proba(Xte)[:, 1] for n, m in models.items()}
    holdout = {}
    for n, p in raw.items():
        t = thr_raw if n == final_name else best_threshold_f2(ydev.to_numpy()[ok], (lg_oof if n == "lightgbm" else lr_oof)[ok])[0]
        holdout[n] = classification_metrics(yte, p, t)
    p_cal = platt(raw[final_name])
    holdout[f"{final_name}_calibre"] = classification_metrics(yte, p_cal, float(platt(np.array([thr_raw]))[0]))
    acwr = test["acwr_ewma"].fillna(test["acwr_ewma"].median()).to_numpy()
    holdout["baseline_acwr"] = {"pr_auc": pr_auc_safe(yte, acwr), "roc_auc": float(roc_auc_score(yte, acwr))}
    holdout["baseline_prevalence"] = {"pr_auc": float(yte.mean())}

    final = models[final_name]
    imp, sv = explain(final, Xte, yte, "average_precision", figs / "injury")
    if yte.nunique() > 1:
        pr, rc, _ = precision_recall_curve(yte, p_cal)
        plt.figure(figsize=(5, 4))
        plt.plot(rc, pr, label=final_name)
        plt.axhline(yte.mean(), ls="--", c="gray", label="prévalence")
        plt.xlabel("Rappel")
        plt.ylabel("Précision")
        plt.legend()
        plt.tight_layout()
        plt.savefig(figs / "injury_pr_curve.png", dpi=130)
        plt.close()
    joblib.dump({"model": final, "features": cols, "platt": platt, "threshold_raw": thr_raw},
                Path(models_dir) / "injury_model.joblib")

    info.update({"status": "ok", "final_model": final_name, "n_features": len(cols),
                 "best_params": {"lightgbm": lg_p, "logistique": lr_p},
                 "cv_pr_auc": {"lightgbm": lg_cv, "logistique": lr_cv}, "f2_oof_at_threshold": f2_cv,
                 "holdout": holdout, "top_features": imp.head(15).round(4).to_dict()})
    art = {"model": final, "X_test": Xte, "y_test": yte, "proba_calibrated": p_cal, "test_meta": test[["participant_id", "date"]],
           "shap_values": sv, "importance": imp}
    return info, art