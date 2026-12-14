"""Exécution de bout en bout : python -m src.run_pipeline"""
from __future__ import annotations

import argparse
import json
import random

import numpy as np
import pandas as pd

from .build_dataset import build_daily_table
from .config import load_config
from .features import add_load_metrics, add_targets, add_temporal_features, select_feature_columns
from .models import train_injury_model, train_performance_model
from .performance_index import compute_performance_index
from .preprocessing import missing_report, run_preprocessing


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    return str(o)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--raw-dir", default=None)
    ap.add_argument("--skip-nutrition", action="store_true")
    ap.add_argument("--horizon", type=int, default=None, help="Fenêtre blessure en jours")
    a = ap.parse_args(argv)

    overrides = {}
    if a.raw_dir:
        overrides["paths"] = {"raw_dir": a.raw_dir}
    if a.horizon:
        overrides["modeling"] = {"injury_horizon_days": a.horizon}
    cfg = load_config(a.config, overrides)
    rs = cfg["random_state"]
    random.seed(rs)
    np.random.seed(rs)
    P = cfg["paths"]
    for key in ("interim_dir", "processed_dir", "reports_dir", "models_dir"):
        P[key].mkdir(parents=True, exist_ok=True)

    # 1. Nutrition (facultative)
    food_daily = None
    if not a.skip_nutrition and P["food_images_dir"].exists():
        from .nutrition import run_nutrition
        food_daily = run_nutrition(P["food_images_dir"], P["interim_dir"], cfg)
    else:
        print("Nutrition ignorée (pas de dossier d'images ou option --skip-nutrition).")

    # 2. Agrégation journalière
    daily = build_daily_table(P["raw_dir"], P["raw_dir"] / cfg["participants_overview"], food_daily)
    daily.to_csv(P["interim_dir"] / "daily_raw.csv", index=False)
    print(f"Table brute : {daily.shape[0]} lignes, {daily.shape[1]} colonnes, "
          f"{daily['participant_id'].nunique()} participants")

    # 3. Prétraitement
    clean, report = run_preprocessing(daily, cfg)
    missing_report(clean).to_csv(P["reports_dir"] / "missing_report.csv")

    # 4. Charge, indice de performance, cibles
    df = add_load_metrics(clean)
    df = compute_performance_index(df, cfg)
    df = add_targets(df, cfg["modeling"]["injury_horizon_days"])
    df.to_csv(P["processed_dir"] / "test_dataset.csv", index=False)

    # 5. Variables temporelles et modèles
    table = add_temporal_features(df)
    table.to_csv(P["processed_dir"] / "model_table.csv", index=False)
    feats = select_feature_columns(table, cfg)
    print(f"{len(feats)} variables candidates")

    perf_res, _ = train_performance_model(table, feats, cfg, P["reports_dir"], P["models_dir"])
    inj_res, _ = train_injury_model(table, feats, cfg, P["reports_dir"], P["models_dir"])

    out = {"preprocessing": report, "performance_model": perf_res, "injury_model": inj_res}
    with open(P["reports_dir"] / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False, default=_json_default)
    print("Terminé. Résultats dans", P["reports_dir"] / "metrics.json")


if __name__ == "__main__":
    main()