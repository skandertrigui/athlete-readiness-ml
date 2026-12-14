"""Assemblage de toutes les sources dans une table (participant_id, date)."""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from . import io_utils as io


def load_participant(pdir: Path) -> pd.DataFrame:
    fb, gd, pm = pdir / "fitbit", pdir / "googledocs", pdir / "pmsys"
    frames = {
        "calories": io._load_minute(fb / "calories.json", {"calories_day": "sum"}),
        "distance": io._load_minute(fb / "distance.json", {"distance_km": "sum"}, scale=1e-5),  # cm vers km
        "steps": io._load_minute(fb / "steps.json", {"steps": "sum"}),
        "hr": io.load_heart_rate(fb / "heart_rate.json"),
        "rhr": io.load_resting_hr(fb / "resting_heart_rate.json"),
        "zones": io.load_hr_zones(fb / "time_in_heart_rate_zones.json"),
        "exercise": io.load_exercise(fb / "exercise.json"),
        "sleep": io.load_sleep(fb / "sleep.json"),
        "sleep_score": io.load_sleep_score(fb / "sleep_score.csv"),
        "report": io.load_reporting(gd / "reporting.csv"),
        "wellness": io.load_wellness(pm / "wellness.csv"),
        "srpe": io.load_srpe(pm / "srpe.csv"),
        "injury": io.load_injury(pm / "injury.csv"),
    }
    found = [k for k, v in frames.items() if v is not None]
    print(f"[{pdir.name}] sources lues : {', '.join(found)}")
    frames = {k: v for k, v in frames.items() if v is not None and len(v.columns)}

    anchors = [frames[k].index for k in ("steps", "hr", "wellness", "srpe", "sleep") if k in frames and len(frames[k])]
    if not anchors:
        anchors = [v.index for v in frames.values() if len(v)]
    lo, hi = min(i.min() for i in anchors), max(i.max() for i in anchors)
    calendar = pd.date_range(lo, hi, freq="D", name="date")
    df = pd.concat([v[~v.index.duplicated()] for v in frames.values()], axis=1).reindex(calendar)

    # Absence de ligne = absence d'événement pour les sources événementielles
    if "srpe" in frames:
        for c in ("srpe_load", "srpe_duration_min", "n_srpe_sessions"):
            df[c] = df[c].fillna(0)
    if "exercise" in frames:
        for c in ("n_ex_sessions", "ex_duration_min", "ex_calories", "ex_steps", "ex_distance_km"):
            df[c] = df[c].fillna(0)
    if (pm / "injury.csv").exists():
        for c in ("injury_onset", "injury_severity", "injury_n_events"):
            df[c] = df[c].fillna(0) if c in df else 0
    if "hr" in frames:
        df["hr_minutes"] = df["hr_minutes"].fillna(0)
    df = df.reset_index()
    df.insert(0, "participant_id", pdir.name)
    return df


def build_daily_table(raw_dir: Path, overview_path: Path | None = None, food_daily: pd.DataFrame | None = None) -> pd.DataFrame:
    raw_dir = Path(raw_dir)
    pdirs = sorted(p for p in raw_dir.iterdir() if p.is_dir() and re.fullmatch(r"p\d+", p.name))
    if not pdirs:
        raise FileNotFoundError(f"Aucun dossier participant (p01, p03...) dans {raw_dir}. Voir le README.")
    df = pd.concat([load_participant(p) for p in pdirs], ignore_index=True)
    if overview_path is not None:
        ov = io.load_overview(Path(overview_path))
        if ov is not None:
            df = df.merge(ov, on="participant_id", how="left")
    if food_daily is not None and len(food_daily):
        df = df.merge(food_daily, on=["participant_id", "date"], how="left")
    return df.sort_values(["participant_id", "date"]).reset_index(drop=True)