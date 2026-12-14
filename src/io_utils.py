"""Lecture des fichiers bruts et agrégation à la maille journalière.

Chaque fonction retourne un DataFrame indexé par `date` (un jour = une ligne),
ou None si le fichier est absent ou vide.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

_FORMATS = ("%m/%d/%y %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S.%f", "%Y-%m-%dT%H:%M:%S")
_TZ_SUFFIX = r"(?<=:\d{2})(\.\d+)?(Z|[+-]\d{2}:?\d{2})$"


def parse_datetime(values, utc: bool = False) -> pd.Series:
    """Parse des dates hétérogènes en datetime naïf (sans fuseau)."""
    s = pd.Series(values)
    if utc:
        return pd.to_datetime(s, errors="coerce", utc=True).dt.tz_localize(None)
    sample = s.dropna().head(200)
    for fmt in _FORMATS:
        if len(sample) and pd.to_datetime(sample, format=fmt, errors="coerce").notna().mean() > 0.95:
            return pd.to_datetime(s, format=fmt, errors="coerce")
    cleaned = s.astype(str).str.replace(_TZ_SUFFIX, "", regex=True)
    return pd.to_datetime(cleaned, errors="coerce", format="mixed")


def read_json_records(path: Path):
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def find_col(df: pd.DataFrame, *keywords: str, exclude: tuple = ()):
    for c in df.columns:
        lc = str(c).lower()
        if any(k in lc for k in keywords) and not any(e in lc for e in exclude):
            return c
    return None


def _num(df: pd.DataFrame, name: str) -> pd.Series:
    if name in df.columns:
        return pd.to_numeric(df[name], errors="coerce")
    return pd.Series(np.nan, index=df.index)


def _finish(out: pd.DataFrame) -> pd.DataFrame:
    out = out[out.index.notna()]
    out.index.name = "date"
    return out


# ----------------------------------------------------------------------------
# Fitbit
# ----------------------------------------------------------------------------
def _load_minute(path: Path, agg: dict, scale: float = 1.0):
    recs = read_json_records(path)
    if not recs:
        return None
    df = pd.DataFrame(recs)
    df["dt"] = parse_datetime(df["dateTime"])
    df["v"] = pd.to_numeric(df["value"], errors="coerce") * scale
    df["date"] = df["dt"].dt.normalize()
    df = df.dropna(subset=["date"])
    return _finish(df.groupby("date")["v"].agg(**agg))


def load_heart_rate(path: Path):
    recs = read_json_records(path)
    if not recs:
        return None
    df = pd.DataFrame(recs)
    df["dt"] = parse_datetime(df["dateTime"])
    bpm = df["value"].map(lambda x: x.get("bpm") if isinstance(x, dict) else x)
    df["v"] = pd.to_numeric(bpm, errors="coerce")
    df = df.dropna(subset=["dt", "v"])
    df = df[df["v"] > 0]
    df["date"] = df["dt"].dt.normalize()
    g = df.groupby("date")
    out = pd.DataFrame({
        "hr_mean": g["v"].mean(),
        "hr_min": g["v"].min(),
        "hr_max": g["v"].max(),
        "hr_std": g["v"].std(),
        "hr_minutes": g["dt"].apply(lambda x: x.dt.floor("min").nunique()),
    })
    return _finish(out)


def load_resting_hr(path: Path):
    recs = read_json_records(path)
    if not recs:
        return None
    rows = []
    for r in recs:
        v = r.get("value")
        val = v.get("value") if isinstance(v, dict) else v
        rows.append({"date": pd.to_datetime(r.get("dateTime"), errors="coerce"), "rhr": val})
    df = pd.DataFrame(rows).dropna(subset=["date"])
    df["date"] = df["date"].dt.normalize()
    df["rhr"] = pd.to_numeric(df["rhr"], errors="coerce").replace(0, np.nan)
    return _finish(df.groupby("date")[["rhr"]].mean())


def load_hr_zones(path: Path):
    recs = read_json_records(path)
    if not recs:
        return None
    names = {"BELOW_DEFAULT_ZONE_1": "zone_below_min", "IN_DEFAULT_ZONE_1": "zone_fatburn_min",
             "IN_DEFAULT_ZONE_2": "zone_cardio_min", "IN_DEFAULT_ZONE_3": "zone_peak_min"}
    rows = []
    for r in recs:
        v = r.get("value") or {}
        z = v.get("valuesInZones", {}) if isinstance(v, dict) else {}
        row = {"date": pd.to_datetime(r.get("dateTime"), errors="coerce")}
        row.update({names[k]: z.get(k) for k in names})
        rows.append(row)
    df = pd.DataFrame(rows).dropna(subset=["date"])
    df["date"] = df["date"].dt.normalize()
    for c in names.values():
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return _finish(df.groupby("date")[list(names.values())].sum(min_count=1))


def load_exercise(path: Path):
    recs = read_json_records(path)
    if not recs:
        return None
    df = pd.DataFrame(recs)
    tcol = "startTime" if "startTime" in df.columns else find_col(df, "start")
    if tcol is None:
        return None
    df["date"] = parse_datetime(df[tcol]).dt.normalize()
    df = df.dropna(subset=["date"])
    df["dur"] = _num(df, "duration") / 60000.0  # millisecondes vers minutes
    df["cal"] = _num(df, "calories")
    df["hr"] = _num(df, "averageHeartRate")
    df["st"] = _num(df, "steps")
    df["dist"] = _num(df, "distance")
    out = df.groupby("date").agg(
        n_ex_sessions=("dur", "size"), ex_duration_min=("dur", "sum"),
        ex_calories=("cal", "sum"), ex_avg_hr=("hr", "mean"),
        ex_steps=("st", "sum"), ex_distance_km=("dist", "sum"))
    return _finish(out)


def load_sleep(path: Path):
    recs = read_json_records(path)
    if not recs:
        return None
    rows = []
    for r in recs:
        summary = (r.get("levels") or {}).get("summary") or {}

        def mins(key):
            return (summary.get(key) or {}).get("minutes", np.nan)

        rows.append({
            "date": pd.to_datetime(r.get("dateOfSleep"), errors="coerce"),
            "asleep": r.get("minutesAsleep"), "awake": r.get("minutesAwake"),
            "tib": r.get("timeInBed"), "eff": r.get("efficiency"),
            "latency": r.get("minutesToFallAsleep"),
            "deep": mins("deep"), "light": mins("light"), "rem": mins("rem"), "wake": mins("wake"),
        })
    df = pd.DataFrame(rows).dropna(subset=["date"])
    for c in df.columns.drop("date"):
        df[c] = pd.to_numeric(df[c], errors="coerce")

    def s(x):
        return x.sum(min_count=1)

    out = df.groupby("date").agg(
        sleep_minutes_asleep=("asleep", s), sleep_minutes_awake=("awake", s),
        sleep_time_in_bed=("tib", s), sleep_efficiency=("eff", "mean"),
        sleep_latency_min=("latency", "mean"), sleep_deep_min=("deep", s),
        sleep_light_min=("light", s), sleep_rem_min=("rem", s),
        sleep_wake_stage_min=("wake", s), n_sleep_logs=("asleep", "size"))
    return _finish(out)


def load_sleep_score(path: Path):
    if not path.exists():
        return None
    df = pd.read_csv(path)
    tcol = find_col(df, "timestamp", "date")
    if tcol is None or df.empty:
        return None
    df["date"] = parse_datetime(df[tcol]).dt.normalize()
    df = df.dropna(subset=["date"])
    num = df.drop(columns=[tcol]).select_dtypes("number")
    num = num.drop(columns=[c for c in num.columns if "entry_id" in c.lower()], errors="ignore")
    num.columns = ["ss_" + c.lower() for c in num.columns]
    num["date"] = df["date"]
    return _finish(num.groupby("date").mean())


# ----------------------------------------------------------------------------
# Questionnaire (googledocs)
# ----------------------------------------------------------------------------
_NO = {"", "0", "no", "non", "false", "none", "nan", "n/a"}
_YES = {"yes", "oui", "true", "1", "y"}


def load_reporting(path: Path):
    if not path.exists():
        return None
    df = pd.read_csv(path)
    dcol = find_col(df, "date")
    if dcol is None or df.empty:
        return None
    df["date"] = parse_datetime(df[dcol]).dt.normalize()
    df = df.dropna(subset=["date"])
    meal_cols = [c for c in df.columns if any(k in str(c).lower() for k in ("breakfast", "lunch", "dinner", "evening", "snack"))]
    if meal_cols:
        declared = df[meal_cols].apply(lambda s: s.notna() & ~s.astype(str).str.strip().str.lower().isin(_NO))
        df["n_meals_declared"] = declared.sum(axis=1)
    out = pd.DataFrame({"date": df["date"]})
    out["n_meals_declared"] = df.get("n_meals_declared", np.nan)
    wcol = find_col(df, "weight")
    out["weight_kg"] = pd.to_numeric(df[wcol], errors="coerce") if wcol else np.nan
    fcol = find_col(df, "fluid", "drink", "glass")
    out["fluid_glasses"] = pd.to_numeric(df[fcol], errors="coerce") if fcol else np.nan
    acol = find_col(df, "alcohol")
    out["alcohol"] = df[acol].astype(str).str.strip().str.lower().isin(_YES).astype(float) if acol else np.nan
    return _finish(out.groupby("date").agg(
        weight_kg=("weight_kg", "mean"), fluid_glasses=("fluid_glasses", "max"),
        alcohol=("alcohol", "max"), n_meals_declared=("n_meals_declared", "max")))


# ----------------------------------------------------------------------------
# pmsys
# ----------------------------------------------------------------------------
def load_wellness(path: Path):
    if not path.exists():
        return None
    df = pd.read_csv(path)
    tcol = find_col(df, "time", "date")
    if tcol is None or df.empty:
        return None
    df["date"] = parse_datetime(df[tcol], utc=True).dt.normalize()
    mapping = {}
    for c in df.columns:
        lc = str(c).lower()
        if "area" in lc:
            mapping[c] = "soreness_area"
        elif "fatigue" in lc:
            mapping[c] = "fatigue"
        elif "mood" in lc:
            mapping[c] = "mood"
        elif "readiness" in lc:
            mapping[c] = "readiness"
        elif "sleep" in lc and "dur" in lc:
            mapping[c] = "sleep_duration_h"
        elif "sleep" in lc and "qual" in lc:
            mapping[c] = "sleep_quality"
        elif "sore" in lc:
            mapping[c] = "soreness"
        elif "stress" in lc:
            mapping[c] = "stress"
    df = df.rename(columns=mapping).dropna(subset=["date"])
    if "soreness_area" in df:
        df["soreness_n_areas"] = df["soreness_area"].map(
            lambda x: 0 if pd.isna(x) else len(re.findall(r"[A-Za-z_]{3,}", str(x))))
    keep = [c for c in ["fatigue", "mood", "readiness", "sleep_duration_h", "sleep_quality",
                        "soreness", "stress", "soreness_n_areas"] if c in df.columns]
    for c in keep:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return _finish(df.groupby("date")[keep].mean())


def load_srpe(path: Path):
    if not path.exists():
        return None
    df = pd.read_csv(path)
    tcol = find_col(df, "end", "time", "date")
    dcol = find_col(df, "duration")
    rcol = find_col(df, "perceived", "rpe", "exert")
    if None in (tcol, dcol, rcol) or df.empty:
        return None
    acol = find_col(df, "activity", "type")
    df["date"] = parse_datetime(df[tcol]).dt.normalize()
    df["dur"] = pd.to_numeric(df[dcol], errors="coerce")
    df["rpe"] = pd.to_numeric(df[rcol], errors="coerce")
    df["load"] = df["rpe"] * df["dur"]  # sRPE = RPE x durée (Foster, 2001)
    df["act"] = df[acol].astype(str) if acol else ""
    df = df.dropna(subset=["date"])
    out = df.groupby("date").agg(
        srpe_load=("load", lambda x: x.sum(min_count=1)),
        srpe_duration_min=("dur", lambda x: x.sum(min_count=1)),
        srpe_rpe_mean=("rpe", "mean"), srpe_rpe_max=("rpe", "max"),
        n_srpe_sessions=("dur", "size"),
        srpe_activities=("act", lambda x: ";".join(sorted(set(x)))))
    return _finish(out)


def load_injury(path: Path):
    if not path.exists():
        return None
    df = pd.read_csv(path)
    if df.empty:
        return pd.DataFrame(columns=["injury_onset", "injury_severity", "injury_n_events", "injury_text"],
                            index=pd.DatetimeIndex([], name="date"))
    dcol = find_col(df, "date", "time") or df.columns[0]
    date = parse_datetime(df[dcol])
    if date.isna().mean() > 0.5:
        digits = df[dcol].astype(str).str.replace(r"\D", "", regex=True).str[:8]
        date = pd.to_datetime(digits, format="%Y%m%d", errors="coerce")
    txt = df.drop(columns=[dcol]).astype(str).agg(" ".join, axis=1).str.lower()
    out = pd.DataFrame({"date": date.dt.normalize(),
                        "sev": np.where(txt.str.contains("major"), 2, 1), "txt": txt})
    out = out.dropna(subset=["date"])
    res = out.groupby("date").agg(injury_severity=("sev", "max"), injury_n_events=("sev", "size"),
                                  injury_text=("txt", lambda x: " | ".join(x)))
    res["injury_onset"] = 1
    return _finish(res)


def load_overview(path: Path):
    if not path.exists():
        return None
    df = pd.read_excel(path)
    idcol = find_col(df, "participant") or df.columns[0]

    def norm(x):
        m = re.search(r"(\d+)", str(x))
        return f"p{int(m.group(1)):02d}" if m else str(x)

    out = pd.DataFrame({"participant_id": df[idcol].map(norm)})
    for c in df.columns:
        if str(c).lower().strip() in {"age", "height", "gender", "sex"}:
            out[f"static_{str(c).lower().strip()}"] = df[c]
    return out.drop_duplicates("participant_id")