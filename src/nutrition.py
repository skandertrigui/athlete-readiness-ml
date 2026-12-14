"""Lecture des métadonnées EXIF des photos de repas et estimation nutritionnelle.

Toutes les photos reçoivent une date et une estimation. Seules `max_images` d'entre elles, réparties
équitablement entre participants, sont envoyées au modèle de vision. Les autres passent par le repli
heuristique, qui n'est pas une mesure (voir la colonne `method`).

Usage :
    python -m src.nutrition --backend auto --max-images 150
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
import re
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

try:  # format HEIC des photos de téléphone
    from pillow_heif import register_heif_opener
    register_heif_opener()
except Exception:
    pass

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".heic", ".heif", ".tif", ".tiff"}
EXIF_IFD = 0x8769
TAG_ORIGINAL, TAG_DIGITIZED, TAG_MODIFIED = 36867, 36868, 306


# ----------------------------------------------------------------------------
# 1. Métadonnées
# ----------------------------------------------------------------------------
def read_exif_datetime(path: Path):
    """Retourne (datetime, source). Ordre : prise de vue, numérisation, modification, mtime."""
    candidates = []
    try:
        with Image.open(path) as img:
            exif = img.getexif()
            try:
                ifd = exif.get_ifd(EXIF_IFD)
            except Exception:
                ifd = {}
            if ifd.get(TAG_ORIGINAL):
                candidates.append((ifd[TAG_ORIGINAL], "exif_original"))
            if ifd.get(TAG_DIGITIZED):
                candidates.append((ifd[TAG_DIGITIZED], "exif_digitized"))
            if exif.get(TAG_MODIFIED):
                candidates.append((exif[TAG_MODIFIED], "exif_modified"))
    except Exception:
        pass
    for raw, src in candidates:
        if isinstance(raw, bytes):
            raw = raw.decode(errors="ignore")
        raw = str(raw).replace("\x00", "").strip()[:19]
        for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S"):
            try:
                return datetime.strptime(raw, fmt), src
            except ValueError:
                continue
    return datetime.fromtimestamp(Path(path).stat().st_mtime), "file_mtime"


def assign_day(dt: datetime, cutoff_hour: int = 4):
    return (dt - timedelta(hours=cutoff_hour)).date()


def meal_slot(hour: int) -> str:
    if 4 <= hour < 10:
        return "breakfast"
    if 10 <= hour < 15:
        return "lunch"
    if 15 <= hour < 18:
        return "snack"
    if 18 <= hour < 22:
        return "dinner"
    return "late_snack"


def infer_participant(rel_path: Path) -> str:
    for part in rel_path.parts:
        m = re.fullmatch(r"[pP](\d{1,2})", part)
        if m:
            return f"p{int(m.group(1)):02d}"
    return "unknown"


def build_image_index(images_dir: Path, cutoff_hour: int = 4) -> pd.DataFrame:
    files = sorted(p for p in Path(images_dir).rglob("*") if p.suffix.lower() in IMAGE_EXT)
    rows = []
    for p in files:
        dt, src = read_exif_datetime(p)
        rel = p.relative_to(images_dir)
        rows.append({"participant_id": infer_participant(rel), "file": str(rel), "datetime": dt,
                     "datetime_source": src, "date": pd.Timestamp(assign_day(dt, cutoff_hour)),
                     "meal_slot": meal_slot(dt.hour)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# 2. Répartition du quota d'images envoyées au modèle
# ----------------------------------------------------------------------------
def allocate_quota(counts: dict, total: int) -> dict:
    """Répartit `total` entre participants à parts égales. Si l'un a moins d'images que sa part,
    le reste est redistribué aux autres."""
    quota = {k: 0 for k in counts}
    remaining = min(int(total), sum(counts.values()))
    active = sorted(k for k, v in counts.items() if v > 0)
    while remaining > 0 and active:
        share = max(remaining // len(active), 1)
        for k in list(active):
            give = min(share, counts[k] - quota[k], remaining)
            quota[k] += give
            remaining -= give
            if quota[k] >= counts[k]:
                active.remove(k)
            if remaining == 0:
                break
    return quota


def mark_vlm_eligible(index: pd.DataFrame, max_images: int | None) -> pd.DataFrame:
    """Ajoute `vlm_eligible`. Dans chaque participant, les images retenues sont espacées
    régulièrement dans le temps, pour couvrir toute la période plutôt que les premiers jours."""
    index = index.copy().reset_index(drop=True)
    if not max_images or max_images >= len(index):
        index["vlm_eligible"] = True
        return index
    counts = index.groupby("participant_id").size().to_dict()
    quota = allocate_quota(counts, int(max_images))
    index["vlm_eligible"] = False
    for pid, g in index.groupby("participant_id"):
        n = quota.get(pid, 0)
        if n <= 0:
            continue
        g = g.sort_values("datetime")
        pos = np.unique(np.linspace(0, len(g) - 1, n).round().astype(int))
        index.loc[g.index[pos], "vlm_eligible"] = True
    print("Quota d'images envoyées au modèle par participant :", quota)
    return index


# ----------------------------------------------------------------------------
# 3. Estimation nutritionnelle
# ----------------------------------------------------------------------------
PROMPT = (
    "You are a sports dietitian. Estimate the total energy and macronutrients of the meal in the photo, "
    "using visible portion sizes. Reply with one JSON object only, no text around it: "
    '{"items":[{"name":str,"grams":number}],"kcal":number,"protein_g":number,"carbs_g":number,'
    '"fat_g":number,"confidence":number between 0 and 1}. '
    "If there is no food (water, empty plate, unrelated picture), return zeros and confidence 0."
)

SLOT_PRIOR_KCAL = {"breakfast": 450, "lunch": 700, "snack": 250, "dinner": 750, "late_snack": 250}
ENERGY_SHARE = (0.20, 0.50, 0.30)  # protéines, glucides, lipides


class HeuristicEstimator:
    """Repli hors ligne : valeur moyenne par créneau horaire. Ce n'est pas une mesure."""
    method = "heuristic"

    def estimate(self, path: Path, slot: str) -> dict:
        kcal = SLOT_PRIOR_KCAL.get(slot, 400)
        p, c, f = ENERGY_SHARE
        return {"kcal": float(kcal), "protein_g": kcal * p / 4, "carbs_g": kcal * c / 4,
                "fat_g": kcal * f / 9, "confidence": 0.2, "method": self.method}


def _prepare_image_bytes(path: Path, max_side: int) -> bytes:
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        img.thumbnail((max_side, max_side))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def _is_rate_limit(msg: str) -> bool:
    m = msg.lower()
    return "429" in m or "resource_exhausted" in m or "quota" in m or "rate" in m


class VLMEstimator:
    """Estimation par Gemini. Chaque résultat obtenu est écrit tout de suite dans le cache disque,
    donc une interruption ne fait rien perdre et une relance n'envoie jamais deux fois la même image."""
    method = "vlm"

    def __init__(self, model: str, max_side: int, cache_path: Path, min_interval_s: float = 6.0,
                 time_budget_min: float | None = 15, retries: int = 3):
        from google import genai  # import tardif : la bibliothèque reste optionnelle
        from google.genai import types
        self._types = types
        self.client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
        self.model, self.max_side, self.retries = model, max_side, retries
        self.min_interval_s = float(min_interval_s)
        self.budget_s = float(time_budget_min) * 60 if time_budget_min else None
        self.cache_path = Path(cache_path)
        self.cache = self._load_cache()
        self.fallback = HeuristicEstimator()
        self.disabled_reason = None
        self.started_at = None
        self.last_call = 0.0
        self.consecutive_failures = 0
        self.n_api_ok = 0
        self.n_cache_hits = 0
        self.n_fallback = 0

    # --- cache -------------------------------------------------------------
    def _load_cache(self) -> dict:
        cache = {}
        if not self.cache_path.exists():
            return cache
        for line in self.cache_path.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
                cache[rec.pop("key")] = rec
            except (json.JSONDecodeError, KeyError):
                continue  # ligne tronquée par une interruption : on l'ignore
        return cache

    def _save(self, key: str, res: dict) -> None:
        self.cache[key] = res
        with open(self.cache_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"key": key, **res}) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def _key(self, path: Path) -> str:
        return hashlib.sha1(Path(path).read_bytes() + self.model.encode()).hexdigest()

    # --- appel API -----------------------------------------------------------
    def _throttle(self) -> None:
        if self.started_at is None:
            self.started_at = time.monotonic()
        wait = self.last_call + self.min_interval_s - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        self.last_call = time.monotonic()

    def _parse(self, resp) -> dict:
        text = resp.text or ""
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            raise ValueError("réponse sans JSON")
        data = json.loads(m.group(0))
        return {"kcal": float(np.clip(data.get("kcal", 0), 0, 2500)),
                "protein_g": float(np.clip(data.get("protein_g", 0), 0, 200)),
                "carbs_g": float(np.clip(data.get("carbs_g", 0), 0, 400)),
                "fat_g": float(np.clip(data.get("fat_g", 0), 0, 200)),
                "confidence": float(np.clip(data.get("confidence", 0.5), 0, 1)), "method": self.method}

    def _call_api(self, path: Path):
        t = self._types
        img = _prepare_image_bytes(path, self.max_side)
        cfg = t.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.2,
            max_output_tokens=800,
        )
        for attempt in range(1, self.retries + 1):
            self._throttle()
            try:
                resp = self.client.models.generate_content(
                    model=self.model,
                    contents=[t.Part.from_bytes(data=img, mime_type="image/jpeg"), PROMPT],
                    config=cfg)
                res = self._parse(resp)
                self.consecutive_failures = 0
                return res
            except Exception as e:  # noqa: BLE001
                msg = str(e)
                if "perday" in msg.lower().replace(" ", "").replace("_", ""):
                    self.disabled_reason = "quota journalier atteint"
                    return None
                time.sleep(20 * attempt if _is_rate_limit(msg) else 2 ** attempt)
        self.consecutive_failures += 1
        if self.consecutive_failures >= 5:
            self.disabled_reason = "5 échecs consécutifs"
        return None

    def _fallback(self, slot: str) -> dict:
        res = self.fallback.estimate(None, slot)
        res["method"] = "heuristic_fallback"
        self.n_fallback += 1
        return res

    def estimate(self, path: Path, slot: str) -> dict:
        key = self._key(path)
        if key in self.cache:
            self.n_cache_hits += 1
            return dict(self.cache[key])
        if self.disabled_reason is None and self.budget_s and self.started_at is not None \
                and time.monotonic() - self.started_at > self.budget_s:
            self.disabled_reason = "budget de temps atteint"
        if self.disabled_reason is not None:
            return self._fallback(slot)
        res = self._call_api(path)
        if res is None:
            return self._fallback(slot)
        self._save(key, res)
        self.n_api_ok += 1
        return dict(res)

    def summary(self) -> str:
        txt = (f"{self.n_api_ok} appels réussis, {self.n_cache_hits} lus dans le cache, "
               f"{self.n_fallback} en repli")
        if self.disabled_reason:
            txt += f" (appels arrêtés : {self.disabled_reason})"
        return txt


def resolve_backend(requested: str) -> str:
    has_key = bool(os.getenv("GEMINI_API_KEY"))
    if requested == "auto":
        if has_key:
            try:
                from google import genai  # noqa: F401
                return "vlm"
            except ImportError:
                print("google-genai n'est pas installé : repli heuristique.")
        return "heuristic"
    if requested == "vlm" and not has_key:
        print("GEMINI_API_KEY absente : repli heuristique.")
        return "heuristic"
    return requested


def estimate_images(index: pd.DataFrame, images_dir: Path, backend: str, cfg_nut: dict, out_dir: Path) -> pd.DataFrame:
    from tqdm import tqdm
    heur = HeuristicEstimator()
    vlm = None
    if backend == "vlm":
        vlm = VLMEstimator(cfg_nut["model"], cfg_nut["max_image_side"], Path(out_dir) / "nutrition_cache.jsonl",
                           cfg_nut.get("min_interval_s", 6.0), cfg_nut.get("time_budget_min"),
                           cfg_nut.get("max_retries", 3))
    results = {}
    if vlm is not None:
        # Ordre entrelacé : si le budget de temps s'épuise, tous les participants sont touchés de la même façon.
        elig = index[index["vlm_eligible"]].copy()
        elig["_rank"] = elig.groupby("participant_id").cumcount() / elig.groupby("participant_id")["file"].transform("size")
        elig = elig.sort_values(["_rank", "participant_id"])
        for i, rec in tqdm(list(elig.iterrows()), desc="nutrition (vlm)"):
            results[i] = vlm.estimate(Path(images_dir) / rec["file"], rec["meal_slot"])
    for i, rec in index.iterrows():
        if i not in results:
            results[i] = heur.estimate(None, rec["meal_slot"])
    if vlm is not None:
        print("Gemini :", vlm.summary())
    est = pd.DataFrame([results[i] for i in index.index])
    return pd.concat([index.reset_index(drop=True), est], axis=1)


def _method_of_day(x: pd.Series) -> str:
    vals = set(x)
    return next(iter(vals)) if len(vals) == 1 else "mixed"


def aggregate_daily(est: pd.DataFrame) -> pd.DataFrame:
    g = est.groupby(["participant_id", "date"])
    out = g.agg(n_food_photos=("file", "size"), kcal_est=("kcal", "sum"), protein_g=("protein_g", "sum"),
                carbs_g=("carbs_g", "sum"), fat_g=("fat_g", "sum"),
                nutrition_confidence=("confidence", "mean"),
                nutrition_method=("method", _method_of_day),
                exif_fallback_share=("datetime_source", lambda x: float((x == "file_mtime").mean())))
    out["nutrition_complete"] = (out["n_food_photos"] >= 3).astype(int)
    return out.reset_index()


def run_nutrition(images_dir: Path, out_dir: Path, cfg: dict) -> pd.DataFrame:
    nut = cfg["nutrition"]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    index = build_image_index(images_dir, nut["day_cutoff_hour"])
    if index.empty:
        print("Aucune image trouvée, nutrition ignorée.")
        return pd.DataFrame()
    backend = resolve_backend(nut["backend"])
    print(f"{len(index)} images, backend nutrition : {backend}")
    index = mark_vlm_eligible(index, nut.get("max_images") if backend == "vlm" else None)
    est = estimate_images(index, images_dir, backend, nut, out_dir)
    est.to_csv(out_dir / "food_images_estimates.csv", index=False)
    print(est["method"].value_counts().to_string())
    daily = aggregate_daily(est)
    daily.to_csv(out_dir / "food_daily.csv", index=False)
    return daily


if __name__ == "__main__":
    from .config import load_config
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--backend", default=None, choices=["auto", "vlm", "heuristic"])
    ap.add_argument("--max-images", type=int, default=None, help="Plafond d'images envoyées au modèle")
    ap.add_argument("--time-budget", type=float, default=None, help="Budget de temps en minutes")
    a = ap.parse_args()
    cfg = load_config()
    if a.backend:
        cfg["nutrition"]["backend"] = a.backend
    if a.max_images is not None:
        cfg["nutrition"]["max_images"] = a.max_images
    if a.time_budget is not None:
        cfg["nutrition"]["time_budget_min"] = a.time_budget
    run_nutrition(Path(a.images or cfg["paths"]["food_images_dir"]), Path(a.out or cfg["paths"]["interim_dir"]), cfg)