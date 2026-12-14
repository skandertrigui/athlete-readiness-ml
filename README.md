# Indice de performance et risque de blessure à partir de données de lifelogging

Pipeline de machine learning reproductible qui agrège des données de montre connectée (Fitbit), de questionnaires quotidiens (wellness) et de charge d'entraînement (sRPE), enrichies par une estimation nutritionnelle multimodale (Gemini VLM avec repli heuristique). Il construit un **indice de performance journalier (0 à 100)** et entraîne deux modèles prédictifs :
1. **Régression :** prévision de l'indice de performance à $J+1$.
2. **Classification :** prévision de la survenue d'une blessure sur l'horizon $J+1 \dots J+H$ ($H = 7$ jours par défaut).

---

## Architecture du dépôt

```text
athlete-readiness-ml/
├── config.yaml                  # Paramètres globaux (chemins, nutrition, horizon, modèles)
├── Makefile                     # Raccourcis d'exécution (pipeline, tests, notebook)
├── requirements.txt             # Dépendances Python épinglées
├── .env.example                 # Modèle des variables d'environnement
├── notebooks/
│   └── analysis.ipynb           # Analyse exploratoire, ablation et interprétabilité
├── reports/
│   ├── metrics.json             # Métriques complètes, hyperparamètres et importances
│   ├── missing_report.csv       # Audit des valeurs manquantes par variable
│   └── figures/                 # Graphiques SHAP, courbes PR et calibration
├── src/
│   ├── build_dataset.py         # Lecture et fusion multi-sources par participant/jour
│   ├── config.py                # Chargement de config.yaml et des variables .env
│   ├── features.py              # Ingénierie temporelle (lags, fenêtres glissantes, ACWR)
│   ├── io_utils.py              # Lecture/écriture sécurisée et gestion EXIF
│   ├── models.py                # Validation temporelle, LightGBM, baselines et SHAP
│   ├── nutrition.py             # Extraction nutritionnelle (Gemini VLM + repli heuristique)
│   ├── performance_index.py     # Calcul causal de l'indice de préparation (0-100)
│   ├── preprocessing.py         # Bornes physiologiques, écrêtage et gestion des manquants
│   └── run_pipeline.py          # Point d'entrée principal de bout en bout
└── tests/
    └── test_logic.py            # Tests unitaires de non-fuite temporelle et de cohérence
```

## Installation

Prérequis : Python 3.10 ou plus récent.

### Linux ou macOS

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

### Windows (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

(Si PowerShell bloque l'activation du script : `Set-ExecutionPolicy -Scope Process Bypass`.)

## Données

Les données brutes et intermédiaires ne sont pas versionnées (`data/` est dans `.gitignore`). Placer les fichiers sources dans `data/raw/` :

```text
data/raw/
├── p01/ p03/ p05/ ...             # Un dossier par participant (fitbit, googledocs, pmsys)
├── participant-overview.xlsx      # Métadonnées des participants
└── food-images/                   # Photos de repas (facultatif)
```

Le répertoire source peut être configuré sans modifier le code via l'option `--raw-dir`, la variable `DATA_RAW_DIR` dans `.env`, ou la clé `paths.raw_dir` dans `config.yaml`.

## Exécution

### Pipeline et tests

```bash
# Exécution complète de bout en bout (avec nutrition si disponible)
python -m src.run_pipeline

# Exécution rapide et 100 % locale sans traitement des photos de repas
python -m src.run_pipeline --skip-nutrition

# Personnaliser l'horizon de prédiction de blessure, le dossier source ou la config
python -m src.run_pipeline --horizon 14 --raw-dir data/raw --config config.yaml

# Lancer la suite de tests unitaires (non-fuite temporelle, métriques, prétraitement)
python -m pytest -q

# Exécuter le notebook d'analyse
make notebook
```

### Sorties générées

| Fichier / Dossier | Description |
|---|---|
| `data/processed/test_dataset.csv` | Base nettoyée (1 ligne par participant et par jour) avec indice de performance et cibles |
| `data/processed/model_table.csv` | Table complète incluant toutes les variables explicatives temporelles |
| `data/interim/food_images_estimates.csv` | Estimation nutritionnelle par photo (date, créneau horaire, méthode utilisée) |
| `data/interim/food_daily.csv` | Apports nutritionnels agrégés par participant et par jour |
| `data/interim/nutrition_cache.jsonl` | Cache des réponses Gemini VLM (reprise sans double appel) |
| `reports/metrics.json` | Métriques de performance, baselines, calibration et importances des variables |
| `reports/missing_report.csv` | Taux de valeurs manquantes avant et après fusion |
| `reports/figures/*.png` | Graphiques SHAP, courbes précision-rappel et prédictions vs observations |
| `models/` | Artefacts des modèles entraînés sérialisés (joblib) |

## Extraction nutritionnelle (`src.nutrition`)

Le module `python -m src.nutrition` extrait l'horodatage EXIF de chaque photo (date de prise de vue en priorité, puis numérisation, modification, et date du fichier en dernier recours, tracée dans `exif_fallback_share`). Toute photo prise avant 4 h 00 est rattachée à la journée de la veille.

L'estimation des calories et macronutriments repose sur trois niveaux de repli, enregistrés dans la colonne `method` :

| `method` | Signification |
|---|---|
| `vlm` | Estimation directe par le modèle de vision Gemini |
| `heuristic` | Valeur moyenne par créneau horaire (photo hors quota ou aucune clé `GEMINI_API_KEY` configurée) |
| `heuristic_fallback` | Repli automatique par créneau en cas d'erreur API, de quota atteint ou de dépassement du budget temps |

Dans `food_daily.csv`, `nutrition_method` prend la valeur `mixed` lorsqu'une journée combine plusieurs méthodes.

**Reproductibilité sans clé API :** si `GEMINI_API_KEY` est absente de `.env`, le pipeline bascule automatiquement sur le mode heuristique et s'exécute intégralement hors ligne.

**Gestion des quotas et cache :** `config.yaml` limite par défaut le traitement à `max_images: 150` (réparties équitablement entre participants), avec un délai minimal de 6 s entre requêtes et un budget maximal de 15 min. Chaque réponse est écrite immédiatement dans `nutrition_cache.jsonl` pour éviter tout appel redondant en cas de relance.

**Intégration aux modèles :** activée via `nutrition.use_as_features: true` dans `config.yaml` (désactivable via `--skip-nutrition` ou `config.yaml` pour reproduire l'étude d'ablation).

## Méthodologie

- **Agrégation et charge d'entraînement :** granularité journalière par participant (456 lignes sur 3 participants). Conversion des distances en kilomètres et calcul de la charge interne par sRPE = RPE × durée (min).
- **Gestion des valeurs aberrantes :** filtrage par bornes physiologiques suivi d'un écrêtage (winsorisation) à $\pm 4$ écarts robustes (MAD) par participant, complété par une détection multivariée (IsolationForest) utilisée comme signal sans suppression d'observations.
- **Traitement des valeurs manquantes :** audit complet (`reports/missing_report.csv`), report causal limité, et imputation multivariée (KNNImputer / IterativeImputer) ajustée strictement à l'intérieur des plis d'entraînement pour les modèles linéaires. LightGBM exploite nativement les valeurs manquantes ainsi que des indicateurs de présence.
- **Indice de performance (0–100) :** score composite causal normalisé par rapport à l'historique passé de chaque athlète :
  - 40 % bien-être subjectif déclaré (fatigue, sommeil ressenti, courbatures, stress, humeur) ;
  - 30 % récupération physiologique (durée/score de sommeil et fréquence cardiaque au repos) ;
  - 30 % équilibre de charge aiguë/chronique (ACWR ciblant la zone optimale $0,8 \text{ à } 1,3$).
- **Validation et évaluation :** découpage chronologique par participant avec un gap temporel égal à l'horizon des cibles (évitant toute fuite entre train et test) et 20 % de fin de période réservés au jeu de test :
  - **Performance ($J+1$) :** LightGBM et Ridge comparés à la persistance ($J$) et à la moyenne mobile 7 jours (RMSE, MAE, $R^2$).
  - **Risque de blessure ($J+1 \dots J+H$) :** LightGBM et régression logistique calibrée comparés à une baseline basée sur l'ACWR (PR-AUC, rappel, score $F_2$, score de Brier).

## Résultats visuels

### Prévision de performance (J+1)

![Prévision de performance](reports/figures/perf_pred_vs_obs.png)

### Courbe Précision-Rappel (Blessure)

![Courbe précision-rappel](reports/figures/injury_pr_curve.png)

### Importances SHAP — Performance

![Importances SHAP performance](reports/figures/perf_shap_bar.png)

### Importances SHAP — Blessure

![Importances SHAP blessure](reports/figures/injury_shap_bar.png)

## Limites connues

- **Absence de date de guérison :** les données indiquent l'apparition d'une blessure, pas sa durée ; le modèle prédit donc la survenue d'un nouvel événement plutôt que l'état blessé/apte.
- **Taille de l'échantillon :** le faible nombre de participants ($n = 3$) et d'événements de blessure rend les métriques de classification indicatives.
- **Construction théorique de l'indice :** l'indice de performance (0–100) est un proxy composite non étalonné sur des chronos ou résultats de compétition réels.
- **Écrêtage global par participant :** les seuils d'écrêtage à 4 MAD sont estimés sur l'ensemble de la série de chaque participant (fuite statistique mineure assumée).
- **Fuseau horaire UTC :** les horodatages des questionnaires étant en UTC, une saisie tardive en soirée peut être rattachée au lendemain.
- **Bruit d'estimation nutritionnelle :** les apports issus des photos comportent une incertitude intrinsèque (portions non pesées, couverture partielle sur 2 mois et repli par moyenne de créneau).