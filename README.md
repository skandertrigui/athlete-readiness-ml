# Indice de performance et risque de blessure à partir de données de lifelogging

Pipeline reproductible qui agrège des données de montre connectée, de questionnaires et de charge d'entraînement,
construit un indice de performance (0 à 100) et entraîne deux modèles : un pour prévoir l'indice du lendemain,
un pour prévoir le risque de blessure dans les jours suivants.

## Installation

Linux ou macOS :

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Windows (PowerShell) :

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Python 3.10 ou plus récent. Si PowerShell refuse d'activer l'environnement :
`Set-ExecutionPolicy -Scope Process Bypass`.

## Données

Les données ne sont pas versionnées. Placer dans `data/raw/` :

```
data/raw/
├── p01/ p03/ p05/ ...             un dossier par participant (fitbit, googledocs, pmsys)
├── participant-overview.xlsx
└── food-images/                   photos de repas (facultatif)
```

Le dossier source peut être changé avec `--raw-dir`, la variable `DATA_RAW_DIR` du fichier `.env`, ou `config.yaml`.
Aucun chemin n'est écrit en dur dans le code.

## Exécution

```bash
python -m src.run_pipeline                        # tout, de bout en bout
python -m src.run_pipeline --skip-nutrition       # sans les photos de repas
python -m src.run_pipeline --backend heuristic    # nutrition sans appel externe
python -m src.run_pipeline --max-images 150       # plafond d'images envoyées au modèle de vision
python -m src.run_pipeline --horizon 14           # autre fenêtre de blessure
pytest -q                                         # tests de non-fuite temporelle
make notebook                                     # notebook exécuté (notebooks/analysis.ipynb)
```

Sorties :

| Fichier | Contenu |
|---|---|
| `data/processed/test_dataset.csv` | Base nettoyée, une ligne par participant et par jour, avec l'indice de performance et les cibles |
| `data/processed/model_table.csv` | Même table avec toutes les variables temporelles |
| `data/interim/food_images_estimates.csv` | Une ligne par photo : date, créneau, estimation, méthode utilisée |
| `data/interim/food_daily.csv` | Nutrition agrégée par jour |
| `data/interim/nutrition_cache.jsonl` | Cache des réponses du modèle de vision |
| `reports/metrics.json` | Métriques, hyperparamètres, variables importantes |
| `reports/figures/` | SHAP, courbes de précision-rappel, prédit contre observé |
| `models/` | Modèles entraînés (joblib) |

## Nutrition

`python -m src.nutrition` lit la date de prise de vue dans l'EXIF de chaque photo (prise de vue d'abord, puis
numérisation, puis modification, puis date du fichier en dernier recours, signalé dans `exif_fallback_share`).
Une photo prise avant 4 h du matin est rattachée à la veille.

Le calcul des calories et macronutriments fonctionne à trois niveaux, tracés dans la colonne `method` :

| `method` | Signification |
|---|---|
| `vlm` | Estimé par le modèle de vision Gemini |
| `heuristic` | Valeur moyenne par créneau horaire (photo hors quota, ou aucune clé configurée) |
| `heuristic_fallback` | Le modèle a échoué, le quota ou le budget de temps est épuisé : valeur moyenne par créneau |

Dans `food_daily.csv`, `nutrition_method` vaut `mixed` quand un même jour contient plusieurs méthodes.

Pour activer le modèle de vision, renseigner `GEMINI_API_KEY` dans `.env` (fichier ignoré par Git, ne jamais le
committer). Sans clé, le pipeline tourne entièrement avec le repli heuristique, ce qui permet de le reproduire sans
compte externe.

Pour rester dans le palier gratuit, `config.yaml` fixe `max_images: 150` (parts égales entre participants, images
espacées dans le temps), 6 secondes minimum entre deux appels et un budget de 15 minutes. Les images hors quota
reçoivent l'estimation heuristique. Chaque réponse du modèle est écrite aussitôt dans `nutrition_cache.jsonl` : une
relance, même après une interruption, n'envoie pas deux fois la même image. Les limites du palier gratuit changent,
à vérifier si l'API répond par des erreurs 429.

Les variables nutritionnelles ne sont pas utilisées par les modèles (deux mois de photos, couverture incomplète,
estimation bruitée) mais figurent dans la base.

## Méthode en bref

Granularité : une ligne par participant et par jour. Les minutes sont agrégées (somme, moyenne, extrêmes), les
distances converties de centimètres en kilomètres, la charge de séance calculée par `RPE × durée`.

Valeurs aberrantes : bornes physiologiques puis écrêtage à 4 écarts robustes par participant, signalement
multivarié (Isolation Forest) sans suppression.

Valeurs manquantes : cas complets, interpolation (descriptif seulement), report causal limité, imputation
multivariée (KNN, itérative) dans un pipeline ajusté sur chaque pli d'entraînement. LightGBM reçoit les trous
et des indicateurs de manquants.

Indice de performance : 40 % bien-être déclaré, 30 % récupération (sommeil, FC de repos), 30 % équilibre de charge
(ratio aigu/chronique dans la zone 0,8 à 1,3). Chaque mesure est comparée à l'historique passé du même athlète.

Modèles : LightGBM comparé à un modèle linéaire avec imputation. Découpage chronologique par participant avec un gap
égal à l'horizon des cibles, 20 % de fin de période réservés au test. Indice évalué par RMSE, MAE, R² face à la
persistance et à la moyenne mobile. Blessure évaluée par PR-AUC, rappel, F2, Brier et calibration face à une baseline
sur le ratio aigu/chronique.

## Limites

Pas de date de fin de blessure : on prédit la survenue, pas l'état. Peu de blessures et de participants : les
métriques de blessure sont indicatives. L'indice est une construction théorique. Les bornes d'écrêtage utilisent
tout l'historique du participant (fuite mineure, assumée). Les dates du questionnaire sont en UTC, ce qui peut
décaler un jour pour les réponses tardives. Les calories par photo sont des estimations bruitées, et une partie des
photos reçoit seulement une valeur moyenne.