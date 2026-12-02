# Dictionnaire des données

## Série source — `dataset/processed/electricity_demand.csv`

| Colonne | Type | Unité | Description |
|---|---|---|---|
| `timestamp` | datetime (ISO 8601, UTC) | — | Début de l'heure d'observation (`utc_timestamp` dans OPSD) |
| `load_mw` | float | MW | Charge totale réelle de l'Allemagne (`DE_load_actual_entsoe_transparency`), moyenne horaire |

## Série prétraitée — `dataset/processed/electricity_demand_clean.csv`

| Colonne | Type | Description |
|---|---|---|
| `timestamp` | datetime UTC | Grille horaire complète, triée, sans doublon |
| `load_mw` | float (MW) | Demande après traitement des erreurs de mesure et imputation causale |
| `is_imputed` | 0/1 | 1 si la valeur a été imputée (instant exclu du calcul des métriques) |
| `local_time` | texte | Heure locale allemande (Europe/Berlin) avec décalage UTC (+0100 / +0200) |

## Variables explicatives des modèles Random Forest / XGBoost (`backend/forecasting/features.py`)

Pour une heure cible *t* (toutes les variables n'utilisent que des observations antérieures à *t*) :

| Variable | Définition |
|---|---|
| `hour` | Heure locale (0–23) de *t* |
| `dayofweek` | Jour de la semaine local (0 = lundi … 6 = dimanche) |
| `month` | Mois local (1–12) |
| `is_weekend` | 1 si samedi ou dimanche |
| `hour_sin`, `hour_cos` | sin / cos(2π·heure/24) — encodage cyclique |
| `dow_sin`, `dow_cos` | sin / cos(2π·jour/7) |
| `month_sin`, `month_cos` | sin / cos(2π·(mois−1)/12) |
| `lag_k` (k = 1, 2, 3, 24, 48, 168) | y(t − k) |
| `roll_mean_24`, `roll_std_24` | Moyenne / écart-type de y(t−24) … y(t−1) |
| `roll_mean_168`, `roll_std_168` | Moyenne / écart-type de y(t−168) … y(t−1) |

En prévision multi-horizon (stratégie récursive), les retards et fenêtres glissantes qui
tombent après l'origine sont remplis avec les prévisions précédentes du modèle.

## Artefacts produits

| Fichier | Contenu |
|---|---|
| `artifacts/analysis/quality.json` | Rapport de qualité (observations, manquants, doublons, statistiques, découpage, opérations) |
| `artifacts/analysis/{seasonality,decomposition,stationarity,acf_pacf}.json` | Résultats de l'analyse exploratoire (cache de l'API) |
| `artifacts/models/<modele>.joblib` | Modèles finaux ajustés sur la fenêtre se terminant à la dernière observation |
| `artifacts/forecasts/backtests.csv.gz` | Prévisions walk-forward : `phase, model, origin, step, timestamp, actual, forecast, native_lower, native_upper, valid` |
| `artifacts/forecasts/final_forecast.json` | Prévision 168 h après la dernière observation, avec intervalles |
| `artifacts/forecasts/fitted_residuals.csv.gz` | Résidus d'ajustement (in-sample) de chaque modèle |
| `artifacts/metrics/training_summary.json` | Paramètres retenus, recherches d'hyperparamètres, temps de calcul, dates des fenêtres et origines |
| `artifacts/metrics/comparison.json` | Métriques par modèle / phase / horizon, sélection, couverture des intervalles |
| `artifacts/metrics/comparison_table.csv` | Tableau des métriques (format long) pour le rapport |
| `artifacts/metrics/intervals.json` | Quantiles empiriques des erreurs de validation par pas d'horizon |
| `artifacts/metrics/peaks.json` | Seuil de pic et évaluation de la détection des pics sur le test |
| `artifacts/metrics/diagnostics/<modele>.json` | Diagnostic des résidus et des erreurs de prévision |
| `artifacts/figures/*.png` | Figures pour le rapport et la présentation |
