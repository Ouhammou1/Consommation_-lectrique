# Prévision de la consommation électrique et anticipation des pics de demande à court terme

Projet de Master (Analyse des séries temporelles). Application complète qui :

- explore la demande électrique horaire réelle de l'Allemagne (ENTSO-E, via Open Power System Data, 2015–2020) ;
- étudie tendance, saisonnalités, stationnarité et dépendances temporelles ;
- compare 7 modèles (naïf, naïf saisonnier 24 h et 168 h, Holt-Winters, SARIMA, Random Forest,
  XGBoost) avec une validation chronologique walk-forward ;
- prévoit la demande à 24, 48 et 168 h avec des intervalles de prévision ;
- anticipe les pics de demande (seuil P95 de l'entraînement) et évalue leur détection ;
- présente les résultats dans une interface web en français (React + Flask).

> **Démonstration historique.** Les données s'arrêtent le 30/09/2020 23:00 UTC. Les prévisions
> démarrent juste après cette dernière observation, pas à la date du jour.

## Démarrage rapide (Linux)

Prérequis : Python ≥ 3.10 (testé avec 3.12), Node.js ≥ 20 et npm, `make`, ainsi qu'une
connexion Internet pour le premier téléchargement (~130 Mo). Aucun compte n'est nécessaire.

```bash
make setup                     # crée .venv, installe requirements.txt et les dépendances npm
python3 -m venv .venv && source .venv/bin/activate    # (optionnel) activer l'environnement
.venv/bin/python scripts/run_pipeline.py --mode full  # télécharge, prétraite, analyse, entraîne, évalue (~20 min)
make backend                   # API Flask sur http://127.0.0.1:5000
make frontend                  # interface sur http://localhost:5173 (dans un second terminal)
```

Le mode **quick** (`python scripts/run_pipeline.py`, ~3 min) sert au développement : il
utilise une fenêtre d'entraînement de 90 jours, 12 origines et des grilles réduites. Les
résultats de référence viennent du mode **full** (fenêtre d'un an, 40 origines par phase).

### Commandes `make`

| Commande | Rôle |
|---|---|
| `make setup` | Environnement Python et dépendances frontend |
| `make download` | Télécharge le CSV OPSD dans `dataset/raw/` (ignoré s'il est déjà valide) et extrait la série allemande |
| `make preprocess` | Nettoyage, contrôle de la grille horaire, rapport de qualité |
| `make analyze` | Analyse exploratoire mise en cache (JSON) et figures |
| `make train` | Entraînement walk-forward (`MODE=quick` par défaut, `make train MODE=full`) |
| `make evaluate` | Métriques, sélection, intervalles, pics, diagnostics, figures |
| `make pipeline` / `make pipeline-full` | Pipeline complet en mode quick / full |
| `make backend` | Lance l'API Flask (port 5000) |
| `make frontend` | Lance le serveur Vite (port 5173, proxy `/api` → 5000) |
| `make frontend-build` | Build de production (`frontend/dist`) |
| `make notebook` | Exécute le notebook scientifique |
| `make test` | Tests Python (pytest), vérification TypeScript et tests frontend (Vitest) |

## Architecture

```text
.
├── dataset/                 raw/ (CSV OPSD original), processed/ (série extraite et nettoyée), metadata.json, README.md
├── backend/
│   ├── app.py               application Flask (create_app), gestion des erreurs JSON
│   ├── config.py            chemins, horizons, découpage, modes quick/full
│   ├── routes/              dataset.py, analysis.py, models.py, forecast.py (endpoints REST)
│   ├── services/            artifacts.py (lecture en cache), validation.py (paramètres), figures.py (PNG)
│   └── forecasting/
│       ├── preprocessing.py analysis.py      prétraitement, analyse exploratoire
│       ├── base.py                           interface commune des modèles
│       ├── baseline.py holt_winters.py sarima.py random_forest.py xgboost_model.py
│       ├── features.py                       variables sans fuite + stratégie récursive
│       ├── evaluation.py                     origines walk-forward, métriques, intervalles empiriques
│       ├── diagnostics.py                    résidus et erreurs de prévision
│       └── peaks.py                          seuil, alertes, évaluation des pics
├── scripts/                 download_dataset, preprocess, analyze, train_models, evaluate_models, run_pipeline
├── artifacts/               models/ metrics/ forecasts/ figures/ analysis/ (générés)
├── frontend/                React + TypeScript + Vite + Tailwind + Plotly.js + Lucide
│   └── src/{pages,components,services,types}
├── notebooks/electricity_forecasting.ipynb
├── docs/                    methodology.md, data_dictionary.md, results.md
├── tests/                   tests pytest (données, découpage, fuites, modèles, métriques, pics, API, intégration)
├── requirements.txt  Makefile  .gitignore
```

Les modèles sont entraînés par des scripts séparés. L'API ne réentraîne rien : elle sert
des résultats précalculés (JSON, CSV, joblib) qu'elle relit automatiquement s'ils changent.

## API REST

| Endpoint | Paramètres | Description |
|---|---|---|
| `GET /api/health` | — | État de l'API et des artefacts |
| `GET /api/dataset/info` | — | Métadonnées, dernière observation, statistiques |
| `GET /api/dataset/quality` | — | Rapport de qualité et découpage |
| `GET /api/consumption/history` | `start`, `end` (AAAA-MM-JJ), `resolution` (auto, hourly, daily, weekly) | Historique filtré |
| `GET /api/analysis/seasonality` | — | Profils, carte de chaleur, moyennes, statistiques mobiles |
| `GET /api/analysis/stationarity` | — | ADF et KPSS avec interprétation |
| `GET /api/analysis/decomposition` | — | MSTL (24 h, 168 h) et STL journalière |
| `GET /api/analysis/acf-pacf` | — | ACF / PACF (brute et différenciée) |
| `GET /api/models` | — | Modèles, hyperparamètres, temps de calcul |
| `GET /api/models/comparison` | — | Métriques validation et test par horizon, sélection, couverture des intervalles |
| `GET /api/models/<id>/diagnostics` | — | Diagnostic des résidus |
| `GET /api/models/backtest` | `origin`, `models` | Observé et prévu sur une origine du test |
| `GET /api/forecast` | `model` (id ou `all`), `horizon` (24, 48, 168), `history_hours` | Prévision après la dernière observation |
| `GET /api/peaks` | `model`, `horizon`, `percentile` **ou** `threshold` (MW) | Anticipation des pics et évaluation historique |
| `GET /api/export/forecast` | `model`, `horizon` | Export CSV |

Identifiants de modèles : `naive`, `seasonal_naive_24`, `seasonal_naive_168`, `holt_winters`,
`sarima`, `random_forest`, `xgboost`. Une entrée invalide renvoie 400 ou 404 avec
`{"error": "..."}` ; un artefact manquant renvoie 503 et indique la commande à lancer.

## Résultats principaux (mode full, jeu de test)

| Modèle | MAE 24 h | MAE 48 h | MAE 168 h | MAPE 24 h |
|---|---|---|---|---|
| **XGBoost (retenu en validation)** | **1 667 MW** | **1 886 MW** | 2 425 MW | 3,17 % |
| Random Forest | 1 821 | 1 971 | 2 417 | 3,45 % |
| Naïf saisonnier 168 h | 2 296 | 2 456 | **2 406** | 4,40 % |
| SARIMA(3,0,0)(1,1,1)₂₄ | 3 216 | 4 133 | 4 713 | 6,15 % |
| Holt-Winters | 3 861 | 4 708 | 5 415 | 7,23 % |

XGBoost est retenu sur la validation (MAE moyenne 28,4 % plus faible que la meilleure
référence naïve) et reste premier sur le test. À 168 h, il est à égalité avec le naïf
hebdomadaire. Détails dans [docs/results.md](docs/results.md).

## Méthodologie et résultats

- [docs/methodology.md](docs/methodology.md) : prétraitement, validation, prévention des fuites, modèles, intervalles, pics.
- [docs/results.md](docs/results.md) : résultats réels du mode full, interprétation, limites.
- [docs/data_dictionary.md](docs/data_dictionary.md) : variables et artefacts.
- [notebooks/electricity_forecasting.ipynb](notebooks/electricity_forecasting.ipynb) : démarche complète, équations, figures.
- [README_PRESENTATION.md](README_PRESENTATION.md) : guide pour la soutenance (plan, chiffres clés, démonstration, questions du jury).

## Source et licence des données

Open Power System Data. 2020. *Data Package Time series*. Version 2020-10-06.
https://doi.org/10.25832/time_series/2020-10-06. Compilation sous licence ODbL v1.0 ;
données d'origine : ENTSO-E Transparency Platform.
