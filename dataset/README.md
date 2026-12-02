# Jeu de données — charge électrique allemande (OPSD)

| Élément | Valeur |
|---|---|
| Source | Open Power System Data — *Time series*, version 2020-10-06 |
| Page | https://data.open-power-system-data.org/time_series/ |
| Fichier téléchargé | https://data.open-power-system-data.org/time_series/2020-10-06/time_series_60min_singleindex.csv |
| DOI | 10.25832/time_series/2020-10-06 |
| Source primaire | ENTSO-E Transparency Platform — *Actual Total Load*, Allemagne |
| Colonne utilisée | `DE_load_actual_entsoe_transparency` → renommée `load_mw` |
| Horodatage | `utc_timestamp` → renommé `timestamp` (UTC, début de l'heure) |
| Unité | MW (puissance moyenne sur l'heure) |
| Fréquence | 1 heure |
| Période réelle | 2015-01-01 00:00 UTC → 2020-09-30 23:00 UTC (50 400 heures) |
| Licence | Compilation OPSD sous Open Database License (ODbL) v1.0 ; données ENTSO-E soumises aux conditions d'utilisation de l'ENTSO-E. Citer : *Open Power System Data. 2020. Data Package Time series. Version 2020-10-06.* |

## Organisation

```text
dataset/
├── raw/time_series_60min_singleindex.csv      # fichier original (~130 Mo), conservé tel quel
├── processed/electricity_demand.csv           # timestamp, load_mw (extraction allemande)
├── processed/electricity_demand_clean.csv     # série prétraitée (grille horaire, drapeau d'imputation, heure locale)
├── metadata.json                              # métadonnées générées au téléchargement
└── README.md
```

`scripts/download_dataset.py` crée ces dossiers, télécharge le fichier (en ignorant le
téléchargement si un fichier valide existe déjà), vérifie la réponse HTTP et les colonnes,
puis extrait la série allemande en ne lisant que les deux colonnes utiles. En cas d'échec
réseau, le script s'arrête avec un message explicite : aucune donnée synthétique n'est
jamais générée.

Le fichier brut n'est pas versionné (voir `.gitignore`) : il est retéléchargé par
`make download`.
