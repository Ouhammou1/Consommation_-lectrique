# Méthodologie

## 1. Problème

- **Cible** : charge électrique totale réelle de l'Allemagne, `load_mw` (MW, moyenne horaire).
- **Fréquence** : horaire (UTC ; heure locale Europe/Berlin pour le calendrier).
- **Horizons** : 24 h, 48 h et 168 h après l'origine de prévision.
- **Pics** : heures dont la demande dépasse le 95ᵉ centile de la demande d'entraînement.
- Les données s'arrêtent le 30/09/2020 23:00 UTC : l'application est une **démonstration de
  prévision historique**, dont les prévisions commencent après la dernière observation.

## 2. Prétraitement (`backend/forecasting/preprocessing.py`)

1. Conversion des horodatages en UTC, tri chronologique.
2. Doublons d'horodatage fusionnés par moyenne (comptés dans le rapport).
3. Réindexation sur une grille horaire UTC complète ; intervalles irréguliers et horodatages
   manquants comptés.
4. Erreurs de mesure : seuils calculés **sur l'entraînement uniquement** :
   - valeur < 35 % de la médiane (physiquement implausible) ;
   - valeur identique pendant ≥ 6 h (capteur figé) ;
   - pic isolé d'une heure qui revient immédiatement (z-score robuste > 12 et écart > 15 %).
   Une demande élevée mais cohérente avec ses voisines n'est **jamais** supprimée.
5. Imputation **causale** : même heure une semaine plus tôt, sinon dernière valeur connue.
   Les instants imputés sont exclus du calcul des métriques.
6. Heure locale allemande dérivée de l'UTC via `tz_convert("Europe/Berlin")`, ce qui gère
   les changements d'heure (23 h ou 25 h dans la journée locale).

Sur la version 2020-10-06, la série allemande est complète : 50 400 heures, 0 doublon,
0 valeur manquante, 0 erreur détectée. Le pipeline reste générique.

## 3. Analyse exploratoire (`backend/forecasting/analysis.py`)

- Profils horaire (semaine / week-end), hebdomadaire, mensuel et annuel en heure locale ;
  carte de chaleur heure × jour ; moyennes journalières, hebdomadaires, mensuelles ;
  moyenne et écart-type mobiles sur 30 jours.
- Décomposition **MSTL** (périodes 24 h et 168 h) sur les 8 dernières semaines
  d'entraînement, et **STL** (période 7 j) sur les moyennes journalières.
- **ACF / PACF**, **ADF** et **KPSS** sur la série brute, différenciée (1 − B), différenciée
  saisonnièrement (1 − B²⁴) et doublement différenciée. Tous les tests utilisent
  uniquement les deux dernières années de la période d'entraînement.

## 4. Découpage et validation

| Ensemble | Part | Période |
|---|---|---|
| Entraînement | 70 % | 2015-01-01 → 2019-01-09 |
| Validation | 15 % | 2019-01-10 → 2019-11-20 |
| Test | 15 % | 2019-11-21 → 2020-09-30 |

**Fenêtre d'entraînement commune.** Ajuster SARIMA (s = 24) sur 35 000 heures est coûteux.
Tous les modèles, y compris l'apprentissage automatique, sont donc entraînés sur la même
fenêtre récente de *W* heures qui se termine à la date de coupure : *W* = 365 jours en mode
`full` et 90 jours en mode `quick`. Les modèles d'apprentissage automatique peuvent lire des
observations antérieures à la fenêtre comme valeurs retardées (lags). Ce sont des données
passées, connues à la date de coupure.

**Walk-forward.**

1. *Validation* : chaque modèle est ajusté sur la fenêtre qui se termine à la fin de
   l'entraînement. Il prévoit ensuite 168 h depuis N origines régulièrement espacées dans
   la validation (N = 40 en mode full, 12 en mode quick ; toutes à 23:00 UTC, comme la
   prévision finale).
2. *Test* : la configuration retenue est réajustée sur la fenêtre qui se termine à la fin de
   la validation, puis évaluée sur N origines du test. Le test n'est jamais utilisé pour un
   choix.
3. *Final* : le modèle est réajusté sur la fenêtre qui se termine à la dernière observation,
   puis prévoit les 168 h suivantes.

À une origine donnée, tous les modèles reçoivent exactement la même histoire, tronquée à
l'origine (`y[:origine+1]`). Ils prévoient les mêmes horodatages et sont évalués sur la même
cible. Les états des modèles statistiques (niveau, saison, filtre de Kalman) sont mis à jour
avec les observations disponibles jusqu'à l'origine, **à paramètres fixés**.

**Prévention des fuites de données.**

| Risque | Mesure |
|---|---|
| Paramètres de prétraitement | Seuils d'erreur et seuil de pic calculés sur l'entraînement |
| Variables glissantes | `y.shift(1).rolling(w)` : la fenêtre se termine en t − 1 |
| Retards | `y.shift(k)`, k ≥ 1 ; test unitaire qui perturbe y(t…) sans changer les variables en t |
| Multi-horizon | Stratégie récursive : les retards futurs sont remplacés par les prévisions |
| Accès structurel | `predict` ne reçoit que l'histoire tronquée ; test qui modifie le futur sans changer la prévision |
| Hyperparamètres | Choisis sur la validation ou par CV temporelle dans la fenêtre d'entraînement |

**Métriques**, calculées sur les h premiers pas de chaque origine (h = 24, 48, 168) :

$$\text{MAE}=\frac1n\sum|y-\hat y|,\quad \text{RMSE}=\sqrt{\frac1n\sum(y-\hat y)^2},\quad
\text{MAPE}=\frac{100}{n}\sum\frac{|y-\hat y|}{|y|},\quad \text{sMAPE}=\frac{100}{n}\sum\frac{2|y-\hat y|}{|y|+|\hat y|}$$

Les temps d'entraînement (ajustement) et de prévision (secondes par origine) sont mesurés.

**Sélection.** Le modèle retenu minimise la MAE moyenne sur les trois horizons, mesurée en
validation. Ce choix est figé ; les résultats de test de tous les modèles sont ensuite
rapportés sans modifier la sélection.

## 5. Modèles

| Modèle | Fichier | Détails |
|---|---|---|
| Naïf | `baseline.py` | ŷ(T+h) = y(T) |
| Naïf saisonnier 24 h / 168 h | `baseline.py` | ŷ(T+h) = y(T + h − s⌈h/s⌉) |
| Holt-Winters | `holt_winters.py` | Lissage exponentiel triple, s = 24 ; 4 configurations (tendance amortie ou absente × saison additive ou multiplicative) comparées en validation |
| SARIMA | `sarima.py` | D = 1 (ACF) ; d choisi par ADF + KPSS sur la série désaisonnalisée de la fenêtre ; grille bornée (p ≤ 3, q ≤ 1, P ≤ 1, Q ≤ 1) classée par AIC (BIC rapporté) ; les k meilleurs départagés par MAE de validation. Estimation avec `simple_differencing=True`, prévision par filtre de Kalman sur les 60 derniers jours avec les paramètres estimés |
| Random Forest | `random_forest.py` | 300 arbres (100 en mode quick), profondeur ≤ 20, `min_samples_leaf` = 3, `max_features` = 0,5 |
| XGBoost | `xgboost_model.py` | Grille `max_depth` × `learning_rate` × `n_estimators` ; CV temporelle (`TimeSeriesSplit`, écart de 24 h) dans la fenêtre d'entraînement |

Pour les modèles d'arbres, la **stratégie multi-horizon est récursive** : un seul modèle à un
pas, appliqué de façon itérative. Une stratégie directe demanderait 168 modèles. La
stratégie récursive réutilise toute l'information horaire, mais elle propage ses propres
erreurs.

## 6. Intervalles de prévision (niveau 90 %)

- **SARIMA** : intervalles gaussiens natifs du modèle espace-état.
- **Autres modèles** : intervalles **empiriques**. Pour chaque pas k (1…168), on calcule les
  quantiles 5 % et 95 % des erreurs de validation (y − ŷ), regroupées sur les pas
  [k − 6, k + 6] et sur toutes les origines. L'intervalle vaut [ŷ + q₀.₀₅(k), ŷ + q₀.₉₅(k)].
  Il corrige donc aussi le biais observé en validation.
- La couverture réelle est mesurée sur le test. Ces intervalles sont des estimations et non
  des garanties : leur calibration suppose que les erreurs du test ressemblent à celles de
  la validation.

## 7. Diagnostic des résidus

- **Résidus d'ajustement** (in-sample, à un pas, fenêtre d'entraînement) : série, histogramme,
  ACF, test de Ljung-Box (retards 24, 48 et 168), moyenne, asymétrie, kurtosis.
- **Erreurs de prévision** (hors échantillon, test, multi-pas) : biais global, biais par
  horizon, par pas, par heure locale et par jour, et part des heures sous-estimées.
- Ljung-Box ne s'applique pas aux erreurs multi-pas, qui sont autocorrélées par construction.

## 8. Anticipation des pics

- Seuil = 95ᵉ centile de la demande **d'entraînement**. Il est configurable dans l'API par
  centile (calculé sur l'entraînement) ou en MW.
- Pour la prévision finale : maximum, date et heure du maximum, heures au-dessus du seuil,
  périodes de pic et niveau d'alerte :
  - *Alerte* (rouge) : la prévision ponctuelle dépasse le seuil pendant au moins une heure ;
  - *Vigilance* (orange) : le maximum est à moins de 3 % sous le seuil, ou la borne haute de
    l'intervalle dépasse le seuil ;
  - *Normal* dans les autres cas.
  Ces niveaux résultent d'un franchissement déterministe du seuil : ce **ne sont pas des
  probabilités**.
- Évaluation historique sur le test, au niveau horaire : précision, rappel, F1, fausses
  alertes, pics manqués. S'y ajoutent l'erreur sur le maximum de chaque fenêtre (biais et
  MAE) et le décalage horaire du pic journalier.

## 9. Modes d'exécution

| | quick | full |
|---|---|---|
| Fenêtre d'entraînement | 90 jours | 365 jours |
| Origines par phase | 12 | 40 |
| Grille SARIMA | 4 candidats, top 2 | 18 candidats, top 3 |
| Grille XGBoost | 4 combinaisons, 3 plis | 12 combinaisons, 4 plis |
| Random Forest | 100 arbres | 300 arbres |
| Durée de l'entraînement (12 cœurs) | ~2–3 min | ~15 min |

Les résultats rapportés dans `docs/results.md` et affichés par l'application proviennent du
mode **full**.
