# Guide pour la soutenance

Ce fichier rassemble ce qu'il faut pour préparer la présentation du projet : plan des
diapositives, chiffres à citer, figures à utiliser, scénario de démonstration et questions
probables du jury. Tous les chiffres proviennent du mode **full** (`artifacts/metrics/*.json`,
`docs/results.md`). Aucun n'est estimé.

---

## 1. Le projet en 30 secondes (pitch)

> Nous prévoyons la consommation électrique horaire de l'Allemagne à 24 h, 48 h et 168 h, à
> partir de 5 ans et 9 mois de données réelles ENTSO-E (50 400 heures). Nous comparons
> 7 modèles, des références naïves à XGBoost, avec une validation walk-forward identique pour
> tous et sans fuite de données. XGBoost est retenu : son erreur est 28 % plus faible que la
> meilleure référence, avec une MAPE de 3,2 % à 24 h sur le test. Un module d'alerte détecte
> les pics de demande (au-dessus du 95ᵉ centile). Une application web en français présente
> l'ensemble.

**Trois messages à faire retenir :**

1. La demande est très régulière (cycles journalier et hebdomadaire) : le naïf hebdomadaire
   est une référence difficile à battre.
2. XGBoost gagne nettement à 24–48 h. À 168 h, il est à égalité avec le naïf hebdomadaire.
3. Anticiper les pics reste difficile sans température : le meilleur F1 à 168 h est de 0,53.

---

## 2. Plan de présentation proposé (≈ 15 à 20 min, 16 diapositives)

| # | Titre | Contenu | Visuel | Durée |
|---|---|---|---|---|
| 1 | Titre | Intitulé, nom, Master, date | — | 0:20 |
| 2 | Contexte et enjeux | Pourquoi prévoir la demande : équilibre offre–demande en temps réel, coût des réserves, risque lors des pics d'hiver | Icônes / schéma simple | 1:00 |
| 3 | Objectifs | Prévoir à 24/48/168 h, comparer des modèles statistiques et d'apprentissage automatique, détecter les pics, livrer une application | Liste | 0:45 |
| 4 | Données | OPSD 2020-10-06, ENTSO-E, Allemagne, 2015-01-01 → 2020-09-30, 50 400 h, données complètes | `01_historique.png` | 1:00 |
| 5 | Saisonnalités | Cycles journalier et hebdomadaire ; week-end −18 % ; hiver plus élevé | `02_profils_saisonniers.png`, `03_heatmap.png` | 1:30 |
| 6 | Décomposition et stationnarité | MSTL (force 0,82 journalière, 0,64 hebdomadaire) ; ADF/KPSS → D = 1, d = 0 | `04_decomposition_mstl.png`, tableau ADF/KPSS | 1:30 |
| 7 | ACF / PACF | Pics aux retards 24 et 168 → justifie les lags et SARIMA saisonnier | `05_acf_pacf.png` | 0:45 |
| 8 | Protocole de validation | Découpage 70/15/15 et walk-forward (40 origines) ; fenêtre commune de 365 jours | Schéma chronologique (section 4) | 1:30 |
| 9 | Prévention des fuites | Lags k ≥ 1, statistiques glissantes décalées, seuils calculés sur l'entraînement, `predict` ne voit que le passé | Tableau des risques | 1:00 |
| 10 | Les 7 modèles | Naïf, naïf 24 h, naïf 168 h, Holt-Winters, SARIMA(3,0,0)(1,1,1)₂₄, Random Forest, XGBoost | Tableau des modèles | 1:15 |
| 11 | Résultats | Tableau MAE test + graphique en barres | `07_comparaison_mae.png` | 1:30 |
| 12 | Modèle retenu : XGBoost | Choisi en validation (−28,4 %), confirmé sur le test ; observé vs prévu | `08_test_observe_vs_prevu.png` | 1:00 |
| 13 | Diagnostic et intervalles | Résidus ; couverture à 90 % : bonne à 24–48 h, 82 % à 168 h | `09_diagnostic_residus.png` | 1:15 |
| 14 | Anticipation des pics | Seuil P95 = 70 946 MW ; précision/rappel/F1 ; niveaux d'alerte | Tableau pics | 1:15 |
| 15 | Démonstration de l'application | 5 pages (voir section 6) | Application en direct ou captures | 2:30 |
| 16 | Limites et perspectives, conclusion | Pas de température ni jours fériés, Covid 2020, SARIMA à une saisonnalité | Liste | 1:15 |

Garder sous la main des **diapositives annexes** : équations des modèles, grille SARIMA,
hyperparamètres XGBoost, tableau complet RMSE/sMAPE, liste des variables, architecture logicielle.

---

## 3. Chiffres clés à citer

### Données

| Élément | Valeur |
|---|---|
| Source | Open Power System Data, *Time series* 2020-10-06 (ENTSO-E Transparency Platform) |
| Lien | https://data.open-power-system-data.org/time_series/ — DOI 10.25832/time_series/2020-10-06 |
| Série | `DE_load_actual_entsoe_transparency` → `load_mw` (MW, moyenne horaire) |
| Période | 2015-01-01 00:00 → 2020-09-30 23:00 UTC |
| Taille | **50 400 heures**, 0 valeur manquante, 0 doublon, 0 erreur détectée |
| Moyenne / écart-type | 55 492 MW / 10 015 MW |
| Minimum | 31 307 MW (18/09/2016) |
| Maximum | 77 549 MW (13/12/2017, 16:00 UTC) |
| Jours ouvrés vs week-end | 58 545 MW vs 47 861 MW (**−18 %**) |

### Découpage chronologique

| Ensemble | Période | Heures |
|---|---|---|
| Entraînement (70 %) | 2015-01-01 → 2019-01-09 | 35 280 |
| Validation (15 %) | 2019-01-10 → 2019-11-20 | 7 560 |
| Test (15 %) | 2019-11-21 → 2020-09-30 | 7 560 |

- 40 origines walk-forward par phase, toutes à 23:00 UTC.
- Fenêtre d'entraînement commune à tous les modèles : 365 jours.

### Exploration

- Force saisonnière (MSTL) : **0,82** pour le cycle journalier, **0,64** pour le cycle hebdomadaire.
- ADF rejette la racine unitaire. KPSS rejette la stationnarité de la série brute (p = 0,049),
  mais pas celle des séries différenciées. Choix : **D = 1, d = 0**.

### Résultats sur le test (MAE en MW)

| Modèle | 24 h | 48 h | 168 h | MAPE 24 h |
|---|---|---|---|---|
| **XGBoost (retenu)** | **1 667** | **1 886** | 2 425 | **3,17 %** |
| Random Forest | 1 821 | 1 971 | 2 417 | 3,45 % |
| Naïf saisonnier 168 h | 2 296 | 2 456 | **2 406** | 4,40 % |
| SARIMA(3,0,0)(1,1,1)₂₄ | 3 216 | 4 133 | 4 713 | 6,15 % |
| Holt-Winters | 3 861 | 4 708 | 5 415 | 7,23 % |
| Naïf saisonnier 24 h | 3 696 | 4 920 | 5 458 | — |
| Naïf | 10 019 | 10 231 | 10 611 | — |

- **Sélection** sur la validation : MAE moyenne d'XGBoost de 1 747 MW, contre 2 439 MW pour le
  naïf hebdomadaire, soit **−28,4 %**.
- **Test** : XGBoost reste premier en moyenne (1 993 MW, contre 2 070 MW pour RF et 2 386 MW
  pour le naïf 168 h).
- Gain sur le naïf hebdomadaire au test : **−27 % à 24 h**, **−23 % à 48 h**, ≈ 0 % à 168 h.
- Hyperparamètres XGBoost : `max_depth` = 6, `learning_rate` = 0,03, `n_estimators` = 800
  (12 combinaisons, `TimeSeriesSplit` à 4 plis).
- Temps de calcul : ajustement XGBoost 1,2 s et prévision de 168 h en 0,013 s ; SARIMA :
  ajustement 37 s, recherche de grille 645 s.

### Intervalles à 90 % (couverture sur le test)

| Modèle | 24 h | 48 h | 168 h |
|---|---|---|---|
| XGBoost (empirique) | 90,9 % | 89,0 % | 82,0 % |
| SARIMA (natif) | 87,6 % | 89,9 % | 94,2 % (mais ≈ 3× plus larges) |

### Pics

- Seuil : P95 de l'entraînement = **70 946 MW**.
- 270 heures-pic dans les fenêtres de test, toutes en hiver (novembre 2019 → mars 2020).
- À 168 h, meilleur F1 : naïf 168 h (**0,53**). XGBoost : 0,44. SARIMA ne détecte aucun pic
  (rappel 0 %).
- À 24 h, XGBoost obtient un rappel de 86 % et un F1 de 0,61, le meilleur à cet horizon.
- L'heure du pic journalier est prévue à ±1,4 h en moyenne.
- **Prévision finale** (1er–7 octobre 2020) : maximum de 67 646 MW le mercredi 7 octobre à
  12:00 (heure de Berlin). Niveau **Vigilance**, car la borne haute de l'intervalle dépasse le seuil.

---

## 4. Schémas à reproduire sur les diapositives

**Découpage et walk-forward**

```text
2015-01 ──────────── Entraînement 70 % ────────────┤2019-01-09│── Validation 15 % ──┤2019-11-20│── Test 15 % ──┤2020-09-30│→ Prévision finale (168 h)
                         [── fenêtre 365 j ──]     ↑ o1  o2 … o40 (val.)             ↑ o1 … o40 (test)               ↑ dernière observation
   Validation : ajustement sur la fenêtre → prévision de 168 h depuis chaque origine → choix du modèle
   Test       : réajustement de la configuration choisie → évaluation (aucun choix fait ici)
   Final      : réajustement jusqu'au 30/09/2020 → prévision du 1er au 7 octobre 2020
```

**Pipeline**

```text
download → preprocess → analyze → train (walk-forward) → evaluate → artefacts (JSON/CSV/PNG/joblib)
                                                                          ↓
                                              API Flask (14 endpoints) → React (5 pages)
```

**Stratégie récursive (XGBoost, RF)** : un modèle à un pas, ŷ(t+1) → réinjecté comme lag pour
ŷ(t+2) … jusqu'à t+168. Simple et cohérent, mais les erreurs s'accumulent, ce qui explique
l'égalité à 168 h.

---

## 5. Figures prêtes à l'emploi (`artifacts/figures/`)

| Fichier | Diapositive | Ce qu'il faut dire |
|---|---|---|
| `01_historique.png` | Données | Saisonnalité annuelle (hiver haut) ; creux du confinement au printemps 2020 |
| `02_profils_saisonniers.png` | Saisonnalités | Profil journalier marqué, week-end nettement plus bas |
| `03_heatmap.png` | Saisonnalités | Heure × jour : la structure hebdomadaire saute aux yeux |
| `04_decomposition_mstl.png` | Décomposition | Deux saisonnalités imbriquées (24 h et 168 h) |
| `05_acf_pacf.png` | ACF/PACF | Pics aux retards 24 et 168 → choix des lags |
| `06_statistiques_mobiles.png` | Stationnarité | Moyenne et variance qui évoluent avec les saisons |
| `07_comparaison_mae.png` | Résultats | Classement des modèles par horizon |
| `08_test_observe_vs_prevu.png` | Modèle retenu | Observé vs prévu sur une semaine de test |
| `09_diagnostic_residus.png` | Diagnostic | Résidus, histogramme, ACF |
| `10_prevision_finale.png` | Prévision / pics | Prévision du 1er au 7 octobre 2020, intervalle, seuil |

Pour des captures de l'interface : lancer l'application (section 6) et prendre une capture de
chaque page.

---

## 6. Démonstration de l'application

**Avant la soutenance** (vérifier que les artefacts du mode full sont présents) :

```bash
make backend      # terminal 1 → http://127.0.0.1:5000/api/health
make frontend     # terminal 2 → http://localhost:5173
```

Prévoir des **captures d'écran de secours** en cas de problème de réseau ou de machine.

**Scénario (≈ 2 min 30)** :

1. **Vue d'ensemble** : statistiques du jeu de données, modèle retenu, niveau d'alerte
   courant. Préciser qu'il s'agit d'une *démonstration historique* : les prévisions partent
   du 30/09/2020.
2. **Exploration** : changer la résolution (horaire → journalière), montrer la carte de
   chaleur et les tests de stationnarité avec leur interprétation en français.
3. **Prévisions** : choisir XGBoost puis « tous les modèles », horizon 168 h ; montrer
   l'intervalle à 90 % et l'export CSV.
4. **Comparaison** : tableau validation/test, sélection en validation, backtest sur une
   origine du test (observé vs prévu pour plusieurs modèles).
5. **Pics** : modifier le centile (P95 → P90) pour montrer l'effet sur les alertes ; tableau
   précision/rappel/F1.

---

## 7. Points forts à mettre en avant

- **Données réelles** et sourcées (DOI), aucune donnée synthétique.
- **Comparaison équitable** : mêmes origines, mêmes horodatages et même fenêtre pour tous les modèles.
- **Aucune fuite**, vérifiée par des tests unitaires : modifier le futur ne change pas la prévision.
- **Sélection honnête** : modèle choisi sur la validation, test consulté une seule fois.
- **Références naïves** présentes, et l'égalité à 168 h est reconnue plutôt que masquée.
- **Intervalles évalués** (couverture réelle) et **pics évalués** (précision, rappel, F1).
- **Reproductible** : `make pipeline-full`, 70 tests pytest et 7 tests frontend qui passent.
- **Application complète** en français : 14 endpoints, 5 pages, export CSV.

---

## 8. Questions probables du jury et éléments de réponse

| Question | Réponse courte |
|---|---|
| Pourquoi ne pas avoir mélangé les données (k-fold classique) ? | En série temporelle, l'ordre compte : mélanger ferait apprendre sur le futur. D'où le découpage chronologique, le walk-forward et `TimeSeriesSplit` (écart de 24 h). |
| Pourquoi une fenêtre d'un an seulement ? | SARIMA avec s = 24 est trop coûteux sur 35 000 h ; une fenêtre commune garde la comparaison équitable. Les lags peuvent remonter avant la fenêtre (données passées connues). |
| Pourquoi SARIMA est-il si mauvais ? | Il ne modélise que la saison de 24 h : l'autocorrélation au retard 168 reste à 0,53. Il surestime le dimanche de 8 243 MW en moyenne. Un SARIMAX avec indicatrices de jour, TBATS ou MSTL + ARIMA corrigeraient cela. |
| Pourquoi d = 0 ? | Après différenciation saisonnière, ADF (p ≈ 10⁻²¹) et KPSS (p ≥ 0,10) concluent à la stationnarité. |
| Pourquoi la stratégie récursive ? | La stratégie directe demanderait 168 modèles. La récursive réutilise toute l'information, au prix d'une propagation d'erreurs (visible à 168 h). |
| Comment sont construits les intervalles ? | SARIMA : gaussiens natifs. Autres modèles : quantiles 5 % et 95 % des erreurs de validation par pas (regroupés sur ±6 pas). Leur couverture est mesurée sur le test. |
| Pourquoi la couverture tombe-t-elle à 82 % à 168 h ? | Le test contient le confinement de 2020 et les fêtes de fin d'année, absents de la validation : les erreurs ne sont plus stationnaires. |
| XGBoost « ne fait pas mieux » à 168 h : est-ce un échec ? | Non. C'est un résultat honnête : sans variables exogènes, la semaine précédente est un excellent prédicteur. Le gain est réel à 24–48 h (−23 à −27 %). |
| Pourquoi le seuil P95 ? Est-ce une probabilité d'alerte ? | Seuil conventionnel calculé sur l'entraînement uniquement, configurable dans l'API. Les niveaux d'alerte sont des franchissements déterministes, **pas** des probabilités. |
| Que faudrait-il pour un usage réel ? | Température et jours fériés en variables exogènes, flux temps réel (API ENTSO-E), réentraînement périodique, stratégie directe ou hybride. |
| Le Covid biaise-t-il les résultats ? | Il touche le test (printemps 2020) mais pas la sélection, faite sur 2019. Il dégrade surtout les intervalles à 168 h. |
| Pourquoi Ljung-Box rejette-t-il pour tous les modèles ? | Avec des milliers d'observations, le test détecte la moindre autocorrélation : l'amplitude des ρ est plus parlante. Il ne s'applique pas aux erreurs multi-pas. |

---

## 9. Limites et perspectives (diapositive de fin)

**Limites**

- Pas de variables exogènes (température, jours fériés, ponts).
- Rupture de régime (Covid 2020) dans le test.
- SARIMA à une seule saisonnalité.
- Stratégie récursive à 168 h.
- Intervalles empiriques calibrés sur 40 origines.
- Données arrêtées en septembre 2020.

**Perspectives**

- Ajouter la météo et le calendrier des jours fériés.
- Modèles multi-saisonniers (TBATS, MSTL + ARIMA, Prophet).
- Stratégie directe par blocs de 24 h.
- Prévision probabiliste (régression quantile, conformal prediction).
- Alimentation en temps réel via l'API ENTSO-E.

---

## 10. Conseils de forme

- Une idée par diapositive ; le titre énonce la conclusion (ex. « XGBoost réduit l'erreur de
  27 % à 24 h », plutôt que « Résultats »).
- Chiffres arrondis à l'oral (« environ 1 700 MW, soit 3 % d'erreur »). Garder le détail en
  annexe.
- Toujours comparer à la référence naïve : c'est ce qui donne du sens aux chiffres.
- Couleurs cohérentes : garder la même couleur pour un modèle donné sur toutes les diapositives.
- Citer la source des données sur la diapositive 4 et dans les références.

## 11. Références à afficher

- Open Power System Data (2020). *Data Package Time series*, v. 2020-10-06. doi:10.25832/time_series/2020-10-06
- Hyndman & Athanasopoulos (2021). *Forecasting: Principles and Practice*, 3ᵉ éd.
- Box, Jenkins, Reinsel & Ljung (2015). *Time Series Analysis*, 5ᵉ éd.
- Bandara, Hyndman & Bergmeir (2021). MSTL. arXiv:2107.13462
- Chen & Guestrin (2016). XGBoost. *KDD*
- Breiman (2001). Random Forests. *Machine Learning*

Documents détaillés : [docs/results.md](docs/results.md), [docs/methodology.md](docs/methodology.md),
[notebooks/electricity_forecasting.ipynb](notebooks/electricity_forecasting.ipynb).
