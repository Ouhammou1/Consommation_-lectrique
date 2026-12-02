# Résultats (mode full)

Tous les chiffres ci-dessous proviennent de l'exécution de
`python scripts/run_pipeline.py --mode full` (fichiers `artifacts/metrics/*.json`). Rien
n'est estimé ni inventé. Entraînement : 900 s sur un CPU à 12 cœurs ; évaluation : moins
d'une minute.

## 1. Données

| | |
|---|---|
| Série | Charge réelle Allemagne (ENTSO-E via OPSD 2020-10-06), MW horaires |
| Période | 2015-01-01 00:00 → 2020-09-30 23:00 UTC, **50 400 heures** |
| Qualité | 0 doublon, 0 intervalle irrégulier, 0 valeur manquante, 0 erreur de mesure détectée, 0 imputation |
| Statistiques | moyenne 55 492 MW, écart-type 10 015 MW, min 31 307 MW (18/09/2016), max 77 549 MW (13/12/2017 16:00 UTC) |
| Découpage | entraînement 2015-01-01 → 2019-01-09 (35 280 h) · validation 2019-01-10 → 2019-11-20 (7 560 h) · test 2019-11-21 → 2020-09-30 (7 560 h) |
| Fenêtres d'entraînement (365 j) | validation : 2018-01-10 → 2019-01-09 · test : 2018-11-21 → 2019-11-20 · finale : 2019-10-02 → 2020-09-30 |
| Origines walk-forward | 40 en validation (2019-01-09 → 2019-11-13), 40 en test (2019-11-20 → 2020-09-23), toutes à 23:00 UTC |

## 2. Exploration

- Demande moyenne : 58 545 MW les jours ouvrés contre 47 861 MW le week-end (−18 %).
- Force saisonnière (MSTL, 8 dernières semaines d'entraînement) : **0,82** pour le cycle
  journalier et **0,64** pour le cycle hebdomadaire.
- Stationnarité (2 dernières années d'entraînement) :

| Série | ADF (stat., p) | KPSS (stat., p) | Conclusion |
|---|---|---|---|
| Brute | −16,24 ; < 0,001 | 0,468 ; 0,049 | pas de racine unitaire, mais KPSS rejette la stationnarité (forte persistance / saisonnalité) |
| (1 − B) | −24,16 ; < 0,001 | 0,002 ; ≥ 0,10 | stationnaire |
| (1 − B²⁴) | −16,88 ; < 0,001 | 0,007 ; ≥ 0,10 | stationnaire |
| (1 − B)(1 − B²⁴) | −30,53 ; < 0,001 | 0,001 ; ≥ 0,10 | stationnaire |

Le corrélogramme de la série brute justifie D = 1. Sur la fenêtre SARIMA, la série
différenciée saisonnièrement est stationnaire (ADF p ≈ 10⁻²¹, KPSS p ≥ 0,10), d'où **d = 0**.

## 3. Modèles retenus

| Modèle | Configuration sélectionnée | Sélection |
|---|---|---|
| Holt-Winters | tendance amortie, saison multiplicative (α = 0,836, β = 0, γ = 0,164, φ = 0,978) | 4 configurations comparées en validation (MAE moyenne 5 005 à 5 220 MW, quasi-égalité) |
| SARIMA | **SARIMA(3,0,0)(1,1,1)₂₄**, AIC = 141 970, BIC = 142 012 | 18 candidats classés par AIC, top 3 départagés en validation (4 720 / 4 721 / 4 751 MW) ; 645 s |
| Random Forest | 300 arbres, profondeur ≤ 20, min_samples_leaf = 3, max_features = 0,5 | paramètres fixés |
| XGBoost | max_depth = 6, learning_rate = 0,03, n_estimators = 800 | 12 combinaisons, TimeSeriesSplit 4 plis (MAE CV à un pas : 914 MW) ; 42 s |

Pour Holt-Winters, β = 0 et φ ≈ 1 : la tendance estimée est négligeable. Le modèle se
comporte presque comme une variante sans tendance, ce qui explique l'égalité des
configurations.

## 4. Comparaison (MAE en MW, walk-forward, mêmes origines et horodatages)

| Modèle | Val. 24 h | Val. 48 h | Val. 168 h | **Test 24 h** | **Test 48 h** | **Test 168 h** |
|---|---|---|---|---|---|---|
| **XGBoost** | **1 614** | **1 662** | 1 964 | **1 667** | **1 886** | 2 425 |
| Random Forest | 2 155 | 2 024 | **1 930** | 1 821 | 1 971 | 2 417 |
| Naïf saisonnier 168 h | 2 733 | 2 326 | 2 258 | 2 296 | 2 456 | **2 406** |
| SARIMA(3,0,0)(1,1,1)₂₄ | 4 004 | 5 009 | 5 147 | 3 216 | 4 133 | 4 713 |
| Holt-Winters | 3 934 | 5 202 | 5 879 | 3 861 | 4 708 | 5 415 |
| Naïf saisonnier 24 h | 4 863 | 6 143 | 6 153 | 3 696 | 4 920 | 5 458 |
| Naïf | 10 963 | 11 397 | 11 550 | 10 019 | 10 231 | 10 611 |

MAPE sur le test (24 / 48 / 168 h) : XGBoost 3,17 / 3,60 / 4,61 % ; Random Forest
3,45 / 3,81 / 4,65 % ; naïf 168 h 4,40 / 4,67 / 4,66 % ; SARIMA 6,15 / 7,95 / 9,14 % ;
Holt-Winters 7,23 / 8,87 / 10,41 %. Le détail (RMSE, sMAPE) se trouve dans
`artifacts/metrics/comparison_table.csv` et dans la page *Comparaison des modèles*.

Temps de calcul (fenêtre de test) : ajustement XGBoost 1,2 s, Random Forest 1,2 s, SARIMA
37 s, Holt-Winters 1,3 s. Prévision de 168 h : 0,013 s (XGBoost), 0,37 s (RF), 0,93 s
(SARIMA), 0,27 s (HW).

### Modèle sélectionné : XGBoost

Critère fixé à l'avance : MAE moyenne sur 24, 48 et 168 h en **validation**. XGBoost obtient
1 747 MW, soit **28,4 % de moins que la meilleure référence** (naïf saisonnier 168 h,
2 439 MW). La sélection a été figée avant de consulter le test. Sur le test, XGBoost reste
premier en moyenne (1 993 MW, contre 2 070 MW pour RF et 2 386 MW pour le naïf hebdomadaire).

Interprétation honnête :
- Le gain d'XGBoost est net à **24–48 h** (−27 % et −23 % de MAE face au naïf hebdomadaire
  sur le test).
- À **168 h**, XGBoost, Random Forest et le naïf hebdomadaire sont à égalité (2 406–2 425 MW) :
  la stratégie récursive propage ses erreurs, et la semaine précédente reste une prévision
  difficile à battre sans variables exogènes. En validation, Random Forest est même le
  meilleur à 168 h.
- Les modèles statistiques à période 24 h (SARIMA, Holt-Winters) battent le naïf journalier
  mais **pas** le naïf hebdomadaire : l'apprentissage automatique n'est pas meilleur par
  nature, ici il l'emporte parce qu'il exploite le retard 168 et le calendrier.

## 5. Diagnostic des résidus

| Modèle | ρ(1) | ρ(24) | ρ(168) | Ljung-Box (24, 48, 168) | Écart-type des résidus d'ajustement |
|---|---|---|---|---|---|
| XGBoost | 0,06 | 0,16 | 0,08 | p < 0,001 | 295 MW (in-sample, optimiste) |
| SARIMA | 0,00 | 0,04 | **0,53** | p < 0,001 | 818 MW |
| Random Forest | 0,41 | 0,38 | 0,23 | p < 0,001 | 387 MW (in-sample) |
| Holt-Winters | 0,66 | 0,37 | 0,68 | p < 0,001 | 1 243 MW |

- **SARIMA** blanchit les retards courts et journaliers (ρ(1) ≈ 0, ρ(24) = 0,04), mais garde
  une forte autocorrélation au retard 168 : le cycle hebdomadaire n'est pas modélisé. Sur le
  test, ses plus grosses erreurs portent sur le dimanche (surestimation moyenne de 8 243 MW).
- **XGBoost** a des résidus faiblement autocorrélés. Sur le test, il sous-estime la demande de
  176 MW en moyenne, surtout vers midi (+1 207 MW, ce qui reflète les pics de midi de l'hiver)
  et le vendredi (+582 MW). Le biais passe de −129 MW à 1 h à +556 MW en fin d'horizon.
- Avec plusieurs milliers d'observations, Ljung-Box rejette pour tous les modèles : l'amplitude
  des autocorrélations est plus informative que la p-valeur.

## 6. Intervalles de prévision à 90 % (couverture sur le test)

| Modèle | Type | 24 h | 48 h | 168 h | Largeur moyenne à 168 h |
|---|---|---|---|---|---|
| XGBoost | empirique | 90,9 % | 89,0 % | 82,0 % | 8 207 MW |
| Random Forest | empirique | 93,4 % | 88,9 % | 82,1 % | 8 616 MW |
| Naïf saisonnier 168 h | empirique | 90,9 % | 87,2 % | 87,4 % | 9 565 MW |
| SARIMA | natif (gaussien) | 87,6 % | 89,9 % | 94,2 % | 23 910 MW |
| Holt-Winters | empirique | 89,3 % | 89,6 % | 91,5 % | 24 024 MW |

Les intervalles empiriques sont bien calibrés à 24–48 h. À 168 h, ils deviennent trop étroits
pour les modèles d'arbres (82 %) : le test contient des situations absentes de la validation
(confinement de 2020, fêtes de fin d'année). Les intervalles SARIMA couvrent bien, mais ils
sont presque 3 fois plus larges.

## 7. Anticipation des pics

Seuil : P95 de l'entraînement = **70 946 MW** (5 % des heures de 2015–2018). Sur le test, 270
heures-pic sont observées dans les 40 fenêtres de 168 h, entre fin novembre 2019 et début mars
2020 (22 en novembre, 69 en décembre, 85 en janvier, 88 en février, 6 en mars).

| Modèle (168 h) | Précision | Rappel | F1 | Fausses alertes | Pics manqués | MAE sur le max. de la fenêtre | Décalage du pic journalier |
|---|---|---|---|---|---|---|---|
| Naïf saisonnier 168 h | 49 % | 57 % | **0,53** | 162 | 116 | **2 064 MW** | 1,4 h |
| Naïf saisonnier 24 h | 38 % | 59 % | 0,47 | 254 | 111 | 5 703 MW | 1,6 h |
| XGBoost | 45 % | 43 % | 0,44 | 143 | 153 | 3 046 MW | 1,4 h |
| Holt-Winters | 38 % | 42 % | 0,40 | 187 | 156 | 5 350 MW | 2,4 h |
| Random Forest | 37 % | 7 % | 0,12 | 33 | 251 | 2 887 MW | 1,4 h |
| SARIMA | n.d. | 0 % | n.d. | 0 | 270 | 4 690 MW | 1,4 h |

À 24 h, XGBoost atteint un rappel de 86 % (19 des 22 heures-pic), une précision de 48 % et un
F1 de 0,61, le meilleur de tous les modèles à cet horizon.

Lecture :
- Les modèles qui lissent (SARIMA, RF) **sous-estiment les maxima** : leur biais sur le maximum
  de la fenêtre est de −4 381 MW pour SARIMA et −1 772 MW pour RF. Ils ne franchissent donc
  presque jamais le seuil.
- La détection reste difficile : le seuil est très proche du niveau des jours ordinaires
  d'hiver, de sorte qu'une erreur de 2 à 3 % suffit à créer ou manquer une alerte.
- L'heure du pic journalier est bien anticipée par tous les modèles saisonniers (erreur de
  1,4 h en moyenne).

**Prévision finale** (XGBoost, 1er–7 octobre 2020) : maximum de 67 646 MW le mercredi
7 octobre à 12:00 (heure de Berlin), sous le seuil. Le niveau d'alerte est **Vigilance**, car
la borne haute de l'intervalle à 90 % dépasse le seuil. Ce niveau est déterministe : ce n'est
pas une probabilité.

## 8. Limites

1. **Pas de variables exogènes** : la température, les jours fériés et les ponts expliquent une
   grande part des erreurs restantes (biais du dimanche et des jours fériés, pics de froid).
2. **Rupture de régime dans le test** : le confinement du printemps 2020 a fait baisser la
   demande. La sélection sur 2019 reste valide, mais la couverture des intervalles se dégrade à
   168 h.
3. **Fenêtre commune d'un an** : elle rend SARIMA calculable et la comparaison équitable, mais
   les modèles d'apprentissage automatique pourraient profiter d'un historique plus long
   (expérience non menée ici).
4. **SARIMA à une seule saisonnalité (24 h)** : la spécification demandée ignore le cycle
   hebdomadaire. Un SARIMAX avec indicatrices de jour, TBATS ou MSTL + ARIMA seraient des
   extensions naturelles.
5. **Stratégie récursive** : les erreurs s'accumulent à 168 h. Une stratégie directe ou hybride
   (un modèle par bloc de 24 h) pourrait améliorer l'horizon long.
6. **Intervalles empiriques** : ils sont calibrés sur 40 origines de validation et supposent des
   erreurs stationnaires ; ce sont des estimations, pas des garanties.
7. **Démonstration historique** : les données s'arrêtent en septembre 2020 ; un usage
   opérationnel demanderait une alimentation en temps réel (API ENTSO-E).

## 9. Usage pratique

- Prévision opérationnelle à 24–48 h : XGBoost (MAPE ≈ 3–3,6 %), en gardant le naïf
  hebdomadaire comme garde-fou.
- Planification hebdomadaire : XGBoost, Random Forest ou naïf hebdomadaire, avec des
  intervalles élargis.
- Pics : l'alerte P95 sert d'indicateur de vigilance. On combine la prévision ponctuelle et la
  borne haute de l'intervalle, et on ajuste le seuil selon le coût relatif des fausses alertes
  et des pics manqués.

## Références

- Open Power System Data (2020). *Data Package Time series*, version 2020-10-06. doi:10.25832/time_series/2020-10-06
- Hyndman, R. J., & Athanasopoulos, G. (2021). *Forecasting: Principles and Practice* (3ᵉ éd.). OTexts.
- Box, G. E. P., Jenkins, G. M., Reinsel, G. C., & Ljung, G. M. (2015). *Time Series Analysis: Forecasting and Control* (5ᵉ éd.). Wiley.
- Cleveland, R. B. et al. (1990). STL: A seasonal-trend decomposition procedure based on loess. *Journal of Official Statistics*, 6(1).
- Bandara, K., Hyndman, R. J., & Bergmeir, C. (2021). MSTL: A seasonal-trend decomposition algorithm for time series with multiple seasonal patterns. arXiv:2107.13462.
- Breiman, L. (2001). Random Forests. *Machine Learning*, 45, 5–32.
- Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *KDD*.
- Kwiatkowski, D., Phillips, P., Schmidt, P., & Shin, Y. (1992). Testing the null hypothesis of stationarity. *Journal of Econometrics*, 54.
- Ljung, G. M., & Box, G. E. P. (1978). On a measure of lack of fit in time series models. *Biometrika*, 65(2).
- Taieb, S. B., Bontempi, G., Atiya, A. F., & Sorjamaa, A. (2012). A review and comparison of strategies for multi-step ahead time series forecasting. *Expert Systems with Applications*, 39(8).
