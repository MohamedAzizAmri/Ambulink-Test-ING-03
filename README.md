# Test PFE ING-03 – Prévision des missions par zone (AmbuLink)

**Sujet du test :** générer 3 mois de missions fictives (date, heure, zone), prédire le nombre de missions de la semaine suivante par zone, présenter un graphique et expliquer le choix de la méthode.

> Toutes les données sont **fictives** : elles sont produites par `src/generer_donnees.py`.

## Résultat en un coup d'œil

Prévision pour la semaine du **lundi 30/11 au dimanche 06/12/2026**, avec un intervalle de prévision à 80 % :

| Zone | Missions prévues | Intervalle 80 % | Contrôle (moyenne 4 sem.) |
|---|---:|---:|---:|
| Tunis Centre | **273** | 250 – 299 | 280 |
| Ariana | **206** | 186 – 226 | 207 |
| Ben Arous | **170** | 151 – 190 | 178 |
| La Marsa | **104** | 90 – 120 | 101 |
| La Goulette - Carthage | **79** | 67 – 91 | 78 |
| **Total flotte** | **833** | 793 – 876 | 843 |

*(valeurs arrondies ; fichier complet : `resultats/previsions_semaine_suivante.csv`)*

![Prévisions par zone](figures/previsions_par_zone.png)

## Lancer le projet

```bash
pip install -r requirements.txt          # numpy, pandas, matplotlib
python src/generer_donnees.py            # -> data/missions.csv
python src/explorer_donnees.py           # -> figures/exploration.png
python src/prevision.py                  # backtest + prévision + figures + CSV de résultats
python src/robustesse.py                 # (optionnel) étude sur 100 jeux de données simulés
python src/verite_terrain.py             # (optionnel) compare la prévision à la vraie espérance simulée
```

Tout est reproductible (graine fixée) et s'exécute en moins d'une minute. Aucune bibliothèque de modélisation externe n'est nécessaire : le modèle statistique est écrit en une vingtaine de lignes de numpy.

```
src/            code (génération, exploration, prévision, robustesse, vérité terrain)
data/           missions.csv  (date, heure, zone) – 10 805 missions
figures/        graphiques
resultats/      prévisions, métriques de backtest, étude de robustesse
```

## 1. Les données fictives

3 mois = **13 semaines complètes**, du lundi 31/08 au dimanche 29/11/2026. Pour chaque zone et chaque jour, le nombre de missions est tiré selon une loi de Poisson dont l'intensité est :

`volume de base de la zone × effet du jour de semaine × tendance × aléa quotidien`

Les missions sont ensuite réparties dans la journée selon un profil horaire propre à chaque zone. J'ai choisi des zones du Grand Tunis, avec des comportements volontairement différents :

| Zone | Volume moyen | Logique simulée |
|---|---:|---|
| Tunis Centre | ~270 / sem. | affaires, administrations : semaine > week-end ; pics 9 h et 18 h |
| Ariana | ~205 / sem. | résidentiel dense, population en légère croissance (+0,8 %/sem.) |
| Ben Arous | ~170 / sem. | industriel : pics aux changements d'équipes (6 h, 14 h, 22 h) ; week-end creux |
| La Marsa | ~105 / sem. | littoral : vendredi-samedi soir ; fin de saison (−1,2 %/sem.) |
| La Goulette - Carthage | ~80 / sem. | port, tourisme : fin de saison (−1,5 %/sem.) |

Deux éléments de réalisme supplémentaires : un **jour férié** (15/10, traité comme un dimanche) et un **aléa propre à chaque journée** qui rend les données plus dispersées qu'un Poisson pur (surdispersion). Toutes ces hypothèses sont lisibles en tête de `generer_donnees.py`.

![Exploration](figures/exploration.png)

Ce que l'on voit (et que le modèle doit capturer) : de **forts effets jour de semaine** qui diffèrent selon la zone (b), des profils horaires très différents (c), des tendances lentes et un creux le jour férié (a).

## 2. La méthode et pourquoi

### Choix de conception

1. **Modéliser au jour, prédire à la semaine.** Par zone, il n'y a que 13 totaux hebdomadaires, ce qui est trop peu pour apprendre quoi que ce soit. En revanche il y a 91 comptes journaliers, qui permettent d'estimer l'effet du jour de semaine. Je prévois les 7 jours puis je les additionne.
2. **Un modèle de comptage : la régression de Poisson (GLM, lien log).** Les missions sont des entiers positifs dont la variabilité augmente avec le niveau. Le lien log rend les effets *multiplicatifs* (« le samedi vaut 1,3 fois la moyenne »), ce qui correspond à la manière dont j'ai décrit la demande. Chaque zone a son propre modèle.
3. **Variables explicatives :** jour de la semaine, indicateur de jour férié.
4. **Pas de modèle plus lourd** (ARIMA saisonnier, Prophet, gradient boosting, réseau de neurones). Avec 91 points par zone, ils surajusteraient, seraient plus difficiles à expliquer, et rien ne garantit qu'ils battent un modèle simple. Ils auraient leur place avec des années d'historique réel.
5. **Un intervalle d'incertitude** et non une valeur unique. Pour positionner une flotte, savoir que « Ariana, c'est 206, plausiblement entre 186 et 226 » est plus utile que « 206 ». L'intervalle combine l'incertitude sur les paramètres estimés et le hasard des comptes (loi binomiale négative quand la surdispersion estimée dépasse 1).

### Comment j'ai comparé les méthodes : le backtest

Je rejoue le passé : pour chacune des 5 dernières semaines, je n'utilise que les données antérieures (au moins 8 semaines), je prédis la semaine, puis je compare au réel. Cela donne 5 semaines × 5 zones = 25 prévisions par méthode. Quatre méthodes sont en concurrence :

- **Naïf** : même total que la semaine précédente (référence minimale).
- **Moyenne des 4 dernières semaines** (référence solide).
- **GLM Poisson** : jour de semaine + férié.
- **GLM Poisson + tendance** : idem, avec une tendance linéaire.

![Comparaison des méthodes](figures/comparaison_methodes.png)

| Méthode | Erreur abs. moyenne (missions/sem.) | WAPE* | Biais | Couverture IC 80 % |
|---|---:|---:|---:|---:|
| Naïf | 15,4 | 9,1 % | −1,6 | – |
| Moyenne 4 semaines | 11,6 | 6,8 % | −3,6 | – |
| **GLM Poisson (retenu)** | **11,5** | **6,8 %** | −3,5 | 76 % |
| GLM Poisson + tendance | 12,5 | 7,4 % | −3,1 | 76 % |

\* WAPE = somme des erreurs absolues / somme des valeurs réelles. Biais = prévu − réel en moyenne (négatif = sous-estimation).

### Ce que j'en conclus, et ce qui m'a surpris

- **Le naïf est nettement battu** : les effets de calendrier (jour de semaine, jour férié) apportent une vraie information.
- **Le modèle avec tendance ne fait pas mieux**, alors que j'avais injecté des tendances dans les données. Mon intuition de départ était donc fausse. Les tendances (~1 %/semaine) sont petites devant le bruit d'une semaine à l'autre (de l'ordre de 7 %), et estimer une pente sur 8 à 12 semaines ajoute plus d'incertitude que de justesse.
- **Les trois autres méthodes sont proches**, et 25 prévisions de test sont peu. Pour ne pas conclure sur un coup de chance, j'ai refait toute l'expérience sur **100 jeux de données simulés** (`src/robustesse.py`) :

| Méthode | WAPE moyen | Meilleure méthode sur… |
|---|---:|---:|
| Naïf | 9,5 % | 3 jeux sur 100 |
| Moyenne 4 semaines | 7,6 % | 46 jeux |
| GLM Poisson | 7,8 % | 36 jeux |
| GLM Poisson + tendance | 8,1 % | 15 jeux |

Un point de lecture important : sur ces 100 jeux, le GLM sans tendance n'a **aucun biais global** (+0,06 mission/semaine), mais un **biais par zone qui suit les tendances** : il sous-estime la zone en croissance (Ariana : −9 missions/sem.) et surestime les zones en déclin (La Marsa et La Goulette : +7). Le modèle avec tendance supprime ce biais mais paie en variance : c'est le compromis biais-variance classique.

La moyenne sur 4 semaines est en fait légèrement meilleure en moyenne (+0,17 point de WAPE pour le GLM, erreur-type 0,07 : un écart faible mais réel), et le GLM la bat dans 40 % des cas.

### Pourquoi je retiens quand même le GLM de Poisson

C'est un **compromis assumé** : je paie environ 0,2 point d'erreur relative en échange de choses dont l'exploitation d'une flotte a besoin :
- un **intervalle de prévision** (calibré à 76 % sur 25 points, pour une cible de 80 % : correct, mais l'échantillon est petit) ;
- un traitement explicite des **jours fériés** ;
- une base **extensible** : météo, événements, Ramadan ou granularité horaire s'ajoutent comme des variables, ce qui n'est pas possible avec une moyenne.

La moyenne sur 4 semaines reste affichée dans les résultats comme **prévision de contrôle** : elle donne des valeurs proches du GLM, ce qui rassure (écart total : 833 contre 843).

## 3. Vérification contre la « vérité terrain »

Dans la réalité, on ne connaît jamais l'intensité réelle de la semaine à venir. Ici, comme c'est moi qui ai écrit le générateur, je peux la calculer (`src/verite_terrain.py`) : c'est le nombre de missions *attendu* en moyenne, avant le hasard de Poisson.

| Zone | Espérance vraie | Prévision | Écart | Dans l'IC 80 % ? |
|---|---:|---:|---:|:---:|
| Tunis Centre | 281 | 273 | −2,7 % | oui |
| Ariana | 218 | 206 | −5,8 % | oui |
| Ben Arous | 168 | 170 | +1,3 % | oui |
| La Marsa | 95 | 104 | +9,8 % | oui |
| La Goulette - Carthage | 69 | 79 | +15,3 % | oui |

*(écarts calculés sur les valeurs non arrondies)*

Les cinq valeurs vraies tombent dans l'intervalle, ce qui est rassurant sur son calibrage. En revanche, **les prévisions ponctuelles portent le biais décrit plus haut** : trop hautes pour les zones en déclin, trop basses pour la zone en croissance. La cause est mécanique : un GLM sans tendance estime un niveau moyen sur *tout* l'historique, donc son retard sur une tendance grandit à mesure que l'historique s'allonge. C'est la première chose que je reprendrais (voir « Pour aller plus loin »). Je n'ai volontairement pas changé de méthode après coup en regardant cette seule semaine : en situation réelle cette vérité n'existe pas, et choisir un modèle d'après elle serait de la triche. J'ai gardé le critère fixé avant (backtest, puis robustesse sur 100 jeux).

## 4. Limites (et honnêteté sur ce que le test prouve)

- **Les données sont synthétiques** : le modèle retrouve les motifs que j'y ai mis. Le test montre ma démarche, pas ce que donneraient de vraies données, avec leurs événements imprévus, leur météo et leurs ruptures. L'étude de robustesse teste l'effet du hasard, pas le réalisme du générateur.
- **Seulement 13 semaines** : impossible d'apprendre une saisonnalité annuelle (saison estivale, Ramadan, rentrée).
- **Un seul jour férié** dans l'historique : son coefficient neutralise surtout ce jour dans l'apprentissage ; il n'est pas une mesure fiable de l'effet d'un férié en général.
- **Biais par zone en présence de tendance** (section 3) : le GLM retenu sous-estime les zones en croissance et surestime celles en déclin. Sur la seule réalisation du backtest, le biais global (−3,5 missions/sem.) est surtout du hasard : il disparaît en moyenne sur 100 jeux.
- **Intervalle du total** calculé en supposant les zones indépendantes.
- **Le profil horaire n'est pas utilisé** pour la prévision hebdomadaire (il sert à l'exploration).

## 5. Pour aller plus loin

- **Corriger le biais de tendance** : GLM sur **fenêtre glissante** (par exemple les 6 à 8 dernières semaines), ou tendance « amortie » (régularisée) pour limiter la variance. C'est la piste la plus directe, à comparer avec le même backtest.
- Prévoir **par zone et par tranche horaire** : c'est ce qui sert réellement au positionnement des ambulances (la carte journalière `figures/previsions_journalieres.png` en est un premier pas).
- Ajouter des variables externes (météo, événements, calendrier religieux) dans le même GLM.
- Mutualiser l'information entre zones avec un modèle hiérarchique, utile quand l'historique est court.
- Évaluer les intervalles avec une métrique adaptée (perte « pinball ») et sur un historique plus long.
- Relier la prévision à un **problème d'optimisation** : où placer les véhicules pour minimiser le temps de réponse attendu.

![Prévision journalière](figures/previsions_journalieres.png)
