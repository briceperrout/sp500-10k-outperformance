# Battre le S&P 500 après un rapport annuel ? (10-K, walk-forward, clustering de styles)

Une entreprise du S&P 500 publie son rapport annuel (10-K). Son action fera-t-elle mieux que l'indice
l'année suivante ? Le projet construit un modèle qui classe les sociétés, puis vérifie si ce classement
tient en conditions réelles.

Projet d'équipe du cours « Introduction to AI » (IMT Atlantique, automne 2025), mené avec Luca
Uszynski. Le dépôt d'origine est [lucausz/FinanceAnalysisAI](https://github.com/lucausz/FinanceAnalysisAI),
et l'historique Git de l'équipe est conservé ici.

## En bref

Non, pas de façon fiable. Sur 2014 à 2022, le modèle final atteint une AUC de 0,52, et son portefeuille
ne bat pas le reste de façon significative. J'ai relu puis corrigé l'évaluation : la conclusion reste
la même, avec un signal faible qui change d'une année à l'autre.

## Données

- Les rapports viennent de [`jlohding/sp500-edgar-10k`](https://huggingface.co/datasets/jlohding/sp500-edgar-10k) :
  6 282 rapports 10-K (2010 à 2022), avec la capitalisation, le code SIC et le rendement à 252 séances
  après publication.
- La correspondance entre CIK et ticker est dans `data/cik_ticker.csv` (les membres actuels du S&P 500).
- Les prix du S&P 500 et de chaque action viennent de `yfinance`.

## Le modèle final (`src/model_final.py`)

1. La cible est le rendement de l'action divisé par celui du S&P 500 sur la même année, passé au log
   puis centré-réduit par année. Ce z-score retire l'effet de marché : on classe les sociétés entre
   elles, au lieu de chercher à prédire si 2020 fut une bonne année.
2. Les variables sont toutes calculées avant la date du rapport : momentum à 3, 6 et 12 mois,
   volatilité à 3 mois, perte maximale sur 12 mois, taille (log de la capitalisation), code SIC et
   indicateur Covid.
3. Seuls les 30 % meilleurs et les 30 % pires rendements servent à l'entraînement, le milieu de la
   distribution étant surtout du bruit.
4. Le walk-forward est annuel : pour tester l'année Y, on entraîne sur toutes les années précédentes,
   de 2014 à 2022, avec une régression logistique et XGBoost.
5. Un KMeans à 4 groupes classe les sociétés par « style » (taille, secteur, momentum, volatilité,
   drawdown). Les portefeuilles peuvent ensuite exclure certains groupes ou plafonner leur part.
6. Le portefeuille retient les 20 % de sociétés les mieux notées, que l'on compare au reste.

## Ce que l'évaluation d'origine mesurait mal

En relisant le code, on trouve quatre problèmes. Aucun n'est une erreur de calcul. Chacun fait pourtant
mesurer autre chose que ce que le modèle ferait en conditions réelles.

| Problème | Dans `model_final.py` | Effet |
|---|---|---|
| Test filtré avec le futur | En test, on ne garde que les 30 % meilleurs et pires rendements de l'année testée | Le modèle n'a qu'à séparer des cas extrêmes, plus faciles, qu'on ne connaît pas à l'avance |
| Pas d'embargo | Pour tester Y, l'entraînement inclut Y−1, dont la cible court jusqu'en Y | Les rendements appris et testés se chevauchent |
| Clusters choisis après coup | KMeans entraîné sur 2010 à 2022, clusters {2, 3} retenus d'après leurs résultats sur 2014 à 2022 | On sélectionne sur les données de test (*data snooping*) |
| Texte inutilisé | La clé `item_1a` n'existe pas (la colonne s'appelle `item_1A`), et le texte n'entre pas dans le modèle | Le modèle final est un modèle de prix et de taille, pas une analyse des 10-K |

`src/evaluation_corrigee.py` reprend les mêmes données, les mêmes variables et les mêmes modèles. Seule
l'évaluation change : test sur toutes les sociétés de l'année, un an d'embargo, KMeans réappris à
chaque pli sur l'entraînement seul, et aucun cluster choisi d'après le test.

## Résultats

Les deux scripts ont tourné le 6 décembre 2026 sur les mêmes 4 340 rapports (434 sociétés), avec les
prix `yfinance` du jour.

| | `model_final.py` (évaluation d'origine) | `evaluation_corrigee.py` |
|---|---|---|
| AUC XGBoost, moyenne 2014 à 2022 | 0,517 | 0,523 |
| AUC régression logistique | 0,508 | 0,516 |
| Top 20 % contre le reste | +3,9 % (moyenne annuelle, sur les extrêmes du test) | +1,5 % par an en log, IC 95 % [−1,7 % ; +4,4 %] |
| Portefeuille filtré sur les clusters {2, 3} | +0,1 % | sans objet (aucun cluster choisi) |

AUC XGBoost par année, évaluation corrigée :

| 2014 | 2015 | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 |
|---|---|---|---|---|---|---|---|---|
| 0,55 | 0,50 | 0,52 | 0,51 | 0,62 | 0,55 | 0,60 | 0,48 | 0,39 |

Contrairement à ce qu'on pourrait attendre, les fuites ne gonflaient pas le résultat ici : les deux
évaluations donnent un modèle proche du hasard. La version corrigée est simplement celle qu'on peut
défendre.

Le signal existe certaines années (2018 à 2020), puis s'inverse en 2022. Avec une seule année de test,
on aurait pu conclure à tort dans un sens comme dans l'autre.

Les clusters, eux, ne sont pas stables. Le KMeans numérote ses groupes arbitrairement : rejoué avec d'autres
données, le « cluster 3 » n'est plus le même groupe. Résultat : la politique « clusters {2, 3} » codée
en dur fait ici moins bien que le portefeuille sans filtre, et dans l'évaluation corrigée, l'AUC d'un
même cluster va de 0,30 à 0,67 selon l'année. Les scénarios « clusters {2, 3} » et « cluster 3 seul »
donnent d'ailleurs exactement le même résultat, puisque le cluster 3, servi en premier et sans plafond,
remplit à lui seul tout le portefeuille.

Les sorties complètes sont dans `results/evaluation_corrigee.json` et `results/model_final_sortie.txt`.

## Les essais avant le modèle final

`experiments/` garde les scripts du projet, dans l'ordre où l'équipe les a essayés.

- Le texte d'abord : embeddings MiniLM puis FinBERT de la MD&A (Item 7), par paragraphe, avec une ACP
  (`StockPicking_Item7Paragraphs*.py`, `Embeddings.py`).
- Des modèles sans texte, avec et sans indicateur Covid (`StockPickingSansTexte*.py`).
- D'autres sources : les variables du corpus PleIAs SEC 2000 à 2024 (`StockPicking_PleIAsSEC_*.py`,
  `data/pleias_sec/`) et la composition historique du S&P 500 (`SP500_ConstituentsPerYear.py`).
- Des variantes du modèle final : plusieurs horizons, des seuils par secteur, une optimisation des seuils
  par grille (`meilleurs_modeles/`).
- Un premier clustering non supervisé (`non_supervise/`).

Ce sont des étapes de travail. Ils ne sont pas nettoyés, et tous ne tournent pas en l'état.

## Installation et utilisation

```bash
python3.12 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python -m src.evaluation_corrigee   # ~1 Go de 10-K + prix de ~500 actions (mis en cache), écrit results/
python -m src.model_final           # modèle final d'origine, sortie console
```

## Limites

- Biais du survivant : seules les sociétés membres du S&P 500 aujourd'hui sont gardées. Celles qui ont
  quitté l'indice, souvent après une mauvaise passe, manquent à l'appel.
- Exécution idéalisée : pas de frais, achat au cours du jour de publication.
- Les sociétés d'une même année partagent le même marché, elles ne sont donc pas indépendantes. C'est
  pourquoi l'intervalle de confiance de l'écart de portefeuille est calculé en tirant des blocs d'années.

## Licence

MIT, Luca Uszynski et Brice Perrout. Voir [LICENSE](LICENSE).
