# Battre le S&P 500 après un rapport annuel ? (10-K, walk-forward, clustering de styles)

Après la publication de son rapport annuel (10-K), une action du S&P 500 fera-t-elle mieux que
l'indice sur l'année suivante ? Le projet construit un modèle de classement des sociétés, puis
vérifie si ce classement tient en conditions réelles.

Projet d'équipe du cours « Introduction to AI » (IMT Atlantique, automne 2025), Luca Uszynski et
Brice Perrout. Dépôt d'origine : [lucausz/FinanceAnalysisAI](https://github.com/lucausz/FinanceAnalysisAI).
L'historique Git de l'équipe est conservé ici.

## En bref

Non, pas de façon fiable. Rejoué sur 2014–2022, le modèle final atteint une AUC de 0,52 et son
portefeuille ne bat pas le reste de façon significative. La relecture de l'évaluation, puis sa
correction, aboutissent à la même conclusion, avec un signal faible et instable d'une année à l'autre.

## Données

- **Rapports** : [`jlohding/sp500-edgar-10k`](https://huggingface.co/datasets/jlohding/sp500-edgar-10k),
  6 282 rapports 10-K (2010–2022) avec capitalisation, code SIC et rendement à 252 séances après publication.
- **Correspondance CIK → ticker** : `data/cik_ticker.csv`, liste des membres actuels du S&P 500.
- **Prix** : `yfinance`, pour le S&P 500 et pour chaque action.

## Le modèle final (`src/model_final.py`)

1. **Cible** : rendement de l'action divisé par celui du S&P 500 sur la même année, en log, puis
   **centré-réduit par année**. Le z-score retire l'effet du marché de l'année : on classe les
   sociétés entre elles au lieu de prédire si 2020 fut une bonne année.
2. **Variables**, toutes calculées **avant** la date du rapport : momentum à 3, 6 et 12 mois,
   volatilité à 3 mois, perte maximale sur 12 mois, taille (log de la capitalisation), code SIC,
   indicateur Covid.
3. **Entraînement sur les extrêmes** : seuls les 30 % meilleurs et 30 % pires rendements servent à
   l'entraînement. Le milieu de distribution est surtout du bruit.
4. **Walk-forward annuel** : pour tester l'année Y, on entraîne sur toutes les années antérieures,
   de 2014 à 2022. Régression logistique et XGBoost.
5. **Clustering de styles** : un KMeans à 4 groupes sur taille, secteur, momentum, volatilité et
   drawdown. Les portefeuilles peuvent ensuite exclure ou plafonner certains groupes.
6. **Portefeuille** : les 20 % de sociétés les mieux notées, comparées au reste.

## Ce que l'évaluation d'origine mesurait mal

Une relecture du code a mis en évidence quatre problèmes. Ils ne viennent pas d'une erreur de
calcul : chacun fait mesurer autre chose que ce que le modèle ferait en conditions réelles.

| Problème | Dans `model_final.py` | Effet |
|---|---|---|
| Test filtré avec le futur | En test, seuls les 30 % meilleurs et pires rendements **de l'année testée** sont gardés | Le modèle n'a qu'à séparer des cas extrêmes, plus faciles, qu'on ne connaît pas à l'avance |
| Pas d'embargo | Pour tester Y, l'entraînement inclut Y−1, dont la cible court jusqu'en Y | Chevauchement entre les rendements appris et ceux testés |
| Clusters choisis après coup | KMeans entraîné sur 2010–2022 ; clusters {2, 3} retenus d'après leurs résultats sur 2014–2022 | Sélection sur les données de test (*data snooping*) |
| Texte inutilisé | La clé `item_1a` n'existe pas (la colonne est `item_1A`) et le texte n'entre pas dans le modèle | Le modèle final est un modèle de prix et de taille, pas d'analyse de 10-K |

`src/evaluation_corrigee.py` reprend **les mêmes données, variables et modèles**, et ne change que
l'évaluation : test sur toutes les sociétés de l'année, un an d'embargo, KMeans réappris à chaque
pli sur l'entraînement seul, et aucun cluster choisi d'après le test.

## Résultats

Les deux scripts ont été exécutés le 6 décembre 2026 sur les mêmes 4 340 rapports (434 sociétés),
avec les prix `yfinance` du jour.

| | `model_final.py` (évaluation d'origine) | `evaluation_corrigee.py` |
|---|---|---|
| AUC XGBoost, moyenne 2014–2022 | 0,517 | 0,523 |
| AUC régression logistique | 0,508 | 0,516 |
| Top 20 % contre le reste | +3,9 % (moyenne annuelle, sur les extrêmes du test) | +1,5 % par an en log, IC 95 % [−1,7 % ; +4,4 %] |
| Portefeuille filtré sur les clusters {2, 3} | +0,1 % | sans objet (aucun cluster choisi) |

AUC XGBoost par année, évaluation corrigée :

| 2014 | 2015 | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 |
|---|---|---|---|---|---|---|---|---|
| 0,55 | 0,50 | 0,52 | 0,51 | 0,62 | 0,55 | 0,60 | 0,48 | 0,39 |

**Lecture.**

- Les fuites ne gonflaient pas le résultat ici : les deux évaluations donnent un modèle proche du hasard.
  La version corrigée est simplement celle qu'on peut défendre.
- Le signal existe certaines années (2018 à 2020), puis s'inverse en 2022. Une seule année de test
  aurait pu faire conclure à tort dans un sens ou dans l'autre.
- **Les clusters ne sont pas stables.** Le KMeans numérote ses groupes arbitrairement : rejoué avec
  d'autres données, le « cluster 3 » n'est plus le même groupe, et la politique « clusters {2, 3} »
  codée en dur fait ici moins bien que le portefeuille sans filtre. Dans l'évaluation corrigée, l'AUC du
  même cluster varie de 0,30 à 0,67 selon l'année.
- Les scénarios « clusters {2, 3} » et « cluster 3 seul » donnent un résultat identique : le cluster 3,
  servi en premier sans plafond, remplit à lui seul tout le portefeuille.

Sorties complètes : `results/evaluation_corrigee.json` et `results/model_final_sortie.txt`.

## Les expériences avant le modèle final

`experiments/` garde les scripts du projet dans l'ordre où l'équipe les a essayés :

- **Texte** : embeddings MiniLM puis FinBERT de la section MD&A (Item 7), par paragraphe, avec ACP
  (`StockPicking_Item7Paragraphs*.py`, `Embeddings.py`).
- **Variables seules** : modèles sans texte, avec et sans indicateur Covid (`StockPickingSansTexte*.py`).
- **Autres sources** : variables du corpus PleIAs SEC 2000–2024 (`StockPicking_PleIAsSEC_*.py`,
  `data/pleias_sec/`), composition historique du S&P 500 (`SP500_ConstituentsPerYear.py`).
- **Variantes du modèle final** : horizons multiples, seuils par secteur, optimisation des seuils
  par grille (`meilleurs_modeles/`).
- **Non supervisé** : premier clustering (`non_supervise/`).

Ces scripts sont des étapes de travail : ils ne sont ni nettoyés ni tous exécutables en l'état.

## Installation et utilisation

```bash
python3.12 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python -m src.evaluation_corrigee   # ~1 Go de 10-K + prix de ~500 actions (mis en cache), écrit results/
python -m src.model_final           # modèle final d'origine, sortie console
```

## Limites qui demeurent

- **Biais du survivant** : seules les sociétés membres du S&P 500 **aujourd'hui** sont gardées. Celles
  qui ont quitté l'indice, souvent après une mauvaise passe, manquent.
- **Exécution idéalisée** : pas de frais, achat au cours du jour de publication.
- **Années dépendantes** : les sociétés d'une même année partagent le même marché. L'intervalle de
  confiance de l'écart de portefeuille est donc calculé par tirage de blocs d'années.

## Licence

MIT, Luca Uszynski et Brice Perrout. Voir [LICENSE](LICENSE).
