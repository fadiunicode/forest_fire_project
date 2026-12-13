# Prédiction de l'ignition des feux de forêt à partir de la météo

![tests](https://github.com/fadiunicode/forest_fire_project/actions/workflows/tests.yml/badge.svg)

Fadila Zaiba et Andriantsoa Nirina, M2 SID, Aix-Marseille Université, 2026-2027
(projet de Fouille de données, repris dans le cours Processus Data)

À partir de l'historique météo d'un lieu (les 60 jours avant une date), on prédit si un feu
démarre (classification ignition oui / non). On regroupe aussi les situations météo en profils
climatiques avec un k-means.

## Données

US Wildfire Dataset (2014-2025), Kaggle :
https://www.kaggle.com/datasets/firecastrl/us-wildfire-dataset

Le fichier `Wildfire_Dataset.csv` (9,5 millions de lignes) est trop gros pour Git. Il faut le
télécharger et le mettre dans `data/raw/Wildfire_Dataset.csv`.

Le fichier contient 126 799 séquences de 75 jours (une ligne par jour). Les séquences avec
ignition sont étiquetées Yes à partir du jour 60. On décrit chaque séquence par la météo du
jour 60 et par des moyennes sur les 7 et 30 jours d'avant (le jour 60 n'est pas inclus).

Les 200 premières séquences sont copiées dans `data/sample/` (dans Git) : les tests et GitHub
Actions s'en servent pour faire tourner le pipeline sans le gros fichier.

## Installation

Python 3.12 et [uv](https://docs.astral.sh/uv/) :

```
uv sync
```

## Commandes

```
uv run python -m feux.pipeline                    # fichier brut -> data/processed/sequences.parquet
uv run python -m feux.pipeline --echantillon      # pareil sur les 200 séquences de data/sample/
uv run python -m feux.echantillon                 # recrée data/sample/ à partir du fichier brut
uv run python -m feux.train classification        # 8 modèles suivis dans MLflow
uv run python -m feux.train clustering            # k-means pour k = 2 à 8 suivis dans MLflow
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
uv run pytest
uv run ruff check
```

Le pipeline peut être relancé sans risque : il réécrit le tableau en entier, donc deux lancements
donnent le même résultat. Si les données ne passent pas les contrôles, rien n'est enregistré et
la commande s'arrête avec le code 1.

Les réglages (chemins, jour de référence, part du test, graine, valeurs de k) sont dans
`config.toml`.

## Le pipeline

```
fichier brut -> contrôle du brut -> séquences -> nettoyage -> contrôle des séquences -> parquet
```

- `src/feux/ingest.py` : lecture du fichier brut par morceaux de 20 000 séquences
- `src/feux/sequences.py` : une ligne par séquence (`traiter_morceau`) puis nettoyage
  (`nettoyer` : 14 doublons, kelvin -> °C, séquences avec une valeur manquante)
- `src/feux/validate.py` : deux schémas pandera
  - brut : colonnes attendues, étiquette Yes ou No, dates au bon format
  - séquences : plages de chaque variable, aucune valeur manquante, une seule ligne par lieu
    et par date, cible 0 ou 1. Ce schéma aurait détecté le problème qu'on a eu au début :
    les valeurs manquantes codées 32767, qui passaient pour de vraies mesures
- `src/feux/pipeline.py` : enchaîne tout en une commande

## Les modèles

- `src/feux/decoupage.py` : toutes les séquences d'un même mois vont du même côté (train ou
  test). Deux séquences proches dans le temps ont presque le même historique : si on les
  sépare le modèle peut les reconnaître et le score est trop optimiste. La latitude, la
  longitude et la date ne sont jamais données au modèle.
- `src/feux/train.py` :
  - classification : baseline, régression logistique (3 valeurs de C), forêt aléatoire,
    gradient boosting (3 réglages). 10 % des mois du train servent de validation pour choisir
    le seuil (meilleur F1) et le modèle enregistré (meilleure PR-AUC). Le test ne sert qu'au
    score final. La standardisation et le modèle sont dans le même Pipeline.
  - clustering : k-means sur 10 variables météo (pluie passée au log), standardisées. Pour
    chaque k : silhouette, Davies-Bouldin, stabilité entre 5 graines, taille du plus petit
    groupe. Règle de choix : k >= 3 (avec k = 2 on a juste "sec" contre "humide"), stabilité
    >= 0,9, pas de groupe sous 2 % des séquences, puis la meilleure silhouette.

## Résultats du projet de Fouille de données

Test sur 27 mois jamais vus (29 714 séquences, 22,9 % d'ignitions) :

| modèle | ROC-AUC | PR-AUC | F1 |
|---|---|---|---|
| régression logistique | 0,635 | 0,336 | 0,410 |
| forêt aléatoire | 0,652 | 0,359 | 0,418 |
| gradient boosting | 0,653 | 0,361 | 0,418 |
| CNN sur les séquences brutes | 0,684 | 0,415 | 0,435 |

Un modèle qui répond toujours "ignition" a un F1 de 0,373. Parmi les 5 % de séquences que le
gradient boosting juge les plus à risque, 47 % sont de vraies ignitions (contre 22,9 % en
moyenne).

Le k-means donne 3 profils : chaud et sec (34 % d'ignitions), intermédiaire (31 %), frais et
humide (15 %).

Le notebook `notebooks/projet_feux_foret_groupe7.ipynb` garde toute la démarche, les figures,
SHAP et le deep learning. Il importe les fonctions de `src/` au lieu de les recopier. Les
fichiers de `modeles/` et `figures/` sont ceux du projet de Fouille de données, et
`rendu_feux/` contient le rendu de ce projet (présentation, vidéo).

## Organisation

```
config.toml              réglages
src/feux/                le code (config, ingest, sequences, validate, pipeline, decoupage, train)
tests/                   tests pytest
notebooks/               le notebook du projet (démarche et figures)
data/sample/             200 séquences du fichier brut (dans Git)
data/raw/                le fichier Kaggle (pas dans Git)
data/processed/          sortie du pipeline (pas dans Git)
.github/workflows/       tests à chaque push et à chaque pull request
```

## Usage de l'IA

Les tâches concernées et les prompts sont détaillés dans le rapport.
