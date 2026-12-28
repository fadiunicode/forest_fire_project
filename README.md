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

## TP5 — Application du projet commun

Référence vérifiée : tes commits **TP5 done** (`9a3391e`) et **TP6 done** (`52043af`)
dans `andriantsoa777/energy-pipeline`, ainsi que les deux sujets PDF.
La comparaison point par point est dans [l’audit du sujet](docs/AUDIT_SUJET_TP5_TP6.md).

```bash
uv sync --locked
uv run streamlit run app/streamlit_app.py
```

Ouvrir http://localhost:8501. **Aucun fichier Kaggle ni `mlflow.db` n'est nécessaire** :
`models/` contient deux modèles exportés du registre, leurs fiches (run, version, dates,
seuil, métriques, version sklearn) et trois petits jeux Parquet. Ne charger des `.joblib`
que depuis une source de confiance ; un tel fichier peut exécuter du code. L'application
n'accepte que des CSV utilisateurs, jamais un modèle téléversé.

Les quatre onglets :
- **Indicateurs** : filtres par année, effectif, part d'ignitions, température et trois graphiques.
- **Score d'ignition** : formulaire « et si », seuil réglable, prédictions CSV et téléchargement,
  fiche du modèle. Les autres variables du scénario restent fixes : ce n'est pas une simulation physique.
- **Profils météo** : moyennes et tailles des groupes, noms descriptifs, affectation d'une
  séquence ou d'une nouvelle situation saisie dans un formulaire.
- **Monitoring** : qualité, dérive, métriques et alertes du dernier rapport versionné.

Le bandeau affiche les **dates d'apprentissage et d'export**, pas une fausse fraîcheur météo :
il s'agit d'un fichier historique fixe. Les graphiques portent sur **1 500 séquences de test**,
pas sur toute la population américaine. Les scores ne sont pas des probabilités réelles de feu.
La météo du jour 60 est incluse : le système n'est pas une prévision à J-1.

![Application](reports/app_indicateurs.png)

### Reconstruire les artefacts (uniquement pour le développement)

Le fichier complet doit être dans `data/raw/Wildfire_Dataset.csv` :

```bash
uv run python -m feux.pipeline
uv run python -m feux.train classification
uv run python -m feux.train clustering
# Autorisation limitée à la lecture des modèles que l'on vient de créer localement :
MLFLOW_ALLOW_MODEL_CODE_EXECUTION=true uv run python -m feux.export_models
uv run python -m feux.monitoring
```

PowerShell : définir `$env:MLFLOW_ALLOW_MODEL_CODE_EXECUTION='true'` avant l'export, puis
`Remove-Item Env:MLFLOW_ALLOW_MODEL_CODE_EXECUTION` après. Ne jamais autoriser un registre inconnu.
L'échantillon de 200 séquences suffit au pipeline et à ses tests, **pas** à reconstruire
les périodes historiques complètes du monitoring.

### Nouvelle évaluation pour TP5/TP6

Cette version ne réutilise pas les chiffres du notebook comme métriques de déploiement.
On réserve les séquences du **1er janvier 2024 au 29 mars 2025** comme « données nouvelles ».
L'apprentissage et la sélection n'utilisent que les dates **avant le 2 novembre 2023** :
60 jours d'embargo évitent le recouvrement des historiques avec la période nouvelle.
Sur la période antérieure, le découpage train/validation/test reste groupé par mois,
comme dans le projet original. Il n'est pas un backtest chronologique ; des historiques
peuvent encore se recouvrir aux frontières de ces mois. Une validation temporelle purgée
et géographique serait nécessaire avant tout usage réel.

Résultats **recalculés** du modèle exporté (gradient boosting, sélection par PR-AUC validation) :

| Indicateur | Test historique (26 233 séquences) | Période nouvelle (4 855 séquences) |
| --- | ---: | ---: |
| Part d'ignitions | 23,2 % | 85,5 % |
| ROC-AUC | 0,666 | 0,815 |
| PR-AUC | 0,362 | 0,951 |
| Précision (seuil 0,44945) | 0,295 | 0,945 |
| Rappel | 0,821 | 0,792 |

**Ces colonnes ne prouvent pas une amélioration dans le temps.** Le jeu a changé de
composition. Précision et PR-AUC dépendent de la prévalence ; la ROC-AUC est moins sensible
à la prévalence seule, mais varie aussi si les distributions des positifs ou négatifs changent.
Les trois groupes du modèle exporté ont une silhouette de 0,237 et une stabilité entre
initialisations de 0,987. Leurs numéros n'ont pas de signification ordinale.

## TP6 — Monitoring

```bash
uv run python -m feux.monitoring          # JSON + rapport Evidently HTML
uv run python -m feux.monitoring --check  # code 1 si un contrôle bloquant échoue
```

| Contrôle | Seuil | Bloquant |
| --- | --- | --- |
| Qualité de référence et données nouvelles | aucune table vide, valeur manquante, doublon lieu/date ou valeur hors schéma Pandera | oui |
| ROC-AUC sur les données nouvelles réservées | < 0,60 | oui |
| Stabilité du clustering réajusté sur la période nouvelle (ARI) | < 0,60 | oui |
| Plus petit groupe affecté par le modèle exporté | < 2 % | oui |
| Dérive des 46 entrées du classifieur (incluant les 10 du k-means) | Wasserstein normalisée > 0,1 | non |

Les seuils sont des **garde-fous pédagogiques heuristiques**, définis avant l'exécution,
pas des seuils métier validés. `models/reference.parquet` est un échantillon de 5 000
séquences de l'apprentissage réel du classifieur ; `nouveau.parquet` contient toute la
période réservée. Les parts des groupes et la distance médiane au centre sont aussi suivies.
Le réajustement utilisé pour l'ARI **ne remplace jamais** le modèle exporté.

Les comparaisons couvrent des périodes de composition différente : une dérive peut refléter
la saison ou le plan d'échantillonnage, pas une panne. Le choix explicite de Wasserstein
(distance croissante = plus de dérive) évite de confondre distance et p-value.
La dérive couvre les 46 entrées du classifieur, dont les 10 entrées du k-means.
Le JSON détaille aussi la proportion de valeurs manquantes de chaque colonne.

Le fichier est fixe : pas de contrôle d'âge artificiel à 72 h ni de jours « manquants »
sur des séquences tirées au hasard. Les dates des modèles sont affichées. Le sujet autorise
l'absence de rafraîchissement planifié dans ce cas. Une mise en production demanderait une
source météo vivante et des labels officiels disponibles après les événements.

**Workflow** `.github/workflows/monitoring.yml` : lancement manuel ou après modification des
modèles/du monitoring ; `--check` rend l'exécution rouge en cas de problème. Le JSON et le
HTML sont conservés comme artefacts 14 jours, **même si le contrôle échoue** (`if: always()`).
Le JSON local versionné alimente la démo ; l'artefact Actions contient le rapport recalculé.
Une exécution rouge demande une analyse, pas un réentraînement automatique.
Selon les réglages GitHub, l'auteur/les abonnés à l'exécution reçoivent les notifications :
chaque membre doit activer les notifications Actions du dépôt ; le dépôt seul ne garantit
pas que tout le groupe reçoit un e-mail. Pour une exploitation collective : routage vers
une boîte d'équipe ou un canal d'alerte, à configurer avec son accord.

Les réponses au sujet, la correspondance des livrables et la procédure d'incident sont dans
[`docs/TP5_TP6.md`](docs/TP5_TP6.md). La présentation de 10 minutes est dans `presentation/`.

## Présentation du projet complet — 10 minutes

Le support dans `presentation/` couvre **tout le projet**, pas uniquement TP5/TP6 :
exploration et biais du jeu, préparation et protocole, régression/forêt/gradient boosting,
GRU et CNN, k-means et SHAP, puis pipeline reproductible, MLflow, application et monitoring.
Les résultats initiaux (`modeles/`, test de 29 714 séquences) sont explicitement distingués
du modèle servi (`models/`, test de 26 233 séquences). Le plan chronométré et les sources sont
versionnés dans `presentation/projet_complet.json` et `presentation/NOTES_ORAL_10_MIN.md`.
