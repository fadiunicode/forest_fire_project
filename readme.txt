PROJET FOUILLE DE DONNÉES - M2 SID - AIX-MARSEILLE UNIVERSITÉ - 2026-2027
Prédiction du risque d'ignition des feux de forêt à partir de données météorologiques
Fadila ZAIBA et Andriantsoa NIRINA

======================================================================
1. DONNÉES
======================================================================
Jeu de données : US Wildfire Dataset (2014-2025), Kaggle
https://www.kaggle.com/datasets/firecastrl/us-wildfire-dataset

Le fichier n'est pas inclus dans le zip (trop volumineux).
Le télécharger et le placer ici : data/Wildfire_Dataset.csv

2. INSTALLATION
Python 3.12
pip install -r requirements.txt

3. EXÉCUTION

Tous les scripts se lancent depuis la racine du projet (dossier feux/),
car ils utilisent des chemins relatifs (data/, figures/, modeles/).
Exemple : python code/pipeline/01_build_sequences.py
Les dossiers figures/ et modeles/ sont créés automatiquement.

4. STRUCTURE DU CODE

feux/
  code/
    exploration/   Scripts de diagnostic qui ont guidé nos choix
    pipeline/      Projet final, à exécuter dans l'ordre (01 à 10)
  data/            Données brutes et fichiers produits
  figures/         Figures produites par les scripts
  modeles/         Paramètres optimisés et tableaux de résultats
  requirements.txt
  readme.txt


4.1 code/exploration/ (historique de la démarche)
a_premiere_exploration.py
    Première exploration du fichier brut : types, valeurs manquantes,
    doublons, distribution de la cible, plages de valeurs, corrélations.
    A révélé que le fichier contient 9,5 millions de lignes au lieu des
    126 800 échantillons annoncés.

b_verif_blocs_75_jours.py
    Vérifie l'hypothèse selon laquelle le fichier est organisé en
    séquences de 75 jours consécutifs (un lieu par bloc de 75 lignes).

c_position_etiquettes.py
    Localise les étiquettes positives dans les séquences : elles occupent
    toujours les 15 derniers jours (positions 60 à 74).

d_baseline.py
    Premiers modèles (régression logistique, forêt aléatoire, gradient
    boosting) avec les réglages par défaut, sur un découpage stratifié.
    Écrit data/train.csv et data/test.csv.

e_comparaison_decoupages.py
    Compare un découpage stratifié, un découpage par date et l'ajout de
    la latitude/longitude. À lancer APRÈS d_baseline.py (il relit
    data/train.csv et data/test.csv).

4.2 code/pipeline/ (projet final, dans l'ordre)
01_build_sequences.py   (quelques minutes)
    Lit le fichier brut par morceaux, le restructure en une ligne par
    séquence (jours 0 à 60 uniquement), remplace les valeurs codées 32767
    par des valeurs manquantes, construit les variables d'historique
    (moyennes sur 7 et 30 jours, cumuls de pluie, jours secs), convertit
    les températures en °C, supprime les doublons et les séquences
    incomplètes.
    Produit : data/wildfire_sequences.csv (126 442 séquences)

02_eda_sequences.py
    Analyse exploratoire sur les séquences : taux d'ignition par année et
    par mois, plages, corrélations avec la cible, boîtes à moustaches,
    carte des séquences.
    Produit : figures/sequences/

03_split_mois.py
    Crée le découpage train/test définitif (80/20), où toutes les
    séquences d'un même mois sont du même côté, pour éviter les fuites
    entre fenêtres d'historique qui se chevauchent. Évalue aussi le
    gradient boosting sur ce découpage.
    Produit : data/train_mois.csv, data/test_mois.csv

04_optimisation.py   (environ 10 minutes)
    Optimise les hyperparamètres de la régression logistique, de la
    forêt aléatoire et du gradient boosting par validation croisée
    groupée par mois (critère : PR-AUC).
    Produit : modeles/meilleurs_params_mois.json,
              modeles/resultats_optimisation_mois.csv
    Nécessite : 03

05_evaluation.py   (quelques minutes)
    Évaluation finale des trois modèles : choix du seuil par validation
    croisée, précision, rappel, F1, ROC-AUC, PR-AUC, courbes ROC et
    précision-rappel, matrices de confusion, taux d'ignition parmi les
    situations jugées les plus à risque (top 5/10/20/50 %).
    Produit : modeles/resultats_finaux_mois.csv, figures/evaluation_mois/
    Nécessite : 04

06_shap.py
    Interprétation du gradient boosting avec les valeurs SHAP :
    importance des variables, sens des effets, graphes de dépendance.
    Produit : figures/shap_mois/
    Nécessite : 04

07_verification_saison.py
    Vérifie l'effet du rayonnement solaire à saison égale (mise en
    évidence d'un paradoxe de Simpson lié à la saison).
    Nécessite : 01

08_kmeans.py
    Clustering k-means des situations météorologiques (choix de k par
    méthode du coude et score de silhouette), profils climatiques et
    taux d'ignition par groupe.
    Produit : figures/kmeans/
    Nécessite : 01

09_build_tensors.py   (quelques minutes)
    Construit les séquences brutes (61 jours x 15 variables) pour le deep
    learning, alignées sur le découpage par mois.
    Produit : data/sequences_dl_mois.npz
    Nécessite : 03

10_deep_learning.py   (environ 25 minutes sur CPU)
    Entraîne un réseau récurrent GRU sur les séquences brutes, avec arrêt
    anticipé, choix du seuil sur un ensemble de validation, et évaluation
    sur le même test que les autres modèles.
    Produit : modeles/resultats_dl_gru_mois.csv
    Nécessite : 09
    Remarque : l'usage du deep learning a été autorisé par l'enseignante.

5. USAGE DE L'IA

Les tâches concernées et les prompts sont détaillés dans le rapport.
