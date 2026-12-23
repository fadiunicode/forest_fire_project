# TP5 et TP6 — dossier d'accompagnement

Fadila Zaiba et Andriantsoa Nirina — M2 SID, Processus Data, 2026–2027.

## Périmètre et sources

Adaptation au dépôt commun `fadiunicode/forest_fire_project` des consignes
`TP5_application.pdf` et `TP6_monitoring.pdf` (Feda Almuhisen, AMU).
Références de démarche : les dépôts personnels `andriantsoa777/wildfire-pipeline`
et `andriantsoa777/energy-pipeline`, consultés avec l'autorisation du propriétaire.
Le code reste dans le paquet `feux` ; aucun paquet `energy_pipeline` n'est requis.
Données : https://www.kaggle.com/datasets/firecastrl/us-wildfire-dataset.

## Correspondance avec le sujet

| Attendu | Livraison |
| --- | --- |
| Export des modèles choisis dans MLflow | `feux.export_models`, deux joblib et fiches JSON traçables |
| Application depuis un clone, une commande | `uv run streamlit run app/streamlit_app.py`, données autonomes dans `models/` |
| Classification unitaire et par lot | formulaire météo, CSV exemple, validation et téléchargement |
| Clusters expliqués et nouvelle affectation | tableau de profils, noms descriptifs, tailles, formulaire |
| Fraîcheur adaptée au type de projet | dates d'apprentissage et d'export affichées ; fichier fixe |
| Smoke test | `tests/test_app.py`, quatre onglets, formulaires, sélection vide |
| Qualité, dérive, performance et clustering | `feux.monitoring`, rapport Evidently et résumé JSON |
| Un contrôle rendant Actions rouge | qualité, ROC-AUC, stabilité ou groupe sous minimum |
| Conservation des preuves en échec | upload de rapport avec `if: always()` |

Le calendrier des TP (10 décembre) est déjà passé : ce travail est une continuation,
pas une preuve de dépôt à la date initiale. Aucun horodatage ni résultat n'est antidaté.

## Réponses TP5

1. **Prédictions incorrectes en mars :** examiner d'abord les dates/périmètres
   d'apprentissage et test, l'identité/version/run du modèle, puis les métriques et le seuil
   de décision. Vérifier également l'unité des entrées (°C, pas kelvins) et le plan
   d'échantillonnage. L'export est daté et lié à un run réel.
2. **Sécurité joblib :** charger seulement un modèle produit et revu par l'équipe, distribué
   dans un dépôt de confiance. Jamais un joblib téléversé ou téléchargé d'une source inconnue.
   Un fichier sérialisé peut exécuter du code ; une extension n'est pas une garantie.
3. **Cache et TTL :** sans TTL, une table déjà chargée peut rester en cache après le
   rafraîchissement du lendemain, donnant à l'utilisateur des données anciennes. Pour une
   source vivante : TTL ou invalidation par empreinte/date du fichier. Ici la source est fixe ;
   après remplacement des artefacts versionnés, redémarrer l'application pour vider le cache.
4. **Logique dans src :** les calculs des indicateurs, prédictions et profils se testent
   indépendamment de Streamlit. Si l'interface change, ces fonctions restent réutilisables.
   Le code d'affichage n'a pas à réimplémenter le modèle ou le calcul des produits.
5. **Clone sans MLflow :** le code vient de `src/`, les jeux réduits et modèles de `models/`,
   les dépendances de `pyproject.toml` et `uv.lock`, installées par `uv sync --locked`.
   MLflow n'est nécessaire que pour l'entraînement/l'export, pas pour servir les prédictions.

## Réponses TP6

1. **Référence saisonnière :** comparer octobre à septembre signale souvent le refroidissement
   normal ; comparer au mélange de toutes les saisons confond saison et changement durable.
   Pour une source météo vivante, comparer les mêmes jours un an plus tôt. Ici le fichier fixe
   utilise une période finale réservée ; le résultat peut inclure des effets de composition.
2. **Températures et validité :** le chiffre « deux novembres » du TP énergie ne s'applique pas
   à nos séquences de lieux différents. On ne l'invente pas. Une différence de distribution
   ne prouve ni pipeline cassé ni modèle inutilisable : vérifier schéma/unités, puis performance
   sur vrais labels. Notre période nouvelle a 85,5 % de feux : les scores élevés de précision
   et PR-AUC ne prouvent pas une amélioration. ROC-AUC 0,815 ; rappel 0,792.
3. **Dérive non bloquante :** une saison sèche ou un nouvel échantillonnage peuvent changer
   les entrées sans panne. Une dérive déclenche une investigation. Elle pourrait être bloquante
   si elle correspond à une unité erronée, une entrée hors domaine métier ou un risque de
   sécurité démontré ; les valeurs hors schéma sont déjà bloquantes ici.
4. **Méthode explicite :** avec une distance, grand score signifie dérive ; avec certaines
   p-values, c'est l'inverse. Laisser Evidently choisir selon le volume peut changer de test
   et rendre `score > seuil` faux. Nous fixons Wasserstein et son seuil 0,1.
5. **`if: always()` :** sans cela, une alerte empêche les étapes suivantes et on perd précisément
   les preuves nécessaires au diagnostic. Nos rapports sont conservés même si `--check` échoue.
6. **Notifications :** GitHub ne notifie pas automatiquement tous les membres du binôme.
   Chacun active Watch/Custom/Actions selon l'interface et ses préférences. Pour une équipe,
   configurer un routage commun (mail/canal), sans promettre une notification non configurée.

### Exercices adaptés

- **A/B, fraîcheur et trous :** sur un fichier fixe de lieux/jours échantillonnés, une grille
  horaire attendue n'a pas de sens. Les tests injectent NaN, infinis, sentinel 32767,
  colonne absente, modèle/rapport absent et performance sous seuil. Une table hors schéma
  bloque le workflow. Les dates des modèles remplacent le bandeau de fraîcheur temps réel.
- **C :** précision et rappel calculés sur la période nouvelle étiquetée, jamais utilisée
  pour sélectionner le modèle ou le seuil. On ne prétend pas disposer des labels d'hier.
- **D :** parts des groupes sur référence et nouveau, ARI après réajustement sur nouveau,
  distance au centre. Les identifiants sont arbitraires ; l'ARI tolère leur permutation.

## Procédure d'incident

1. Lire le premier `CHECK FAILED` et télécharger l'artefact `monitoring-report`.
2. Qualité invalide : vérifier fichiers et schémas, reconstruire sans modifier le modèle.
3. ROC-AUC/stabilité faibles : vérifier unités, effectifs/classes, composition par année et lieu.
4. Dérive seule : consulter Evidently et les parts des groupes ; ne pas réentraîner par réflexe.
5. Corriger dans une branche, relancer tests et monitoring, faire relire avant fusion.

Simulation sûre d'un contrôle rouge, sans altérer les fichiers versionnés :

```bash
uv run python -c "from feux.monitoring import failed_checks; r={'qualite': {}, 'classification': {'roc_auc': 0.5}}; print(failed_checks(r))"
```

Résultat attendu : une alerte ROC-AUC. Le test unitaire correspondant vérifie ce comportement.

## Limites scientifiques et exploitation

La météo seule ne décrit ni foudre, ni causes humaines, ni végétation. L'échantillonnage des
non-feux rend les scores non calibrés pour le monde réel. Les historiques peuvent se
recouvrir entre mois du test interne. Aucune validation sur lieux entièrement nouveaux,
aucun intervalle de confiance et aucun test opérationnel n'ont été établis.
Le monitoring de dérive couvre les 46 variables du classifieur, incluant les dix du
k-means ; surveiller aussi les distributions des scores de sortie serait utile. La stabilité ARI n'est
pas la qualité métier d'une segmentation. Les seuils restent heuristiques.

## Usage de l'IA et traçabilité

L'assistant a consulté les sujets et dépôts existants, développé l'export et l'interface,
adapté les contrôles TP6, ajouté les tests et préparé les supports oraux. Prompt utilisateur :
continuer le projet avec TP5/TP6 et produire une présentation de dix minutes.
Les modèles et métriques ont été réellement recalculés sur le fichier source local ; les
fiches enregistrent leurs runs MLflow. L'équipe doit relire le code, comprendre les choix,
répéter l'oral et respecter les règles d'usage de l'IA du cours. Aucune note n'est garantie.
