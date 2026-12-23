# Vérification contre le sujet et les TP énergie de Nirina

## Références exactes vérifiées

- Dépôt de référence : https://github.com/andriantsoa777/energy-pipeline.
- Arbre au commit **TP5 done** :
  [`9a3391e8660747be55bbc0cc1cefd0b8a86ac61f`](https://github.com/andriantsoa777/energy-pipeline/commit/9a3391e8660747be55bbc0cc1cefd0b8a86ac61f).
- Arbre au commit **TP6 done** :
  [`52043afbaf7b8e9e943bd46afe215352e5135118`](https://github.com/andriantsoa777/energy-pipeline/commit/52043afbaf7b8e9e943bd46afe215352e5135118).
- Sujets lus : **TP5_application.pdf**, 10 pages, et **TP6_monitoring.pdf**, 8 pages,
  Feda Almuhisen, M2 SID, Processus Data, AMU, 2026–2027.
- Lien Etulab fourni : https://etulab.univ-amu.fr/n22021899/energy-pipeline.
  Son contenu n'a pas pu être vérifié via le navigateur ; ne pas présumer que son historique
  est identique à GitHub. La comparaison du code porte sur les commits GitHub ci-dessus.

Les commits « done » sont des jalons : TP5 ajoute essentiellement le README ; l'application
et les exports existent dans les commits précédents. TP6 ajoute documentation et affichage
modèle à un monitoring déjà introduit. L'audit examine donc **les arbres complets à ces
commits**, pas uniquement leurs diffs.

Le dépôt à compléter reste **fadiunicode/forest_fire_project**. Le dépôt énergie n'a pas été
modifié : il sert de référence, pas de destination.

## TP5 : correspondance point par point

| Sujet | Référence énergie | Adaptation feux de forêt |
| --- | --- | --- |
| §1, export du registre | export_models, deux joblib et fiches | mêmes livrables dans `feux.export_models` et `models/` ; vrais runs MLflow |
| §2, produits TP4 | indicateurs, classifieur, k-means | indicateurs météo, score d'ignition et profils climatiques |
| Ex. A, indicateur défini | KPI métier énergie et définition | nombre de séquences, part d'ignitions du jeu et température, définitions affichées |
| Ex. B, décision et seuil | formulaire et seuil réglable | formulaire, score, décision, seuil et compromis rappel/faux positifs expliqués |
| Prédictions multiples | CSV et téléchargement | CSV exemple, validation des entrées et téléchargement |
| Ex. C, noms des clusters | noms des profils journaliers | frais/humide, intermédiaire, chaud/sec, moyennes et tailles ; nouvelle affectation |
| Fraîcheur | âge de la table horaire vivante | dates des modèles affichées, conformément au tableau « Apply this to your own project », p. 9–10 |
| §3, smoke test | AppTest | quatre onglets, formulaire et sélection vide testés, sans ignorer le test faute de données |
| §4, clone propre | démarrage sans DB MLflow | vérifié sans CSV brut, DB ou environnement recopié |
| §5, livraison | commit TP5 done, commande README | commit `d2678eb` sur main du projet feux ; commande documentée |

## TP6 : correspondance point par point

| Sujet | Référence énergie | Adaptation feux de forêt |
| --- | --- | --- |
| §1, fraîcheur et complétude | 72 h, 2 % des heures attendues | fichier fixe de séquences échantillonnées : pas de grille horaire attendue ; qualité Pandera, tables non vides et dates des modèles |
| §1, dérive explicite | Wasserstein, comparaison saisonnière | même méthode explicite ; train contre période réservée, avec avertissement saison/composition |
| Contrôles de qualité, p. 8 | table horaire | NaN, doublons lieu/date, hors plage ; proportions manquantes par colonne dans le JSON |
| Dérive des entrées, p. 8 | variables énergie/météo | toutes les 46 entrées réelles du classifieur, incluant les 10 du clustering |
| Ex. C, performance | précision/rappel des jours récents étiquetés | précision, rappel, PR-AUC et ROC-AUC sur 2024–2025 réservé, comparés à la fiche |
| Ex. D, clustering | parts par période | parts référence/nouveau, stabilité ARI réévaluée et distance aux centres |
| §2–3, tests et simulation | ancienneté, trous horaires | corruption/NaN, valeurs hors plage, performance sous seuil, contrôle CLI rouge et dérive non bloquante |
| §4, workflow et preuves | refresh quotidien, upload always | monitoring sur modification pertinente ou manuel ; rapports conservés 14 jours même en échec |
| Adaptation fichier fixe, p. 8 | non nécessaire pour énergie vivante | période finale réservée ; le sujet autorise d'omettre la partie planifiée si le fichier est fixe |
| §5, rapport | contrôles, seuils et notifications | README et `TP5_TP6.md` ; configuration des notifications à faire par chaque membre |
| §5, livraison | commit TP6 done | commit `93954b9` sur main du projet feux, puis complément d'audit |

Il serait incorrect de copier mécaniquement les seuils « 72 heures / 2 % des heures » dans
un jeu de lieux/jours échantillonnés : les jours absents ne sont pas forcément des données
manquantes. La dernière page du sujet donne précisément l'adaptation classification/clustering.

## Compléments apportés après cette vérification

- Dérive étendue des dix variables climatiques aux **46 entrées du classifieur**.
- Proportion de valeurs manquantes par colonne ajoutée au résumé de qualité.
- Journal CLI détaillant qualité, périodes, performance, clustering et dérive.
- Tests de couverture de toutes les entrées, d'exclusion des métadonnées et de mesure des NaN.

Aucun nouveau seuil n'a été choisi en regardant les nouveaux scores et aucun modèle n'a
été réentraîné pendant cet audit. Les slides restent à huit pages ; les notes orales ont été
mises à jour pour refléter les 46 variables surveillées.
