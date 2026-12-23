# Présentation Processus Data — Oral de 10 minutes, 8 slides

Répartition possible : Fadila slides 1–4 (4 min 35), Nirina slides 5–8 (5 min 25).
À adapter à votre aisance. Les durées incluent transitions et démonstration.
Ne pas lire les slides ; répéter à deux au chronomètre.

## 1 — Sujet · 0:00–0:45 (45 s)

Bonjour, nous sommes Fadila Zaiba et Andriantsoa Nirina. Notre projet porte sur les
conditions météo associées au démarrage d'un feu de forêt aux États-Unis.
Nous voulons classer une situation selon la présence d'une ignition et regrouper les
situations météo en profils interprétables.
Pour Processus Data, nous avons repris notre travail de Fouille de données afin de le rendre
reproductible et utilisable sans notebook. Nous présentons l'application Streamlit du TP5
et la surveillance des données et modèles du TP6. Ce n'est pas un système d'alerte
opérationnel : cette limite est visible dans l'application.

## 2 — Données · 0:45–2:00 (75 s)

Le jeu Kaggle FireCastRL rassemble météo gridMET et départs de feu. Environ 9,5 millions de
lignes quotidiennes sont organisées en 126 799 blocs de 75 jours pour un même lieu. Le
jour 60 est le jour de référence. La cible indique si un feu démarre à cette date.
Nous transformons chaque bloc en une ligne : météo du jour de référence, moyennes sur les
sept et trente jours précédents, pluie cumulée et jours secs. On obtient 46 variables.
Date et coordonnées restent des métadonnées et n'entrent pas dans le classifieur.
Le nettoyage est important : 32767 est un code manquant, pas une mesure ; les températures
brutes sont en kelvins ; les séquences répétées ou incomplètes sont retirées.
Il reste 126 442 séquences. Pandera vérifie colonnes, valeurs et plages plausibles.
Enfin, la météo du jour 60 est incluse : nous ne prétendons pas prévoir le feu la veille.

## 3 — Pipeline et séparation · 2:00–3:15 (75 s)

Le pipeline suit un chemin explicite : lecture, validation, construction des séquences,
nettoyage et validation finale, puis écriture Parquet. Les fonctions sont dans le paquet
Python, pas recopiées dans l'interface.
MLflow conserve paramètres, métriques et artefacts. Nous comparons baseline, régressions
logistiques, forêt et gradient boosting. La validation choisit le modèle et le seuil ; le
test sert à l'évaluation. Les séquences d'un même mois restent du même côté pour limiter
les ressemblances. Cela ne supprime pas tous les recouvrements aux frontières : ce n'est
pas un backtest parfait.
Pour le TP6, 2024–2025 est réservé et n'a jamais servi à sélectionner le modèle.
La période antérieure s'arrête avant le 2 novembre 2023 : un embargo de 60 jours protège
les historiques de la période nouvelle. Les modèles sélectionnés sont ensuite exportés
avec leurs fiches pour fonctionner sans notre base MLflow locale.

## 4 — Classification · 3:15–4:35 (80 s)

Ces chiffres sont ceux du modèle réellement exporté, pas ceux d'une ancienne expérience.
Il s'agit d'un gradient boosting sélectionné sur la PR-AUC de validation. Le test historique
contient 26 233 séquences et 23,2 % d'ignitions.
La ROC-AUC est de 0,666 : la discrimination est meilleure que le hasard mais modérée.
La PR-AUC est de 0,362, contre environ 0,232 pour un classement aléatoire à cette prévalence.
Au seuil de 0,44945, choisi pour le F1 de validation, le rappel est de 82,1 %, mais la
précision n'est que de 29,5 %. Beaucoup d'ignitions sont retrouvées au prix de nombreux
faux positifs. Le choix du seuil devrait dépendre du coût métier des alertes.
Surtout, les non-feux ont été échantillonnés par les auteurs du jeu. Le score n'est pas
la probabilité réelle qu'un feu démarre sur le terrain. Nous le présentons comme un score
de classification, pas comme un pourcentage de danger opérationnel.

## 5 — Application · 4:35–6:15 (100 s)

Une personne qui clone le dépôt lance une commande :
`uv run streamlit run app/streamlit_app.py`. Elle n'a besoin ni du gros fichier Kaggle ni
de notre base MLflow : petits jeux, modèles et fiches sont versionnés.
Les quatre onglets donnent indicateurs, score, profils et monitoring. Le bandeau indique
les dates d'apprentissage et d'export. Le fichier étant historique fixe, nous n'affichons
pas une fausse météo du jour.

**Démonstration, 35–45 secondes maximum :** choisir une séquence dans Score d'ignition,
modifier le vent, cliquer Calculer le score, montrer le seuil et le bouton CSV exemple.
Expliquer que les prédictions en lot sont téléchargeables. Revenir aux slides.

Le scénario ne modifie que quelques entrées ; les autres restent fixes : ce n'est pas
une simulation physique. Les CSV invalides sont refusés. Aucun modèle utilisateur n'est
chargé : un joblib pourrait exécuter du code. Si la démo pose problème, rester sur la
capture et continuer sans perdre de temps.

## 6 — Profils météo · 6:15–7:35 (80 s)

Le k-means utilise dix variables météo standardisées. Les cumuls de pluie passent au
logarithme pour limiter les valeurs extrêmes. Nous comparons plusieurs nombres de groupes
avec silhouette, stabilité entre graines et taille minimale. Trois groupes sont retenus.
Sur la référence, nous les décrivons comme frais et humide, intermédiaire, chaud et sec.
La température maximale moyenne passe de 15,2 à 30,4 degrés ; la pluie sur trente jours,
de 104,6 à 8,2 millimètres.
Ces noms sont des descriptions a posteriori ; les numéros n'ont pas d'ordre naturel.
L'étiquette feu n'a pas servi à créer les groupes. La stabilité de 0,987 indique que les
initialisations retrouvent des groupes similaires. La silhouette de 0,237 reste modeste :
des profils stables ne sont pas forcément des catégories parfaitement séparées.
L'application affecte aussi une nouvelle situation à un profil à partir de ses dix variables.

## 7 — Monitoring · 7:35–8:40 (65 s)

Le TP6 surveille les tables et le comportement des modèles sur la période réservée.
Une qualité invalide, une ROC-AUC sous 0,60, une stabilité ARI sous 0,60 ou un groupe sous
2 % rendent le contrôle rouge. Ce sont des garde-fous pédagogiques, pas des seuils certifiés.
La dérive Wasserstein est suivie sur les 46 entrées du classifieur. Au-dessus de 0,1, elle est
signalée mais ne bloque pas : une différence peut venir de la saison ou de l'échantillonnage,
pas d'une panne.
Le workflow conserve les rapports pendant quatorze jours, même si le contrôle échoue.
Il faut configurer les notifications pour les deux membres : GitHub ne garantit pas
un e-mail à tout le groupe. Le fichier étant fixe, le sujet autorise l'absence de
rafraîchissement artificiel quotidien.

## 8 — Bilan · 8:40–10:00 (80 s)

Le principal piège d'interprétation apparaît dans les données nouvelles : 85,5 % de feux,
contre 23,2 % dans le test historique. Précision et PR-AUC deviennent très élevées sans
prouver une amélioration réelle. La composition du jeu a changé. Même la ROC-AUC peut
changer si les populations des positifs et négatifs ne sont plus comparables.
Nous livrons donc une démonstration reproductible : code testé, modèles reliés à leurs runs,
application autonome et contrôles capables de signaler un problème. Pas un outil prêt
à décider d'une intervention.
Pour un usage réel : validation temporelle purgée et sur lieux nouveaux, calibration sur
la vraie prévalence, météo vivante et labels officiels après les événements. La météo seule
ne couvre ni causes humaines, ni foudre, ni végétation. C'est la distinction entre résultat
de notebook et produit surveillé que nous avons travaillée. Merci, place aux questions.

## Questions probables

- **Pourquoi pas l'accuracy ?** Déséquilibre et coûts asymétriques ; regarder ROC-AUC,
  PR-AUC, précision et rappel, en donnant la prévalence.
- **Pourquoi pas une probabilité réelle ?** L'échantillonnage déforme la fréquence de base ;
  il faudrait calibrer sur une population représentative.
- **Pourquoi pas de workflow quotidien ?** Le fichier est fixe et le sujet l'autorise.
  Le monitoring s'exécute sur changement pertinent ou manuellement.
- **Pourquoi ces seuils ?** Heuristiques fixées avant l'évaluation, pas ajustées au résultat
  nouveau ; à valider avec un objectif métier et un historique d'exploitation.
- **Pourquoi ne pas réentraîner automatiquement ?** Dérive ne signifie pas perte de
  performance ; diagnostiquer et obtenir des labels fiables d'abord.
- **Le modèle a vu 2024 ?** Non : exclusion avant entraînement/sélection, embargo de 60 jours,
  tests des dates des artefacts.
- **Usage d'IA ?** Assistance au code, tests et supports documentée dans `docs/TP5_TP6.md`.
  Vous devez comprendre les choix et respecter les règles du cours.

## Avant l'oral

1. `uv sync --locked`, lancer l'application, vérifier les quatre onglets.
2. Ouvrir le PDF de secours et tester le plein écran du HTML.
3. Aucun entraînement ni téléchargement pendant la présentation.
4. Répéter à deux ; démo de 45 secondes maximum.
5. Préparer l'onglet Actions et les fiches JSON si le jury demande une preuve.
