# Présentation Processus Data — le projet entier en 10 minutes

**Périmètre :** de l'exploration initiale aux modèles, puis au pipeline et à son application.
Les TP5 et TP6 ne sont qu'une partie du projet. Les huit slides totalisent 600 secondes.
Répartition possible : Fadila slides 1–4 (5 min 20), Nirina slides 5–8 (4 min 40).
Les temps incluent les transitions ; une démonstration de 15–20 secondes maximum est
possible à la slide 7. Le reste doit pouvoir se présenter hors ligne.

## 1 — Objectifs du projet · 0:00–0:45 (45 s)

Bonjour, nous sommes Fadila Zaiba et Andriantsoa Nirina. Notre projet étudie les conditions
météo associées au démarrage d'un feu de forêt aux États-Unis. Il a deux objectifs :
classer une situation selon la présence d'une ignition et identifier des profils météo
interprétables par clustering.
Nous allons présenter l'ensemble de la démarche : données et nettoyage, exploration,
modèles classiques et deep learning, puis les résultats. Nous montrerons ensuite comment
ce travail de Fouille de données devient un projet Processus Data reproductible, avec
un pipeline, une application et un monitoring. Il s'agit d'une étude pédagogique, pas d'un
outil d'alerte opérationnel pour les secours.

## 2 — Données et exploration · 0:45–2:10 (85 s)

Nous utilisons le jeu Kaggle US Wildfire Dataset, issu du projet FireCastRL. Il rassemble
la météo gridMET et des étiquettes de départ de feu entre 2014 et 2025.
Le fichier comporte environ 9,5 millions de lignes quotidiennes : 126 799 blocs de
75 jours pour un même lieu. Le jour 60 est la date de référence, où l'ignition démarre ou non.

Avant d'apprendre, nous avons contrôlé la structure des blocs et les plages de valeurs.
Le code 32767 désigne une valeur manquante, les températures sont en kelvins, et certaines
séquences sont répétées. Après nettoyage, il reste 126 442 séquences ; les contrôles sont
ensuite formalisés avec Pandera.

L'exploration a surtout révélé un biais essentiel : la part de feux du jeu passe de
10,2 % en 2014 à 86,4 % en 2024. Ce n'est pas une multiplication de la probabilité réelle
d'incendie : la composition de l'échantillon change. Les corrélations simples avec la
météo restent modestes et l'année est liée à la cible. Nous excluons donc date et
coordonnées des variables du modèle et ne présentons jamais son score comme une
probabilité de terrain.

## 3 — Variables et évaluation · 2:10–3:30 (80 s)

Pour les modèles classiques, chaque séquence devient une ligne de 46 variables : météo du
jour de référence, moyennes sur les sept et trente jours précédents, pluie cumulée et jours
secs. Les moyennes de pluie redondantes sont retirées. La standardisation est ajustée
sur l'apprentissage, pas sur le test.

Pour le deep learning, nous gardons la chronologie : un tenseur de 61 jours et 15 variables,
du jour zéro au jour 60. Le GRU et le CNN apprennent ainsi directement sur les séquences.
Attention : le jour 60 est inclus dans les deux approches ; ce n'est pas une prévision à J−1.

Nous avons comparé des découpages stratifiés, par date puis par mois. Deux historiques
proches peuvent se ressembler fortement. La comparaison finale d'origine garde tous les
éléments d'un même mois du même côté : 27 mois, soit 29 714 séquences, restent en test.
Les hyperparamètres des modèles classiques et leur seuil sont choisis uniquement sur
l'apprentissage, avec validation croisée groupée par mois. Ce protocole limite les fuites,
mais des recouvrements restent possibles aux frontières ; une validation temporelle purgée
et géographique serait nécessaire pour un usage réel.

## 4 — Modèles classiques et deep learning · 3:30–5:20 (110 s)

Ce tableau présente les résultats de la comparaison initiale, issus des fichiers de
résultats du projet, et non les scores du modèle réentraîné pour l'application.
Nous comparons régression logistique, forêt aléatoire, gradient boosting, GRU et CNN sur
le même test de 29 714 séquences, avec 22,9 % d'ignitions.

Les modèles classiques atteignent une ROC-AUC comprise entre 0,635 et 0,653. Le gradient
boosting obtient une PR-AUC de 0,361 et un F1 de 0,418. Le GRU atteint 0,673 de ROC-AUC ;
le CNN fait le meilleur score enregistré ici, avec 0,684 de ROC-AUC, 0,415 de PR-AUC et
0,435 de F1. L'exploitation de la chronologie semble donc utile dans cette expérience.
Nous ne revendiquons pas une supériorité statistiquement démontrée : aucun intervalle de
confiance n'est présenté.

Le modèle qui répond toujours « ignition » aurait déjà un F1 de 0,373. Les gains sont réels
sur ce test mais restent modestes. Un autre angle est le classement : parmi les 5 % de
séquences que le gradient boosting juge les plus à risque, 47 % ont une ignition, contre
22,9 % dans l'ensemble du test. Cela montre un enrichissement, pas une garantie d'alerte.

La version applicative reste un gradient boosting tabulaire, exporté avec son prétraitement.
Son protocole a été refait pour réserver 2024–2025 au monitoring : ses métriques ne doivent
pas être ajoutées à ce tableau comme si elles provenaient du même test. Le CNN du notebook
n'est pas servi par l'application actuelle.

## 5 — Clustering et interprétabilité · 5:20–6:40 (80 s)

Le k-means complète la classification. Il utilise dix variables météo, standardisées,
avec un logarithme pour les cumuls de pluie. La cible n'intervient jamais dans la formation
des groupes ; nous l'utilisons seulement ensuite pour les décrire.

La segmentation initiale retient trois profils : frais et humide, intermédiaire, chaud et
sec. La température maximale moyenne passe d'environ 15 à 30 degrés et la pluie sur
trente jours de 104 à 8 millimètres. La part d'ignitions du jeu est de 15 %, 31,1 % et
33,6 % respectivement. Ce sont des associations descriptives, pas des probabilités
opérationnelles ni une preuve de causalité. Les groupes ne sont pas uniquement des saisons,
même si leurs proportions saisonnières diffèrent.

Nous avons aussi utilisé SHAP sur le gradient boosting, sur 3 000 séquences de test. Les
cumuls de pluie sur sept et trente jours arrivent en tête des importances moyennes.
L'effet du rayonnement nous a conduits à refaire des comparaisons à saison égale : un
signal prédictif peut refléter la structure du jeu plutôt qu'une relation physique simple.
SHAP explique le modèle, pas les causes d'un incendie.

## 6 — Pipeline et Processus Data · 6:40–8:00 (80 s)

La seconde partie du projet structure cette analyse pour qu'elle puisse être relancée.
Les réglages sont dans config.toml et les dépendances dans un environnement verrouillé.
Le paquet feux contient les fonctions réutilisables ; le notebook garde l'exploration.

Le pipeline lit le CSV par morceaux, valide les données brutes, construit les séquences,
nettoie puis valide la table finale avant de l'écrire en Parquet. Une entrée invalide
interrompt le traitement ; relancer une même source reconstruit le même résultat.
Les tests et le pipeline sur l'échantillon sont exécutés dans GitHub Actions à chaque push.
Il ne faut pas confondre cette automatisation avec une collecte de météo vivante.

MLflow suit les paramètres, les métriques et les modèles choisis. Les modèles et leurs
fiches sont ensuite exportés dans Git pour que l'interface n'ait pas besoin de notre base
locale. Pour cette version livrée, 2024–2025 est réservé au monitoring et un embargo de
60 jours sépare l'apprentissage de cette période. Nous distinguons donc l'expérience
scientifique initiale de la version applicative traçable.

## 7 — Application et monitoring · 8:00–9:10 (70 s)

Les TP5 et TP6 terminent le projet, ils ne le résument pas. Streamlit présente quatre
onglets : indicateurs, score d'ignition, profils météo et monitoring. Il permet une
prédiction par formulaire ou par CSV téléchargeable, avec les dates et la fiche du modèle.

[Option : montrer un calcul dans l'application, 15–20 secondes maximum. Sinon rester
sur la capture : tout le reste de la présentation est compréhensible hors ligne.]

Le monitoring vérifie qualité, dérive des 46 entrées et performances sur la période
réservée. Une ROC-AUC inférieure à 0,60, une stabilité ARI sous 0,60 ou un groupe sous
2 % rendent le contrôle rouge ; ce sont des garde-fous pédagogiques, pas des seuils métier.
Une dérive seule ne bloque pas : elle appelle une analyse. Les rapports restent conservés
même en cas d'échec. Le fichier étant historique fixe, nous affichons les dates des modèles
sans simuler une fraîcheur météo du jour. Il faudrait une vraie source et des labels
récents pour surveiller une exploitation réelle.

## 8 — Bilan et limites · 9:10–10:00 (50 s)

Nous avons relié une analyse exploratoire, une comparaison de modèles classiques et
séquentiels, une segmentation interprétable, puis un pipeline testé et une application
surveillée. Le CNN est le meilleur modèle de la comparaison initiale, mais ses scores
restent modérés et le modèle servi est un gradient boosting d'une autre expérience.

Les limites restent importantes : échantillonnage des non-feux, effets de saison et de
lieu, historiques qui peuvent se recouvrir, et météo du jour de référence déjà connue.
La météo seule ne couvre ni les causes humaines, ni la foudre ou la végétation.
Avant une utilisation terrain, il faudrait une validation purgée sur des lieux nouveaux,
une calibration sur la prévalence réelle et des données opérationnelles étiquetées.
Le résultat est donc un projet complet et reproductible, pas un outil prêt à décider
une intervention. Merci, nous sommes prêts pour vos questions.

## Questions probables

- **Pourquoi deux séries de scores ?** Le tableau ML/CNN/GRU vient du test initial de
  29 714 séquences ; le modèle servi utilise un autre test de 26 233 séquences et une
  période réservée au monitoring. Ces deux expériences ne sont pas directement comparables.
- **Pourquoi ne pas servir le CNN ?** Il existe dans le notebook et ses résultats sont
  conservés. Le parcours de mise à disposition actuel utilise le pipeline tabulaire GB ;
  exporter et tester le CNN demanderait aussi de servir son tenseur et son prétraitement.
- **Pourquoi pas l'accuracy ?** Le déséquilibre et les coûts asymétriques la rendent
  insuffisante ; regarder ROC-AUC, PR-AUC, précision et rappel, avec la prévalence.
- **Pourquoi pas une vraie probabilité ?** Les non-feux sont échantillonnés : la fréquence
  de base ne représente pas une population terrain ; une calibration spécifique serait nécessaire.
- **SHAP prouve-t-il une cause ?** Non : il explique les contributions au score du modèle.
- **Pourquoi trois clusters ?** Le projet impose au moins trois profils pour dépasser
  l'opposition sec/humide, puis regarde silhouette, stabilité et tailles ; c'est un choix
  d'interprétation, pas la preuve de trois catégories naturelles.
- **Pourquoi pas de rafraîchissement quotidien ?** Le fichier d'apprentissage est fixe.
  Les dates des modèles sont affichées ; les workflows vérifient les changements pertinents.
- **Et la ROC-AUC de 0,815 du monitoring ?** Elle concerne la période réservée 2024–2025,
  avec 85,5 % de feux, pas le test initial. Sa composition diffère ; on ne conclut pas à
  une amélioration réelle. Précision et PR-AUC dépendent aussi directement de la prévalence.
- **Usage d'IA ?** Assistance au code, aux tests et aux supports, documentée dans le projet.
  L'équipe doit comprendre les choix et respecter les règles du cours.

## Sources et répétition

Le manifeste `projet_complet.json` relie les chiffres aux CSV `modeles/` et aux sorties du
notebook. Ne pas mélanger ces données avec les fiches `models/` de l'application.
Répéter à deux, chronomètre en main ; garder le PDF de secours et éviter tout entraînement
ou téléchargement pendant l'oral. La note dépend aussi de votre compréhension et de l'échange.
