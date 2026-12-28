# Présentation Processus Data — projet complet en 10 minutes

Le support présente **tout le projet**, de la Fouille de données à sa mise à disposition.
Il ne se limite pas aux TP5 et TP6.

| Slide | Sujet | Durée |
| --- | --- | --- |
| 1 | Problématique et objectifs | 45 s |
| 2 | Données, nettoyage et exploration des biais | 85 s |
| 3 | Variables et protocole d'évaluation | 80 s |
| 4 | Comparaison régression, forêt, GB, GRU et CNN | 110 s |
| 5 | K-means et interprétation SHAP | 80 s |
| 6 | Pipeline, tests, automatisation et MLflow — TP0 à TP4 | 80 s |
| 7 | Application et monitoring — TP5 et TP6 | 70 s |
| 8 | Bilan, limites et perspectives | 50 s |
| **Total** | | **600 s** |

## Fichiers à utiliser

- **Presentation_Processus_Data.pptx** : PowerPoint modifiable, avec textes et tableaux natifs,
  capture réelle de l'application et notes orateur intégrées aux huit slides.
- **Presentation_Processus_Data.pdf** : version de secours 16:9 pour la projection.
- **Presentation_Processus_Data.html** : alternative navigable hors ligne, avec `assets/`
  à côté ; flèches pour naviguer, F pour le plein écran.
- **NOTES_ORAL_10_MIN.md** : texte complet chronométré, répartition possible du binôme et
  questions probables. Les notes longues sont aussi intégrées au PowerPoint.
- **projet_complet.json** : plan, chiffres et provenance des résultats utilisés.

## Deux expériences à ne pas confondre

La slide 4 compare les résultats **initiaux** de Fouille de données : test de 29 714 séquences,
27 mois, 22,9 % d'ignitions, avec les fichiers CSV de `modeles/`.
La version servie dans l'application est un autre entraînement de gradient boosting,
avec un test de 26 233 séquences et 2024–2025 réservé pour le monitoring. Ses fiches se
trouvent dans `models/`. Le CNN du notebook n'est pas le modèle servi par l'application.
Les profils et les valeurs SHAP de la slide 5 proviennent de l'étude initiale du notebook.

Les versions à jour du PowerPoint, du PDF et du texte d'oral sont déposées directement dans
Téléchargements. Les anciennes copies locales sont conservées dans
`Téléchargements/Archives_Presentation_Processus_Data/` avant remplacement.
