# Vérifications — 23 décembre 2026

- `uv sync --locked` : environnement reconstruit.
- `uv run ruff check` et `uv run ruff format --check` : conformes.
- `uv run pytest -q` : **37 tests réussis** dans le dossier de travail, puis dans un
  clone propre local des commits TP5/TP6, sans `mlflow.db`, fichier Kaggle ou environnement copié.
- Tests Streamlit : quatre onglets, formulaire de classification, sélection d'années vide.
- Tests des entrées : colonnes absentes, kelvins, NaN, infinis, sentinel 32767.
- Tests TP6 : qualité invalide, doublons, métriques sous seuil, dérive seule non bloquante,
  rapport écrit en échec, code de sortie 1 du CLI en présence d'une alerte.
- Tests des exports : modèles rechargeables, run et dates, période nouvelle réservée.
- `uv run python -m feux.monitoring --check` : conforme sur les artefacts versionnés.
- Application ouverte dans Chrome automatisé : navigation des quatre onglets, calcul d'un
  score et captures réelles. Redémarrage après modification des modules Python pour vider
  les anciennes ressources en mémoire.
- Présentation PDF : **8 pages 16:9**, rendues et examinées ; HTML navigable hors ligne.

Les tests émettent des avertissements de dépréciation de dépendances, notamment Pandas/NumPy
sur les dates des données synthétiques ; ils ne sont pas des erreurs de test.
La copie propre locale utilise les mêmes versions verrouillées sur macOS. GitHub Actions
exécute les contrôles sur Linux ; l'onglet Actions reste la source de vérité pour son état.

Aucun test ne prouve une validité opérationnelle sur de vrais futurs incendies.

## Complément : audit de la référence énergie

Après lecture des arbres aux commits énergie `9a3391e` et `52043af` et nouvelle comparaison
aux sujets : monitoring étendu à 46 entrées et proportion de NaN par colonne ; **39 tests
réussis**, Ruff conforme, `monitoring --check` sans alerte bloquante. Les modèles et seuils
n'ont pas changé. Voir `AUDIT_SUJET_TP5_TP6.md` pour la correspondance détaillée.

## Présentation du projet complet — 28 décembre 2026

La nouvelle présentation de huit slides couvre l'exploration, les variables, le protocole,
les cinq modèles (dont GRU/CNN), le k-means et SHAP, puis le pipeline, MLflow, l'application
et le monitoring. Le plan totalise 600 secondes. Les résultats initiaux et ceux du modèle
servi sont distingués ; aucun modèle n'a été réentraîné pour refaire les slides.
Le manifeste est comparé aux CSV d'origine et le tableau natif du PowerPoint au manifeste.
Les textes et tableaux restent éditables et les huit slides ont leurs notes orateur.
Les deux formats remplacent les copies de Téléchargements après archivage des précédentes.
