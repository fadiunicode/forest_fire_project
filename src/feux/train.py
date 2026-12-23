"""entraînement des modèles avec suivi dans MLflow

python -m feux.train classification     ignition oui/non (8 runs dont la baseline)
python -m feux.train clustering         k-means sur les profils climatiques (k de 2 à 8)

pour voir les runs : mlflow ui --backend-store-uri sqlite:///mlflow.db
"""

import argparse
import logging
from itertools import combinations

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from sklearn.cluster import KMeans
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    adjusted_rand_score,
    average_precision_score,
    davies_bouldin_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from feux.config import RACINE, charger_config
from feux.decoupage import decouper_par_mois, liste_variables, meilleur_seuil

logger = logging.getLogger("feux")

TRACKING_URI = f"sqlite:///{(RACINE / 'mlflow.db').as_posix()}"
DEBUT_NOUVEAU = "2024-01-01"
FIN_APPRENTISSAGE = "2023-11-02"  # embargo de 60 jours avant les données nouvelles
NOM_CLASSIFIEUR = "ignition-classifieur"
NOM_CLUSTERING = "profils-climatiques"
# MLflow refuse de recharger les types d'objets qu'il ne connaît pas
# les arbres de la forêt et du gradient boosting en font partie, on les a créés nous-mêmes
TYPES_SURS = [
    "sklearn.tree._tree.Tree",
    "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
    "sklearn.ensemble._hist_gradient_boosting.binning._BinMapper",
]

# les modèles du projet : nom -> (classe, liste de réglages à essayer)
# les meilleurs réglages de la forêt et du gradient boosting viennent de notre optimisation
# (validation croisée groupée par mois, voir le rapport)
GRILLE = {
    "baseline": (DummyClassifier, [{"strategy": "prior"}]),
    "regression_logistique": (
        LogisticRegression,
        [{"C": c, "max_iter": 3000, "class_weight": "balanced"} for c in [0.01, 0.1, 1]],
    ),
    "foret_aleatoire": (
        RandomForestClassifier,
        [
            {
                "n_estimators": 150,
                "max_samples": 0.5,
                "max_features": "sqrt",
                "min_samples_leaf": 20,
                "max_depth": 25,
                "class_weight": "balanced",
                "n_jobs": -1,
                "random_state": 42,
            },
        ],
    ),
    "gradient_boosting": (
        HistGradientBoostingClassifier,
        [
            {"class_weight": "balanced", "random_state": 42},
            {
                "learning_rate": 0.024,
                "max_iter": 800,
                "max_leaf_nodes": 15,
                "min_samples_leaf": 200,
                "l2_regularization": 1.6,
                "class_weight": "balanced",
                "random_state": 42,
            },
            {
                "learning_rate": 0.05,
                "max_iter": 400,
                "max_leaf_nodes": 31,
                "min_samples_leaf": 100,
                "l2_regularization": 1.0,
                "class_weight": "balanced",
                "random_state": 42,
            },
        ],
    ),
}

# k-means : 10 variables faciles à interpréter, sans la cible
# on évite les moyennes sur 30 jours du rayonnement qui codent surtout la saison
VARIABLES_KMEANS = [
    "pr_cumul7j",
    "pr_cumul30j",
    "jours_secs_30j",
    "tmmx",
    "rmin",
    "vpd",
    "vs",
    "fm100",
    "fm1000",
    "erc",
]
GRAINES_STABILITE = [0, 1, 2, 3, 4]
TAILLE_ECHANTILLON = 10000  # la silhouette coûte cher, on la calcule sur 10 000 séquences


def charger_sequences() -> pd.DataFrame:
    chemin = charger_config().sequences
    if not chemin.exists():
        raise FileNotFoundError(f"{chemin} introuvable, lancer d'abord python -m feux.pipeline")
    return pd.read_parquet(chemin)


def taux_top(y_vrai, proba, part: float) -> float:
    """taux d'ignition parmi les séquences jugées les plus à risque (les part % du haut)"""
    ordre = np.argsort(-proba)
    top = ordre[: max(1, int(len(ordre) * part))]
    return float(np.asarray(y_vrai)[top].mean())


def lancer_classification(df: pd.DataFrame, experience: str = "ignition") -> pd.DataFrame:
    config = charger_config()
    variables = liste_variables(df)
    train, test = decouper_par_mois(df, config.part_test, config.graine)

    # 10 % des mois du train servent de validation : choix du seuil et choix du meilleur modèle
    # le test n'est utilisé que pour le score final
    mois = train["date_ref"].str[:7]
    decoupe = GroupShuffleSplit(
        n_splits=1, test_size=config.part_validation, random_state=config.graine
    )
    idx_app, idx_val = next(decoupe.split(train, groups=mois))
    app, val = train.iloc[idx_app], train.iloc[idx_val]

    mlflow.set_experiment(experience)
    resultats = []
    for nom, (classe, liste_reglages) in GRILLE.items():
        for reglages in liste_reglages:
            with mlflow.start_run(run_name=nom) as run:
                # la standardisation et le modèle voyagent ensemble dans le même Pipeline
                modele = Pipeline(
                    [("standardisation", StandardScaler()), ("modele", classe(**reglages))]
                )
                modele.fit(app[variables], app["ignition"])

                proba_val = modele.predict_proba(val[variables])[:, 1]
                seuil = meilleur_seuil(val["ignition"], proba_val)
                proba = modele.predict_proba(test[variables])[:, 1]
                pred = (proba >= seuil).astype(int)

                scores = {
                    "pr_auc_validation": average_precision_score(val["ignition"], proba_val),
                    "roc_auc": roc_auc_score(test["ignition"], proba),
                    "pr_auc": average_precision_score(test["ignition"], proba),
                    "precision": precision_score(test["ignition"], pred, zero_division=0),
                    "rappel": recall_score(test["ignition"], pred, zero_division=0),
                    "f1": f1_score(test["ignition"], pred, zero_division=0),
                    "taux_top10": taux_top(test["ignition"], proba, 0.10),
                }
                mlflow.log_params({"modele": nom, **reglages})
                mlflow.log_params(
                    {
                        "seuil": seuil,
                        "variables": ",".join(variables),
                        "debut_train": app["date_ref"].min(),
                        "fin_train": app["date_ref"].max(),
                        "debut_test": test["date_ref"].min(),
                        "fin_test": test["date_ref"].max(),
                        "debut_nouveau": DEBUT_NOUVEAU,
                        "nb_variables": len(variables),
                        "sequences_train": len(app),
                        "sequences_test": len(test),
                        "mois_test": test["date_ref"].str[:7].nunique(),
                        "taux_ignition_test": round(test["ignition"].mean(), 3),
                    }
                )
                mlflow.log_metrics(scores)

                figure = ConfusionMatrixDisplay.from_predictions(
                    test["ignition"], pred, display_labels=["pas de feu", "ignition"]
                ).figure_
                mlflow.log_figure(figure, "matrice_confusion.png")
                plt.close(figure)

                mlflow.sklearn.log_model(
                    modele,
                    name="model",
                    signature=infer_signature(app[variables].head(100), pred[:100]),
                    input_example=app[variables].head(3),
                    skops_trusted_types=TYPES_SURS,
                )
                resultats.append({"run_id": run.info.run_id, "modele": nom, **scores})
                logger.info(
                    "%s : PR-AUC val %.3f | test ROC-AUC %.3f PR-AUC %.3f F1 %.3f",
                    nom,
                    scores["pr_auc_validation"],
                    scores["roc_auc"],
                    scores["pr_auc"],
                    scores["f1"],
                )
    return pd.DataFrame(resultats)


def preparer_kmeans(df: pd.DataFrame) -> pd.DataFrame:
    """les 10 variables du k-means, pluie passée au log"""
    donnees = df[VARIABLES_KMEANS].copy()
    if donnees.isna().any().any():
        raise ValueError("valeur manquante dans les variables du k-means")
    # la pluie a quelques valeurs très grandes, log1p = log(1 + x) marche aussi quand x = 0
    donnees["pr_cumul7j"] = np.log1p(donnees["pr_cumul7j"])
    donnees["pr_cumul30j"] = np.log1p(donnees["pr_cumul30j"])
    return donnees


def modele_kmeans(k: int, graine: int) -> Pipeline:
    # k-means calcule des distances : les variables doivent être à la même échelle
    return Pipeline(
        [
            ("standardisation", StandardScaler()),
            ("kmeans", KMeans(n_clusters=k, n_init=10, random_state=graine)),
        ]
    )


def stabilite(donnees: pd.DataFrame, k: int) -> float:
    """accord moyen (indice de Rand ajusté) entre des k-means lancés avec des graines différentes

    1 = on retrouve exactement les mêmes groupes, bien en dessous de 1 = groupes fragiles
    """
    etiquettes = [modele_kmeans(k, g).fit_predict(donnees) for g in GRAINES_STABILITE]
    return float(np.mean([adjusted_rand_score(a, b) for a, b in combinations(etiquettes, 2)]))


def lancer_clustering(df: pd.DataFrame, experience: str = "profils-climatiques") -> pd.DataFrame:
    config = charger_config()
    donnees = preparer_kmeans(df)
    rng = np.random.default_rng(config.graine)
    echantillon = rng.choice(len(donnees), min(TAILLE_ECHANTILLON, len(donnees)), replace=False)

    mlflow.set_experiment(experience)
    resultats = []
    for k in range(config.k_min, config.k_max + 1):
        with mlflow.start_run(run_name=f"kmeans_k{k}") as run:
            modele = modele_kmeans(k, config.graine)
            groupes = modele.fit_predict(donnees)
            X = modele.named_steps["standardisation"].transform(donnees)
            tailles = np.bincount(groupes, minlength=k)
            scores = {
                "silhouette": silhouette_score(X[echantillon], groupes[echantillon]),
                "davies_bouldin": davies_bouldin_score(X[echantillon], groupes[echantillon]),
                "stabilite_ari": stabilite(donnees.iloc[echantillon], k),
                "plus_petit_groupe": int(tailles.min()),
            }
            mlflow.log_params(
                {
                    "modele": "kmeans",
                    "k": k,
                    "sequences": len(donnees),
                    "periode": f"{df['date_ref'].min()} au {df['date_ref'].max()}",
                    "debut_train": df["date_ref"].min(),
                    "fin_train": df["date_ref"].max(),
                    "debut_nouveau": DEBUT_NOUVEAU,
                }
            )
            mlflow.log_metrics(scores)

            # profil de chaque groupe dans les unités d'origine, la cible sert seulement à décrire
            profils = df.groupby(groupes)[VARIABLES_KMEANS].mean().round(2)
            profils["taille"] = tailles
            profils["taux_ignition"] = df.groupby(groupes)["ignition"].mean().round(3)
            mlflow.log_text(profils.to_csv(), "profils_groupes.csv")

            mlflow.sklearn.log_model(
                modele,
                name="model",
                signature=infer_signature(donnees.head(100), groupes[:100]),
                input_example=donnees.head(3),
            )
            resultats.append({"run_id": run.info.run_id, "k": k, **scores})
            logger.info(
                "k=%d silhouette %.3f davies-bouldin %.3f stabilité %.3f plus petit %d",
                k,
                scores["silhouette"],
                scores["davies_bouldin"],
                scores["stabilite_ari"],
                tailles.min(),
            )
    return pd.DataFrame(resultats)


def choisir_k(
    resultats: pd.DataFrame,
    stabilite_min: float = 0.9,
    part_min: float = 0.02,
    nb_sequences: int | None = None,
):
    """notre règle : k >= 3 (avec k = 2 on a juste "sec" contre "humide"), des groupes stables
    et pas de groupe minuscule, puis la meilleure silhouette parmi ceux qui restent"""
    taille_min = part_min * nb_sequences if nb_sequences else 0
    possibles = resultats[
        (resultats["k"] >= 3)
        & (resultats["stabilite_ari"] >= stabilite_min)
        & (resultats["plus_petit_groupe"] >= taille_min)
    ]
    if possibles.empty:
        possibles = resultats
    return possibles.sort_values("silhouette", ascending=False).iloc[0]


def enregistrer(run_id: str, nom: str) -> int:
    version = mlflow.register_model(f"runs:/{run_id}/model", nom)
    return int(version.version)


def main() -> None:
    parser = argparse.ArgumentParser(description="Entraîne et suit les modèles dans MLflow.")
    parser.add_argument("tache", choices=["classification", "clustering"])
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    mlflow.set_tracking_uri(TRACKING_URI)
    df = charger_sequences()
    df = df[df["date_ref"] < FIN_APPRENTISSAGE].copy()
    logger.info(
        "Apprentissage avant %s ; période nouvelle dès %s exclue", FIN_APPRENTISSAGE, DEBUT_NOUVEAU
    )

    if args.tache == "classification":
        resultats = lancer_classification(df)
        # on choisit sur la validation, pas sur le test
        meilleur = resultats.sort_values("pr_auc_validation", ascending=False).iloc[0]
        version = enregistrer(meilleur["run_id"], NOM_CLASSIFIEUR)
        logger.info(
            "enregistré %s version %d : %s (PR-AUC validation %.3f, test %.3f)",
            NOM_CLASSIFIEUR,
            version,
            meilleur["modele"],
            meilleur["pr_auc_validation"],
            meilleur["pr_auc"],
        )
    else:
        resultats = lancer_clustering(df)
        meilleur = choisir_k(resultats, nb_sequences=len(df))
        version = enregistrer(meilleur["run_id"], NOM_CLUSTERING)
        logger.info(
            "enregistré %s version %d : k=%d (silhouette %.3f, stabilité %.3f)",
            NOM_CLUSTERING,
            version,
            meilleur["k"],
            meilleur["silhouette"],
            meilleur["stabilite_ari"],
        )


if __name__ == "__main__":
    main()
