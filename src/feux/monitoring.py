"""TP6 : qualité, dérive et performance sur une période réservée d'un fichier fixe."""

import argparse
import json
import logging
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset, DataSummaryPreset
from sklearn.base import clone
from sklearn.metrics import (
    adjusted_rand_score,
    average_precision_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from feux.config import RACINE
from feux.export_models import MODELS, charger_modele
from feux.produits import affecter, predire
from feux.train import NOM_CLASSIFIEUR, NOM_CLUSTERING, VARIABLES_KMEANS, preparer_kmeans
from feux.validate import valider_sequences

ROC_MIN = 0.60
ARI_MIN = 0.60
PART_MIN = 0.02
DRIFT_THRESHOLD = 0.1
REPORTS = RACINE / "reports"


def qualite(df: pd.DataFrame) -> dict:
    details = {
        "taux_manquants": {c: float(df[c].isna().mean()) if len(df) else 1.0 for c in df.columns},
    }
    try:
        valider_sequences(df)
        return {"ok": not df.empty, "lignes": len(df), "erreur": None, **details}
    except Exception as exc:
        return {"ok": False, "lignes": len(df), "erreur": str(exc)[:1000], **details}


def variables_surveillees(classifieur) -> list[str]:
    """Toutes les entrées réellement servies, plus celles du clustering, sans métadonnées."""
    return list(dict.fromkeys([*classifieur.feature_names_in_, *VARIABLES_KMEANS]))


def derive(reference, nouveau, chemin: Path, variables: list[str]):
    rapport = Report(
        [
            DataDriftPreset(columns=variables, method="wasserstein", threshold=DRIFT_THRESHOLD),
            DataSummaryPreset(),
        ]
    )
    snapshot = rapport.run(nouveau[variables], reference[variables])
    snapshot.save_html(str(chemin))
    resultat = {}
    for mesure in snapshot.dict()["metrics"]:
        config = mesure.get("config", {})
        if str(config.get("type", "")).endswith("ValueDrift"):
            score = float(mesure["value"])
            resultat[config["column"]] = {
                "score": score,
                "seuil": DRIFT_THRESHOLD,
                "derive": score > DRIFT_THRESHOLD,
            }
    return resultat


def performance(df, modele, seuil):
    resultat = predire(df, modele, seuil)
    if df.ignition.nunique() != 2:
        raise ValueError("Deux classes nécessaires pour mesurer la ROC-AUC")
    return {
        "roc_auc": float(roc_auc_score(df.ignition, resultat.score_ignition)),
        "pr_auc": float(average_precision_score(df.ignition, resultat.score_ignition)),
        "precision": float(precision_score(df.ignition, resultat.decision, zero_division=0)),
        "rappel": float(recall_score(df.ignition, resultat.decision, zero_division=0)),
    }


def parts(df, modele):
    groupes = affecter(df, modele)
    k = modele.named_steps["kmeans"].n_clusters
    return {str(i): float((groupes == i).mean()) for i in range(k)}


def failed_checks(resume):
    erreurs = []
    for nom, resultat in resume["qualite"].items():
        if not resultat["ok"]:
            erreurs.append(f"Qualité {nom} invalide : {resultat['erreur']}")
    if resume.get("erreur_calcul"):
        erreurs.append(resume["erreur_calcul"])
    if "classification" in resume and resume["classification"]["roc_auc"] < ROC_MIN:
        erreurs.append(f"ROC-AUC inférieure à {ROC_MIN}")
    if "clustering" in resume:
        cluster = resume["clustering"]
        if cluster["stabilite_ari"] < ARI_MIN:
            erreurs.append(f"Stabilité ARI inférieure à {ARI_MIN}")
        if min(cluster["parts_nouveau"].values()) < PART_MIN:
            erreurs.append(f"Un groupe représente moins de {PART_MIN:.0%} des séquences")
    return erreurs


def run(dossier: Path = MODELS, rapports: Path = REPORTS, now=None):
    rapports.mkdir(parents=True, exist_ok=True)
    resume = {
        "genere_le": (now or datetime.now(UTC)).isoformat(),
        "mode": "Fichier fixe : période >= 2024 réservée, jamais vue à l'entraînement.",
        "seuils": {
            "roc_auc_min": ROC_MIN,
            "ari_min": ARI_MIN,
            "part_min": PART_MIN,
            "wasserstein": DRIFT_THRESHOLD,
        },
    }
    try:
        reference, nouveau = [
            pd.read_parquet(dossier / f"{n}.parquet") for n in ("reference", "nouveau")
        ]
        resume["qualite"] = {"reference": qualite(reference), "nouveau": qualite(nouveau)}
        resume["periodes"] = {
            n: [str(t.date_ref.min()), str(t.date_ref.max())]
            for n, t in [("reference", reference), ("nouveau", nouveau)]
        }
        if not all(q["ok"] for q in resume["qualite"].values()):
            raise ValueError("Qualité invalide : métriques non calculées")
        classifieur, carte = charger_modele(NOM_CLASSIFIEUR, dossier)
        clustering, carte_cluster = charger_modele(NOM_CLUSTERING, dossier)
        resume["modeles"] = {"classification": carte, "clustering": carte_cluster}
        resume["variables_surveillees"] = variables_surveillees(classifieur)
        resume["derive"] = derive(
            reference, nouveau, rapports / "monitoring.html", resume["variables_surveillees"]
        )
        resume["classification"] = performance(
            nouveau, classifieur, float(carte["params"]["seuil"])
        )
        groupes = affecter(nouveau, clustering)
        reentraine = clone(clustering).fit_predict(preparer_kmeans(nouveau))
        distances = clustering.transform(preparer_kmeans(nouveau)).min(axis=1)
        resume["clustering"] = {
            "parts_reference": parts(reference, clustering),
            "parts_nouveau": parts(nouveau, clustering),
            "stabilite_ari": float(adjusted_rand_score(groupes, reentraine)),
            "distance_centre_mediane": float(np.median(distances)),
        }
    except Exception as exc:
        resume.setdefault("qualite", {})
        resume["erreur_calcul"] = f"Monitoring impossible : {type(exc).__name__}: {exc}"
    resume["alertes"] = failed_checks(resume)
    (rapports / "monitoring.json").write_text(
        json.dumps(resume, indent=2, allow_nan=False), encoding="utf-8"
    )
    return resume


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    resume = run()
    for nom in ("qualite", "periodes", "classification", "clustering"):
        logging.info("%s: %s", nom, resume.get(nom))
    for variable, resultat in resume.get("derive", {}).items():
        logging.info("derive %s: %s", variable, resultat)
    for alerte in resume["alertes"]:
        logging.error("CHECK FAILED: %s", alerte)
    if args.check and resume["alertes"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
