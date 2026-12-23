"""Exporte les modèles enregistrés et les données de démonstration, sans réentraîner."""

import json
from datetime import UTC, datetime
from pathlib import Path

import joblib
import mlflow
import pandas as pd
import sklearn
from sklearn.model_selection import GroupShuffleSplit

from feux.config import RACINE, charger_config
from feux.decoupage import decouper_par_mois
from feux.train import (
    DEBUT_NOUVEAU,
    FIN_APPRENTISSAGE,
    NOM_CLASSIFIEUR,
    NOM_CLUSTERING,
    TRACKING_URI,
    charger_sequences,
)

MODELS = RACINE / "models"


def exporter(nom: str, dossier: Path = MODELS) -> Path:
    client = mlflow.MlflowClient()
    versions = client.search_model_versions(f"name='{nom}'")
    if not versions:
        raise ValueError(f"Aucune version enregistrée de {nom} : lancer feux.train")
    version = max(versions, key=lambda v: int(v.version))
    run = client.get_run(version.run_id)
    modele = mlflow.sklearn.load_model(f"models:/{nom}/{version.version}")
    dossier.mkdir(parents=True, exist_ok=True)
    chemin = dossier / f"{nom}.joblib"
    joblib.dump(modele, chemin, compress=3)
    carte = {
        "nom": nom,
        "version": int(version.version),
        "run_id": version.run_id,
        "exporte_le": datetime.now(UTC).isoformat(),
        "sklearn": sklearn.__version__,
        "params": dict(run.data.params),
        "metrics": dict(run.data.metrics),
        "limites": "Score sur un jeu échantillonné, pas une probabilité réelle de feu. "
        "Météo du jour de référence incluse : pas une prévision à J-1.",
    }
    (dossier / f"{nom}.json").write_text(json.dumps(carte, indent=2), encoding="utf-8")
    return chemin


def exporter_donnees(df: pd.DataFrame, dossier: Path = MODELS) -> None:
    config = charger_config()
    historique = df[df.date_ref < FIN_APPRENTISSAGE]
    train, test = decouper_par_mois(historique, config.part_test, config.graine)
    split = GroupShuffleSplit(
        n_splits=1, test_size=config.part_validation, random_state=config.graine
    )
    app, _ = next(split.split(train, groups=train.date_ref.str[:7]))
    reference = train.iloc[app]
    nouveau = df[df.date_ref >= DEBUT_NOUVEAU]
    dossier.mkdir(parents=True, exist_ok=True)
    for nom, table, maximum in [
        ("reference", reference, 5000),
        ("nouveau", nouveau, 100000),
        ("demo", test, 1500),
    ]:
        if table.empty:
            raise ValueError(f"Période {nom} vide, utiliser le fichier complet")
        table.sample(min(maximum, len(table)), random_state=config.graine).sort_values(
            "date_ref"
        ).to_parquet(dossier / f"{nom}.parquet", index=False)


def charger_modele(nom: str, dossier: Path = MODELS):
    # Uniquement les modèles créés par ce projet ; jamais un fichier téléversé.
    return (
        joblib.load(dossier / f"{nom}.joblib"),
        json.loads((dossier / f"{nom}.json").read_text(encoding="utf-8")),
    )


def main():
    mlflow.set_tracking_uri(TRACKING_URI)
    for nom in (NOM_CLASSIFIEUR, NOM_CLUSTERING):
        exporter(nom)
    exporter_donnees(charger_sequences())


if __name__ == "__main__":
    main()
