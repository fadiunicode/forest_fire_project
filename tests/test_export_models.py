import json
from pathlib import Path

import pandas as pd

from feux.export_models import charger_modele
from feux.train import FIN_APPRENTISSAGE, NOM_CLASSIFIEUR, NOM_CLUSTERING

ROOT = Path(__file__).resolve().parents[1]


def test_artefacts_autonomes_et_periode_reservee():
    reference = pd.read_parquet(ROOT / "models/reference.parquet")
    nouveau = pd.read_parquet(ROOT / "models/nouveau.parquet")
    assert reference.date_ref.max() < FIN_APPRENTISSAGE
    assert nouveau.date_ref.min() >= "2024-01-01"
    assert (
        pd.Timestamp(nouveau.date_ref.min()) - pd.Timestamp(reference.date_ref.max())
    ).days >= 60
    for nom in (NOM_CLASSIFIEUR, NOM_CLUSTERING):
        modele, carte = charger_modele(nom)
        assert carte["run_id"]
        assert carte["params"]["fin_train"] < FIN_APPRENTISSAGE
        assert hasattr(modele, "predict")
    assert not json.loads((ROOT / "reports/monitoring.json").read_text()).get("erreur_calcul")
