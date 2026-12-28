"""La présentation complète ne mélange pas les protocoles et reste sourcée."""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "presentation/projet_complet.json"


def test_plan_couvre_le_projet_complet_en_dix_minutes():
    data = json.loads(MANIFEST.read_text())
    assert len(data["slides"]) == 8
    assert sum(s["duree_secondes"] for s in data["slides"]) == data["duree_secondes"] == 600
    themes = {t for s in data["slides"] for t in s["themes"]}
    assert {"exploration", "classification", "CNN", "GRU", "SHAP", "k-means"} <= themes
    assert {f"TP{i}" for i in range(7)} <= themes


def test_resultats_initiaux_correspondent_aux_csv_et_pas_au_modele_servi():
    data = json.loads(MANIFEST.read_text())
    assert data["comparaison_initiale"]["test_sequences"] == 29714
    assert data["version_servie"]["test_sequences"] == 26233
    assert data["version_servie"]["protocole_distinct"]
    for result in data["comparaison_initiale"]["modeles"]:
        with (ROOT / result["source"]).open() as source:
            row = next(r for r in csv.DictReader(source) if r["modèle"] == result["modele"])
        for metric, column in [("roc_auc", "ROC-AUC"), ("pr_auc", "PR-AUC"), ("f1", "F1")]:
            assert result[metric] == float(row[column])
