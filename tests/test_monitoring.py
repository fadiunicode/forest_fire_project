import json
from datetime import UTC, datetime

import pandas as pd

from feux.monitoring import failed_checks, qualite, run


def resume():
    return {
        "qualite": {"reference": {"ok": True}},
        "classification": {"roc_auc": 0.7},
        "clustering": {"stabilite_ari": 0.9, "parts_nouveau": {"0": 0.4, "1": 0.6}},
    }


def test_derive_seule_non_bloquante():
    r = resume()
    r["derive"] = {"tmmx": {"derive": True}}
    assert failed_checks(r) == []


def test_metrique_et_petits_groupes_bloquants():
    r = resume()
    r["classification"]["roc_auc"] = 0.5
    assert len(failed_checks(r)) == 1
    r["clustering"]["parts_nouveau"] = {"0": 0.99, "1": 0.01}
    r["clustering"]["stabilite_ari"] = 0.1
    assert len(failed_checks(r)) == 3


def test_qualite_donnees_vides_invalide():
    assert not qualite(pd.DataFrame())["ok"]


def test_rapport_ecrit_meme_si_artefacts_absents(tmp_path):
    instant = datetime(2026, 12, 23, tzinfo=UTC)
    r = run(tmp_path, tmp_path / "rapports", now=instant)
    assert r["alertes"]
    assert r["genere_le"] == instant.isoformat()
    assert json.loads((tmp_path / "rapports/monitoring.json").read_text())["alertes"]


def test_qualite_doublon_et_valeur_hors_plage():
    from feux.config import RACINE

    table = pd.read_parquet(RACINE / "models/reference.parquet").head(3)
    assert qualite(table)["ok"]
    assert not qualite(pd.concat([table, table]))["ok"]
    table.loc[table.index[0], "rmin"] = 32767.0
    assert not qualite(table)["ok"]


def test_cli_bloque_en_cas_alerte(monkeypatch):
    import pytest

    from feux import monitoring

    monkeypatch.setattr("sys.argv", ["monitoring", "--check"])
    monkeypatch.setattr(monitoring, "run", lambda: {"alertes": ["Qualité invalide"]})
    with pytest.raises(SystemExit) as exc:
        monitoring.main()
    assert exc.value.code == 1
