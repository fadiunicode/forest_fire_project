import pandas as pd

from feux.pipeline import lancer


def test_pipeline_sur_un_faux_fichier(fichier_brut, tmp_path):
    sortie = lancer(fichier_brut, tmp_path / "sequences.parquet", sequences_par_morceau=7)
    table = pd.read_parquet(sortie)
    assert len(table) == 40
    assert table["ignition"].sum() == 10


def test_pipeline_idempotent(fichier_brut, tmp_path):
    sortie = tmp_path / "sequences.parquet"
    premier = pd.read_parquet(lancer(fichier_brut, sortie, sequences_par_morceau=7))
    second = pd.read_parquet(lancer(fichier_brut, sortie, sequences_par_morceau=7))
    assert premier.equals(second)


def test_pipeline_dans_un_dossier_avec_espaces_et_accents(fichier_brut, tmp_path):
    dossier = tmp_path / "Mes données"
    sortie = lancer(fichier_brut, dossier / "sequences.parquet", sequences_par_morceau=7)
    assert sortie.exists()
