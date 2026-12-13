import numpy as np
import pandas as pd
import pytest
from conftest import brut_invente

from feux.sequences import nettoyer, traiter_morceau


def test_une_ligne_par_sequence():
    brut = brut_invente(3, ignitions=[1])
    seq = traiter_morceau(brut)

    assert len(seq) == 3
    assert seq["ignition"].tolist() == [0, 1, 0]
    # la date d'une séquence est celle de son jour 60
    assert seq.loc[0, "date_ref"] == brut.loc[60, "datetime"]


def test_moyennes_calculees_sur_les_jours_avant_le_jour_60():
    brut = brut_invente(1)
    brut["tmmx"] = np.arange(75, dtype=float)  # la température vaut le numéro du jour
    seq = traiter_morceau(brut)

    assert seq.loc[0, "tmmx"] == 60  # météo du jour 60
    assert seq.loc[0, "tmmx_moy7j"] == pytest.approx(np.mean(range(53, 60)))
    assert seq.loc[0, "tmmx_moy30j"] == pytest.approx(np.mean(range(30, 60)))


def test_aucune_information_apres_le_jour_60():
    # ce qui se passe après le jour de référence ne doit rien changer aux variables
    brut = brut_invente(2)
    modifie = brut.copy()
    apres = [i for i in range(len(modifie)) if i % 75 > 60]
    modifie.loc[apres, ["tmmx", "pr", "rmin"]] = 999.0

    avant = traiter_morceau(brut).drop(columns="ignition")
    apres_modif = traiter_morceau(modifie).drop(columns="ignition")
    assert avant.equals(apres_modif)


def test_yes_avant_le_jour_60_refuse():
    brut = brut_invente(1)
    brut.loc[30, "Wildfire"] = "Yes"
    with pytest.raises(ValueError):
        traiter_morceau(brut)


def test_valeur_32767_retiree_au_nettoyage():
    brut = brut_invente(2)
    brut.loc[40, "vs"] = 32767  # jour 40 de la 1re séquence, dans l'historique de 30 jours
    seq = nettoyer(traiter_morceau(brut))

    assert len(seq) == 1
    assert not seq.isna().any().any()


def test_nettoyer_doublons_et_kelvin():
    seq = traiter_morceau(brut_invente(1))
    double = nettoyer(pd.concat([seq, seq], ignore_index=True))

    assert len(double) == 1
    assert double.loc[0, "tmmx"] == pytest.approx(seq.loc[0, "tmmx"] - 273.15)
