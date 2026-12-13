import numpy as np
import pandas as pd
import pandera.errors
import pytest
from conftest import brut_invente

from feux.sequences import nettoyer, traiter_morceau
from feux.validate import valider_brut, valider_sequences


def sequences_valides():
    return nettoyer(traiter_morceau(brut_invente(3, ignitions=[0])))


def test_tableau_valide_accepte():
    assert len(valider_sequences(sequences_valides())) == 3


def test_brut_valide_accepte():
    assert len(valider_brut(brut_invente(2))) == 150


def test_etiquette_inconnue_refusee_dans_le_brut():
    brut = brut_invente(1)
    brut.loc[0, "Wildfire"] = "Maybe"
    with pytest.raises(pandera.errors.SchemaErrors):
        valider_brut(brut)


def test_code_32767_refuse():
    # c'est le problème qu'on a eu au début du projet : 32767 pris pour une vraie valeur
    df = sequences_valides()
    df.loc[0, "vs"] = 32767
    with pytest.raises(pandera.errors.SchemaErrors):
        valider_sequences(df)


def test_sequence_en_double_refusee():
    df = sequences_valides()
    double = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    with pytest.raises(pandera.errors.SchemaErrors):
        valider_sequences(double)


def test_valeur_manquante_refusee():
    df = sequences_valides()
    df.loc[1, "rmin"] = np.nan
    with pytest.raises(pandera.errors.SchemaErrors):
        valider_sequences(df)
