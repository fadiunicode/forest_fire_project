import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from feux.produits import predire, verifier_entrees


@pytest.mark.parametrize("valeur", [np.nan, np.inf, 32767, -1])
def test_refuse_les_entrees_invalides(valeur):
    with pytest.raises(ValueError):
        verifier_entrees(pd.DataFrame({"vs": [valeur]}), ["vs"])


def test_refuse_colonne_absente_et_temperature_kelvin():
    with pytest.raises(ValueError, match="manquantes"):
        verifier_entrees(pd.DataFrame({"vs": [1]}), ["tmmx"])
    with pytest.raises(ValueError, match="°C"):
        verifier_entrees(pd.DataFrame({"tmmx": [300]}), ["tmmx"])


def test_prediction_conserve_entree_et_seuil():
    x = pd.DataFrame({"vs": [1.0, 2.0, 3.0, 4.0]})
    modele = LogisticRegression().fit(x, [0, 0, 1, 1])
    copie = x.copy()
    sortie = predire(x, modele, 0.0)
    assert sortie.decision.eq(1).all()
    pd.testing.assert_frame_equal(x, copie)


def test_indicateur_mensuel():
    from feux.produits import part_par_mois

    df = pd.DataFrame(
        {"date_ref": ["2020-01-01", "2020-01-02", "2020-02-01"], "ignition": [0, 1, 1]}
    )
    assert part_par_mois(df).to_dict() == {"2020-01": 50.0, "2020-02": 100.0}
