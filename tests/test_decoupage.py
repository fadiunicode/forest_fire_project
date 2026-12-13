import pandas as pd

from feux.decoupage import decouper_par_mois, liste_variables, meilleur_seuil


def tableau_mois():
    # 24 mois, 5 séquences par mois
    dates = pd.date_range("2018-01-01", periods=24, freq="MS").strftime("%Y-%m-%d")
    return pd.DataFrame(
        {
            "date_ref": [d for d in dates for _ in range(5)],
            "latitude": 40.0,
            "longitude": -110.0,
            "ignition": [0, 0, 0, 1, 1] * 24,
            "tmmx": range(120),
            "pr_moy7j": 1.0,
        }
    )


def test_un_mois_jamais_des_deux_cotes():
    train, test = decouper_par_mois(tableau_mois(), part_test=0.25, graine=42)
    mois_train = set(train["date_ref"].str[:7])
    mois_test = set(test["date_ref"].str[:7])
    assert mois_train.isdisjoint(mois_test)
    assert len(train) + len(test) == 120


def test_variables_sans_cible_date_ni_position():
    variables = liste_variables(tableau_mois())
    assert variables == ["tmmx"]


def test_meilleur_seuil():
    y = [0, 0, 1, 1]
    proba = [0.1, 0.2, 0.7, 0.9]
    assert 0.2 < meilleur_seuil(y, proba) <= 0.7
