import numpy as np
import pandas as pd
import pytest

from feux.sequences import METEO

# valeurs "normales" de chaque variable dans le fichier brut (températures en kelvin)
VALEURS = {
    "pr": 2.0,
    "rmax": 80.0,
    "rmin": 30.0,
    "sph": 0.006,
    "srad": 200.0,
    "tmmn": 280.0,
    "tmmx": 295.0,
    "vs": 3.5,
    "bi": 35.0,
    "fm100": 12.0,
    "fm1000": 14.0,
    "erc": 40.0,
    "etr": 5.0,
    "pet": 4.0,
    "vpd": 1.0,
}


def brut_invente(nb_sequences: int, ignitions=(), graine: int = 0) -> pd.DataFrame:
    """petit fichier brut au format Kaggle : nb_sequences blocs de 75 jours qui se suivent

    les séquences dont le numéro est dans ignitions sont étiquetées Yes du jour 60 au jour 74
    """
    rng = np.random.default_rng(graine)
    lignes = []
    for s in range(nb_sequences):
        debut = pd.Timestamp("2018-01-01") + pd.Timedelta(days=37 * s)
        lat, lon = 30 + s % 15, -120 + s % 40
        for jour in range(75):
            ligne = {
                "latitude": float(lat),
                "longitude": float(lon),
                "datetime": (debut + pd.Timedelta(days=jour)).strftime("%Y-%m-%d"),
                "Wildfire": "Yes" if (s in ignitions and jour >= 60) else "No",
            }
            for v in METEO:
                ligne[v] = VALEURS[v] * (1 + 0.02 * rng.standard_normal()) if v != "pr" else 0.0
            ligne["pr"] = float(rng.choice([0.0, 0.0, 0.0, 3.0]))
            lignes.append(ligne)
    return pd.DataFrame(lignes)


@pytest.fixture
def fichier_brut(tmp_path):
    """un faux fichier Kaggle de 40 séquences dont 10 avec ignition, écrit sur le disque"""
    chemin = tmp_path / "Wildfire_Dataset.csv"
    brut_invente(40, ignitions=range(0, 40, 4)).to_csv(chemin, index=False)
    return chemin
