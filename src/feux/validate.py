"""contrôle des données avant de les utiliser

schéma brut : ce qu'on attend du fichier Kaggle (vérifié sur chaque morceau lu)
schéma des séquences : le tableau final sur lequel on entraîne les modèles
"""

import pandas as pd
import pandera.pandas as pa

from feux.sequences import METEO

# plages plausibles de chaque variable après passage en °C
# (on a regardé le min et le max dans l'EDA, on laisse un peu de marge)
PLAGES = {
    "pr": (0, 300),
    "rmax": (0, 100),
    "rmin": (0, 100),
    "sph": (0, 0.05),
    "srad": (0, 500),
    "tmmn": (-50, 45),
    "tmmx": (-45, 60),
    "vs": (0, 30),
    "bi": (0, 250),
    "fm100": (0, 50),
    "fm1000": (0, 60),
    "erc": (0, 150),
    "etr": (0, 30),
    "pet": (0, 20),
    "vpd": (0, 10),
}

SCHEMA_BRUT = pa.DataFrameSchema(
    {
        "latitude": pa.Column(float),
        "longitude": pa.Column(float),
        "datetime": pa.Column(str, pa.Check.str_matches(r"^\d{4}-\d{2}-\d{2}$")),
        "Wildfire": pa.Column(str, pa.Check.isin(["Yes", "No"])),
        # dans le brut les valeurs manquantes sont codées 32767, on les accepte ici
        **{v: pa.Column(float, pa.Check.in_range(0, 32767), coerce=True) for v in METEO},
    },
    strict=False,  # les autres colonnes du fichier sont autorisées
)


def _colonnes_sequences() -> dict:
    colonnes = {
        "latitude": pa.Column(float, pa.Check.in_range(15, 75)),
        "longitude": pa.Column(float, pa.Check.in_range(-180, -60)),
        "date_ref": pa.Column(str, pa.Check.str_matches(r"^\d{4}-\d{2}-\d{2}$")),
        "ignition": pa.Column(int, pa.Check.isin([0, 1])),
    }
    # les variables météo sont lues en float32, coerce=True les passe en float64
    for v, (bas, haut) in PLAGES.items():
        # une moyenne sur 7 ou 30 jours reste dans la même plage que la variable du jour
        for nom in [v, f"{v}_moy7j", f"{v}_moy30j"]:
            colonnes[nom] = pa.Column(float, pa.Check.in_range(bas, haut), coerce=True)
    colonnes["pr_cumul7j"] = pa.Column(float, pa.Check.in_range(0, 7 * 300), coerce=True)
    colonnes["pr_cumul30j"] = pa.Column(float, pa.Check.in_range(0, 30 * 300), coerce=True)
    colonnes["jours_secs_30j"] = pa.Column(float, pa.Check.in_range(0, 30))
    return colonnes


# nullable=False par défaut : aucune valeur manquante ne doit rester
SCHEMA_SEQUENCES = pa.DataFrameSchema(
    _colonnes_sequences(),
    strict=True,
    # une séquence = un lieu et une date, elle ne doit apparaître qu'une fois
    unique=["latitude", "longitude", "date_ref"],
)


def valider_brut(morceau: pd.DataFrame) -> pd.DataFrame:
    return SCHEMA_BRUT.validate(morceau, lazy=True)


def valider_sequences(df: pd.DataFrame) -> pd.DataFrame:
    """lazy=True pour avoir toutes les erreurs d'un coup et pas seulement la première"""
    return SCHEMA_SEQUENCES.validate(df, lazy=True)
