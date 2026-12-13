"""lecture des réglages du projet dans config.toml"""

import tomllib
from dataclasses import dataclass
from pathlib import Path

RACINE = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Config:
    brut: Path
    echantillon: Path
    sequences: Path
    nb_jours: int
    jour_ref: int
    sequences_par_morceau: int
    part_test: float
    part_validation: float
    graine: int
    k_min: int
    k_max: int


def charger_config(chemin: Path = RACINE / "config.toml") -> Config:
    with open(chemin, "rb") as f:
        brut = tomllib.load(f)

    # les chemins du fichier sont relatifs au dossier du projet
    chemins = {nom: RACINE / valeur for nom, valeur in brut["chemins"].items()}

    return Config(
        **chemins,
        **brut["sequences"],
        **brut["modele"],
        **brut["clustering"],
    )
