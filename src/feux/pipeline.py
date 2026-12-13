"""construit le tableau des séquences en une seule commande

python -m feux.pipeline                  à partir du fichier Kaggle complet (quelques minutes)
python -m feux.pipeline --echantillon    à partir des 200 séquences de data/sample/

relancer la commande donne le même tableau : le fichier de sortie est réécrit en entier
"""

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd
import pandera.errors

from feux import ingest, sequences, validate
from feux.config import charger_config

logger = logging.getLogger("feux")


def lancer(
    brut: Path,
    sortie: Path,
    nb_jours: int = 75,
    jour_ref: int = 60,
    sequences_par_morceau: int = 20000,
) -> Path:
    """fichier brut -> contrôle -> séquences -> nettoyage -> contrôle -> parquet"""
    # on contrôle le début du fichier avant de tout lire
    debut = pd.read_csv(brut, nrows=nb_jours * 100)
    validate.valider_brut(debut)
    logger.info("brut : le début du fichier a le format attendu")

    seq = ingest.construire_sequences(brut, nb_jours, jour_ref, sequences_par_morceau)
    logger.info("séquences : %d (dont %d avec ignition)", len(seq), seq["ignition"].sum())

    propre = sequences.nettoyer(seq)
    logger.info(
        "nettoyage : %d séquences retirées (doublons ou météo manquante)", len(seq) - len(propre)
    )

    propre = validate.valider_sequences(propre)
    logger.info("séquences : le tableau final est valide")

    sortie.parent.mkdir(parents=True, exist_ok=True)
    propre.to_parquet(sortie, index=False)
    logger.info("enregistré : %d séquences dans %s", len(propre), sortie)
    return sortie


def main() -> None:
    parser = argparse.ArgumentParser(description="Construit le tableau des séquences.")
    parser.add_argument(
        "--echantillon",
        action="store_true",
        help="utiliser data/sample/ au lieu du fichier complet",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    config = charger_config()
    brut = config.echantillon if args.echantillon else config.brut
    try:
        lancer(
            brut, config.sequences, config.nb_jours, config.jour_ref, config.sequences_par_morceau
        )
    except pandera.errors.SchemaErrors as erreur:
        problemes = erreur.failure_cases[["column", "check", "failure_case"]]
        logger.error(
            "données refusées, rien n'a été enregistré. %d problème(s) :\n%s",
            len(problemes),
            problemes.head(10).to_string(index=False),
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
