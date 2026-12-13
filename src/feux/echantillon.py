"""copie les premières séquences du fichier Kaggle dans data/sample/

python -m feux.echantillon

le fichier complet (9,5 millions de lignes) ne peut pas aller dans Git. ce petit extrait y va :
les tests et GitHub Actions s'en servent pour faire tourner le pipeline sans le gros fichier
"""

import logging

import pandas as pd

from feux.config import charger_config

logger = logging.getLogger("feux")

NB_SEQUENCES = 200


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = charger_config()

    # nrows est un multiple de 75 donc on ne coupe pas de séquence
    extrait = pd.read_csv(config.brut, nrows=NB_SEQUENCES * config.nb_jours)
    config.echantillon.parent.mkdir(parents=True, exist_ok=True)
    extrait.to_csv(config.echantillon, index=False)
    logger.info(
        "%d lignes (%d séquences) copiées dans %s", len(extrait), NB_SEQUENCES, config.echantillon
    )


if __name__ == "__main__":
    main()
