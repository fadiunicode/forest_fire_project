import numpy as np
import pandas as pd
import pytest

from feux.train import VARIABLES_KMEANS, choisir_k, modele_kmeans, preparer_kmeans


def donnees_kmeans(n=60):
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        rng.uniform(1, 10, size=(n, len(VARIABLES_KMEANS))), columns=VARIABLES_KMEANS
    )


def test_colonne_constante_ne_casse_pas_la_standardisation():
    df = donnees_kmeans()
    df["vs"] = 3.0  # le vent ne varie pas
    modele = modele_kmeans(3, graine=0)
    groupes = modele.fit_predict(preparer_kmeans(df))
    X = modele.named_steps["standardisation"].transform(preparer_kmeans(df))
    assert not np.isnan(X).any()
    assert len(set(groupes)) == 3


def test_valeur_manquante_n_arrive_pas_au_modele():
    df = donnees_kmeans()
    df.loc[0, "rmin"] = np.nan
    with pytest.raises(ValueError):
        preparer_kmeans(df)


def test_choisir_k_prefere_les_groupes_stables():
    resultats = pd.DataFrame(
        {
            "run_id": ["a", "b", "c", "d"],
            "k": [2, 3, 4, 5],
            "silhouette": [0.35, 0.24, 0.30, 0.20],
            "stabilite_ari": [1.00, 0.98, 0.50, 0.95],  # k=4 a une bonne silhouette mais instable
            "plus_petit_groupe": [40000, 30000, 20000, 15000],
        }
    )
    # k = 2 est écarté (juste sec / humide), k = 4 instable : on garde k = 3
    assert choisir_k(resultats, nb_sequences=126000)["run_id"] == "b"
