"""Application du projet : uv run streamlit run app/streamlit_app.py."""

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from feux.export_models import charger_modele  # noqa: E402
from feux.produits import (  # noqa: E402
    affecter,
    indicateurs,
    part_par_mois,
    predire,
    profils_climatiques,
)
from feux.train import NOM_CLASSIFIEUR, NOM_CLUSTERING, VARIABLES_KMEANS  # noqa: E402

st.set_page_config(page_title="Feux de forêt · M2 SID", page_icon="🌲", layout="wide")
st.title("Météo et départs de feu")
st.caption("Fadila Zaiba · Andriantsoa Nirina | M2 SID · Processus Data")
st.warning(
    "Démonstration pédagogique, pas un système d'alerte opérationnel. Les scores ne sont "
    "pas des probabilités réelles de feu : les non-feux ont été échantillonnés."
)


@st.cache_resource
def modeles():
    return charger_modele(NOM_CLASSIFIEUR), charger_modele(NOM_CLUSTERING)


@st.cache_data
def donnees():
    return pd.read_parquet(ROOT / "models/demo.parquet")


try:
    (classifieur, carte), (clustering, carte_cluster) = modeles()
    df = donnees()
except (FileNotFoundError, ValueError) as exc:
    st.error(
        f"Artefacts absents ou invalides : {exc}. Voir la procédure de reconstruction du README."
    )
    st.stop()

st.info(
    f"Modèle entraîné du {carte['params']['debut_train']} au "
    f"{carte['params']['fin_train']} · clustering jusqu'au "
    f"{carte_cluster['params']['fin_train']} · export du {carte['exporte_le'][:10]}. "
    "Jeu historique fixe ; pas de météo en temps réel."
)
indicateurs_tab, risque_tab, clusters_tab, monitoring_tab = st.tabs(
    ["Indicateurs", "Score d'ignition", "Profils météo", "Monitoring"]
)
with indicateurs_tab:
    annees = sorted(df.date_ref.str[:4].unique())
    choix = st.multiselect("Années du sous-échantillon de test", annees, default=annees)
    selection = df[df.date_ref.str[:4].isin(choix)]
    st.caption("Sous-échantillon de test versionné, pas le fichier complet. Températures en °C.")
    if selection.empty:
        st.info("Sélectionner au moins une année.")
    else:
        chiffres = indicateurs(selection)
        a, b, c = st.columns(3)
        a.metric("Séquences", chiffres["sequences"])
        b.metric("Part d'ignitions du jeu", f"{chiffres['part_ignition']:.1%}")
        c.metric("Température maximale moyenne", f"{chiffres['temperature_moyenne_c']:.1f} °C")
        st.caption("Une séquence = un lieu et une date de référence, avec 60 jours d'historique.")
        st.subheader("Part d'ignitions par mois du jeu (%)")
        st.bar_chart(part_par_mois(selection))
        st.subheader("Température maximale et humidité minimale (%)")
        st.scatter_chart(selection, x="tmmx", y="rmin", color="ignition")
        st.subheader("Pluie cumulée sur 30 jours et indice ERC")
        st.scatter_chart(selection, x="pr_cumul30j", y="erc")
        st.caption("Pluie en mm. ERC : indice d'énergie potentiellement libérée, sans unité.")

with risque_tab:
    st.subheader("Une situation météo")
    st.caption(
        "Le formulaire modifie une séquence de test ; les autres variables restent fixes. "
        "Ce scénario partiel n'est pas une simulation physique ni une prévision à J-1."
    )
    identifiant = st.selectbox(
        "Séquence de référence",
        df.index,
        format_func=lambda i: f"{df.loc[i, 'date_ref']} · ligne {i}",
    )
    seuil = st.slider("Seuil de décision", 0.0, 1.0, float(carte["params"]["seuil"]), 0.01)
    st.caption(
        "Abaisser le seuil prédit davantage de positifs : généralement plus de rappel, "
        "mais aussi plus de faux positifs."
    )
    with st.form("scenario"):
        ligne = df.loc[[identifiant]].copy()
        colonnes = st.columns(2)
        for position, (nom, label) in enumerate(
            [
                ("tmmx", "Température maximale (°C)"),
                ("rmin", "Humidité minimale (%)"),
                ("vs", "Vent (m/s)"),
                ("pr_cumul30j", "Pluie sur 30 jours (mm)"),
            ]
        ):
            ligne[nom] = colonnes[position % 2].number_input(label, value=float(ligne[nom].iloc[0]))
        soumis = st.form_submit_button("Calculer le score")
    if soumis:
        try:
            prediction = predire(ligne, classifieur, seuil).iloc[0]
            st.metric("Score du classifieur", f"{prediction.score_ignition:.1%}")
            st.write("Au-dessus du seuil" if prediction.decision else "En dessous du seuil")
        except ValueError as exc:
            st.error(str(exc))
    st.subheader("Prédictions en lot")
    st.download_button(
        "Télécharger un CSV exemple (°C, mm, m/s)",
        df.head(10)[list(classifieur.feature_names_in_)].to_csv(index=False),
        "exemple_meteo.csv",
        "text/csv",
    )
    fichier = st.file_uploader("CSV météo (pas de modèle joblib)", type=["csv"])
    if fichier:
        try:
            resultat = predire(pd.read_csv(fichier), classifieur, seuil)
            st.dataframe(resultat)
            st.download_button(
                "Télécharger les prédictions",
                resultat.to_csv(index=False),
                "predictions.csv",
                "text/csv",
            )
        except (ValueError, KeyError) as exc:
            st.error(f"CSV refusé : {exc}")
    with st.expander("Fiche du modèle et métriques de test"):
        st.json(carte)

with clusters_tab:
    st.subheader("Profils climatiques")
    profils, noms, groupes = profils_climatiques(df, clustering)
    st.dataframe(profils)
    st.caption(
        "Les numéros de groupes sont arbitraires. La cible décrit les groupes après "
        "l'entraînement ; elle n'entre jamais dans le k-means. Pluie : mm ; vent : m/s ; "
        "tmmx : °C ; humidité : % ; VPD : kPa."
    )
    st.bar_chart(pd.Series(groupes).value_counts().sort_index().rename("Séquences par profil"))
    i = st.selectbox("Affecter une séquence de test à un profil", df.index, key="profil")
    st.write(f"Profil attribué : {noms[affecter(df.loc[[i]], clustering)[0]]}")
    with st.form("nouveau_profil"):
        st.write("Affecter une nouvelle situation (modifier les 10 variables du k-means)")
        situation = df.loc[[i], VARIABLES_KMEANS].copy()
        for variable in VARIABLES_KMEANS:
            situation[variable] = st.number_input(
                variable, value=float(situation[variable].iloc[0])
            )
        if st.form_submit_button("Attribuer un profil"):
            try:
                st.success(noms[affecter(situation, clustering)[0]])
            except ValueError as exc:
                st.error(str(exc))
    with st.expander("Fiche du clustering"):
        st.json(carte_cluster)

with monitoring_tab:
    chemin = ROOT / "reports/monitoring.json"
    if not chemin.exists():
        st.warning("Rapport absent : lancer uv run python -m feux.monitoring")
    else:
        resume = json.loads(chemin.read_text())
        st.caption(f"Rapport généré le {resume['genere_le']} · {resume['mode']}")
        if resume["alertes"]:
            for alerte in resume["alertes"]:
                st.error(alerte)
        else:
            st.success("Les contrôles bloquants du dernier rapport sont conformes.")
        st.write(
            "Alertes : ROC-AUC < 0,60 ; stabilité ARI < 0,60 ; "
            "groupe < 2 % ; qualité invalide. Dérive : Wasserstein > 0,1 (non bloquante)."
        )
        st.warning(
            "La période 2024–2025 contient 85,5 % de feux, contre 23,2 % dans le test "
            "initial. Les précisions et PR-AUC ne sont pas directement comparables. "
            "Même la ROC-AUC peut changer si les populations conditionnelles changent."
        )
        if "classification" in resume:
            st.subheader("Performance sur la période nouvelle réservée")
            st.dataframe(
                pd.DataFrame(
                    {
                        "nouveau": resume["classification"],
                        "test_initial": {k: carte["metrics"][k] for k in resume["classification"]},
                    }
                ).dropna(how="all")
            )
        if "derive" in resume:
            st.subheader("Dérive des variables — Wasserstein normalisée")
            st.dataframe(pd.DataFrame(resume["derive"]).T)
            st.caption(
                "Une dérive est un signal à analyser, pas une preuve de panne. "
                "La comparaison historique inclut des effets de saison et d'échantillonnage."
            )
        if "clustering" in resume:
            st.json(resume["clustering"])
        with st.expander("Rapport JSON complet"):
            st.json(resume)
