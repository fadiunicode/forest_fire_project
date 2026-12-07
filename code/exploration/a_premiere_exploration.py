

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

DATA_PATH = "data/Wildfire_Dataset.csv" 
FIG_DIR = Path("figures")
FIG_DIR.mkdir(exist_ok=True)


COLUMN_MAPPING = {
    "tmmn": "temp_min_k",      
    "tmmx": "temp_max_k",      
    "rmin": "rh_min",
    "rmax": "rh_max",
    "sph": "humidite_specifique",
    "vs": "vitesse_vent",
    "pr": "precipitations",
    "srad": "rayonnement_solaire",
    "vpd": "deficit_pression_vapeur",
    "fm100": "fm100",
    "fm1000": "fm1000",
    "erc": "erc",                       
    "bi": "burning_index",
    "etr": "evapotranspiration",
    "pet": "evapotranspiration_potentielle", 
    "Wildfire": "ignition",             # cibble
}

DROP_FROM_FEATURES = ["latitude", "longitude", "datetime"] #les colonnes qu'on ne veut pas utiliser comme variables explicatives dans le modèle (latitude/longitude/datetime utiles pour la géo mais pas pour prédire un risque météo

def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    print(f"Shape brute : {df.shape}")
    print("\nColonnes trouvées dans le CSV :")
    print(df.columns.tolist())
    return df


def harmonize_columns(df: pd.DataFrame) -> pd.DataFrame:
    to_rename = {k: v for k, v in COLUMN_MAPPING.items() if k in df.columns}
    missing = [k for k in COLUMN_MAPPING if k not in df.columns]
    if missing:
        print(f"\n  Colonnes attendues absentes du CSV (à vérifier/adapter) : {missing}")
    df = df.rename(columns=to_rename)

    if "temp_min_k" in df.columns:
        df["temp_min"] = df["temp_min_k"] - 273.15
        df = df.drop(columns=["temp_min_k"])
    if "temp_max_k" in df.columns:
        df["temp_max"] = df["temp_max_k"] - 273.15
        df = df.drop(columns=["temp_max_k"])

    return df


def inspect_structure(df: pd.DataFrame) -> None:
    print("\n Types et non-nuls")
    print(df.info())

    print("\n Valeurs manquantes (top 15)")
    na_counts = df.isna().sum().sort_values(ascending=False)
    print(na_counts.head(15))
    print(f"\nPourcentage total de cellules manquantes : "
          f"{100 * df.isna().sum().sum() / df.size:.2f}%")

    print("\nDoublons")
    print(f"Lignes dupliquées : {df.duplicated().sum()}")


def inspect_target(df: pd.DataFrame, target_col: str = "ignition") -> None:
    if target_col not in df.columns:
        print(f"\n Colonne cible '{target_col}' introuvable, adapte COLUMN_MAPPING.")
        return
    print("\n Distribution de la cible")
    counts = df[target_col].value_counts(dropna=False)
    print(counts)
    print(f"Proportion classe positive : {df[target_col].mean():.3f}"
          if df[target_col].dtype != object else "")

    ax = counts.plot(kind="bar", title="Distribution de la cible (ignition)")
    ax.set_xlabel("Classe")
    ax.set_ylabel("Nombre d'échantillons")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "distribution_cible.png", dpi=150)
    plt.close()


def inspect_ranges(df: pd.DataFrame) -> None:
    expected_ranges = {
        "temp_min": (-30, 45),
        "temp_max": (-30, 45),
        "rh_min": (0, 100),
        "rh_max": (0, 100),
        "humidite_specifique": (0, 0.03),
        "vitesse_vent": (0, 20),
        "precipitations": (0, 150),
        "rayonnement_solaire": (0, 400),
        "deficit_pression_vapeur": (0, 8),
        "fm100": (2, 30),
        "fm1000": (2, 30),
        "erc": (0, 100),
        "burning_index": (0, 100),
        "evapotranspiration": (0, 15),
    }
    print("\n Vérification des plages annoncées dans le PDF ")
    for col, (lo, hi) in expected_ranges.items():
        if col not in df.columns:
            continue
        real_lo, real_hi = df[col].min(), df[col].max()
        flag = "OK" if (real_lo >= lo - 5 and real_hi <= hi + 5) else " à vérifier"
        print(f"{col:28s} attendu [{lo}, {hi}]   observé [{real_lo:.2f}, {real_hi:.2f}]   {flag}")


def correlation_heatmap(df: pd.DataFrame, target_col: str = "ignition") -> None:
    num_df = df.select_dtypes(include=[np.number]).copy()
    if target_col in df.columns and target_col not in num_df.columns:
        # encode la cible en 0/1 si besoin pour l'inclure dans la corrélation
        num_df[target_col] = df[target_col].astype("category").cat.codes

    corr = num_df.corr()
    plt.figure(figsize=(12, 9))
    sns.heatmap(corr, annot=False, cmap="coolwarm", center=0)
    plt.title("Corrélations entre variables météo et ignition")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "correlations.png", dpi=150)
    plt.close()

    if target_col in corr.columns:
        print("\nCorrélation de chaque variable avec la cible")
        print(corr[target_col].sort_values(ascending=False))


def plot_distributions_by_class(df: pd.DataFrame, target_col: str = "ignition") -> None:
    if target_col not in df.columns:
        return
    num_cols = df.select_dtypes(include=[np.number]).columns
    n = len(num_cols)
    ncols = 4
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3.5 * nrows))
    axes = axes.flatten()
    for i, col in enumerate(num_cols):
        sns.boxplot(data=df, x=target_col, y=col, ax=axes[i])
        axes[i].set_title(col, fontsize=9)
    for j in range(i + 1, len(axes)):
        fig.delaxes(axes[j])
    plt.tight_layout()
    plt.savefig(FIG_DIR / "distributions_par_classe.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    df = load_data(DATA_PATH)
    df = harmonize_columns(df)

    inspect_structure(df)
    inspect_target(df)
    inspect_ranges(df)
    correlation_heatmap(df)
    plot_distributions_by_class(df)

    df.to_csv("data/wildfire_harmonized_full.csv", index=False)

    cols_to_drop = [c for c in DROP_FROM_FEATURES if c in df.columns]
    df.drop(columns=cols_to_drop).to_csv("data/wildfire_harmonized.csv", index=False)

    print("\n EDA terminée.")
    print("   data/wildfire_harmonized_full.csv (avec lat/lon/date)")
    print("   data/wildfire_harmonized.csv (features + cible, prêt pour la modélisation)")
    print("   Figures sauvegardées dans figures/")
    