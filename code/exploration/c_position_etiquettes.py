import pandas as pd
import numpy as np

# ici on a seulement besoin de l'étiquette
df = pd.read_csv("data/Wildfire_Dataset.csv", usecols=["Wildfire"])

# numéro de séquence et position du jour dans la séquence (0 = 1er jour et 74 = dernier)
df["bloc"] = np.arange(len(df)) // 75
df["position"] = np.arange(len(df)) % 75

# 1 si le jour est étiqueté Yes 0 sinon
df["yes"] = (df["Wildfire"] == "Yes").astype(int)

# nombre total de jours Yes
print(df["yes"].sum())

# à quelles positions tombent les Yes
print(df[df["yes"] == 1]["position"].value_counts().sort_index())

# combien de Yes par séquence 
print(df.groupby("bloc")["yes"].sum().value_counts().sort_index())

# étiquette du dernier jour de chaque séquence
print(df.groupby("bloc")["Wildfire"].last().value_counts())