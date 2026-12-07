import pandas as pd
import numpy as np

# on charge seulement les colonnes utiles pour vérifier la structure
df = pd.read_csv("data/Wildfire_Dataset.csv",
                 usecols=["latitude", "longitude", "datetime", "Wildfire"])

# 9509925 lignes = 126799 x 75 on pense que ce sont des séquences de 75 jours on regarde le début du fichier et la frontière entre la 1re et la 2e séquence
print(df.head(3))
print(df.iloc[72:78])

# numéro de séquence de chaque ligne : 0 pour les lignes 0 à 74 1 pour 75 à 149...
df["bloc"] = np.arange(len(df)) // 75

# si c'est bien des séquences chaque bloc doit avoir un seul lieu (on doit trouver 1)
print(df.groupby("bloc")["latitude"].nunique().max())
print(df.groupby("bloc")["longitude"].nunique().max())

# est-ce que l'étiquette change à l'intérieur d'un bloc 2 = oui
print(df.groupby("bloc")["Wildfire"].nunique().max())

# étiquette du premier jour de chaque bloc
print(df.groupby("bloc")["Wildfire"].first().value_counts())