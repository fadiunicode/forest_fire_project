import os
os.environ["LOKY_MAX_CPU_COUNT"] = "4"   # évite un avertissement de joblib sous Windows

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score

df = pd.read_csv("data/wildfire_sequences.csv")
df = df.drop(columns=["pr_moy7j", "pr_moy30j"])

# mois de chaque séquence, par exemple "2018-07"
mois = df["date_ref"].str[:7]

# découpage définitif 80 / 20 toutes les séquences d'un même mois vont du même côté deux séquences proches dans le temps ont presque le même historique si on les sépare entre train et test le modèle peut les reconnaître
decoupe = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
idx_train, idx_test = next(decoupe.split(df, groups=mois))
train = df.iloc[idx_train]
test = df.iloc[idx_test]
train.to_csv("data/train_mois.csv", index=False)
test.to_csv("data/test_mois.csv", index=False)

print("train :", len(train), "séquences,", round(train["ignition"].mean(), 3), "de positifs")
print("test :", len(test), "séquences,", round(test["ignition"].mean(), 3), "de positifs")
print("mois en test :", mois.iloc[idx_test].nunique())

# on réévalue le gradient boosting sur ce découpage avec les paramètres trouvés sur l'ancien découpage par date pour voir l'effet du changement de découpage seul
variables = [c for c in df.columns if c not in ["ignition", "date_ref", "latitude", "longitude"]]

params = {"l2_regularization": 0.01653693718282442,
          "learning_rate": 0.026055614206180563,
          "max_iter": 800, "max_leaf_nodes": 127, "min_samples_leaf": 100}
gb = HistGradientBoostingClassifier(class_weight="balanced", random_state=42, **params)
gb.fit(train[variables], train["ignition"])
proba = gb.predict_proba(test[variables])[:, 1]
print("Gradient boosting, découpage par mois :")
print("ROC-AUC", round(roc_auc_score(test["ignition"], proba), 3))
print("PR-AUC", round(average_precision_score(test["ignition"], proba), 3))