import os
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve
from sklearn.metrics import precision_score, recall_score, f1_score

# choix du modèle : "gru" ou "cnn"
MODELE = "cnn"

# on fixe le hasard pour pouvoir reproduire les résultats
torch.manual_seed(42)
np.random.seed(42)
torch.set_num_threads(4)
os.makedirs("modeles", exist_ok=True)

# séquences brutes créées par 09_build_tensors.py séquences 61 jours 15 variables
d = np.load("data/sequences_dl_mois.npz")
X_train_complet, y_train_complet, dates = d["X_tr"], d["y_tr"], d["g_tr"]
X_test_brut, y_test = d["X_te"], d["y_te"]

# on garde 10 % du train pour la validation (par mois, comme partout ailleurs)
# elle sert à décider quand arrêter l'entraînement et à choisir le seuil
mois = dates // 100   # 20180715 -> 201807
decoupe = GroupShuffleSplit(n_splits=1, test_size=0.1, random_state=42)
idx_app, idx_val = next(decoupe.split(X_train_complet, groups=mois))
# mise en forme des données avant de les donner au réseau
def preparer(X, moyenne=None, ecart=None):
    X = X.copy()
    # la pluie a quelques valeurs très grandes on passe au logarithme
    X[:, :, 0] = np.log1p(np.clip(X[:, :, 0], 0, None))
    # standardisation de chaque variable, avec les statistiques du train uniquement
    if moyenne is None:
        moyenne = np.nanmean(X, axis=(0, 1))
        ecart = np.nanstd(X, axis=(0, 1)) + 1e-6
    X = (X - moyenne) / ecart
    # sécurité : un éventuel NaN est remplacé par 0 c'est-à-dire la moyenne
    return np.nan_to_num(X, nan=0.0).astype("float32"), moyenne, ecart


X_app, moyenne, ecart = preparer(X_train_complet[idx_app])
X_val, _, _ = preparer(X_train_complet[idx_val], moyenne, ecart)
X_test, _, _ = preparer(X_test_brut, moyenne, ecart)
y_app = y_train_complet[idx_app]
y_val = y_train_complet[idx_val]


# GRU lit les 61 jours dans l'ordre et garde une "mémoire" de ce qu'il a vu à la fin une petite couche transforme cette mémoire en un score d'ignition
class ModeleGRU(nn.Module):
    def __init__(self, nb_variables, taille_memoire=64):
        super().__init__()
        # 2 couches de GRU empilées avec 20 % de dropout entre elles contre le surapprentissage
        self.gru = nn.GRU(nb_variables, taille_memoire, num_layers=2,
                          batch_first=True, dropout=0.2)
        self.sortie = nn.Sequential(
            nn.Linear(taille_memoire, 32), nn.ReLU(), nn.Dropout(0.2), nn.Linear(32, 1))

    def forward(self, x):                #x:(lot de séquences, jours, variables)
        _, memoire = self.gru(x)
        return self.sortie(memoire[-1]).squeeze(1)   # mémoire après le dernier jour


# CNN fait glisser des filtres de 5 jours le long de la séquence pour repérer des motifs locaux puis fait la moyenne de ce qu'il a détecté sur les 61 jours
class ModeleCNN(nn.Module):
    def __init__(self, nb_variables):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(nb_variables, 32, kernel_size=5, padding=2), nn.ReLU(), nn.BatchNorm1d(32),
            nn.Conv1d(32, 64, kernel_size=5, padding=2), nn.ReLU(), nn.BatchNorm1d(64),
            nn.AdaptiveAvgPool1d(1), nn.Flatten())
        self.sortie = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.2), nn.Linear(32, 1))

    def forward(self, x):
        # Conv1d attend (lot, variables, jours) : on échange les deux derniers axes
        return self.sortie(self.conv(x.transpose(1, 2))).squeeze(1)


# calcule la probabilité d'ignition par paquets de 4096 séquences (pour la mémoire)
def predire(modele, X):
    modele.eval()   # mode prédiction le dropout est désactivé
    resultats = []
    with torch.no_grad():   # pas besoin de calculer les gradients pour prédire
        for i in range(0, len(X), 4096):
            score = modele(torch.from_numpy(X[i:i + 4096]))
            resultats.append(torch.sigmoid(score).numpy())   # sigmoïde score -> probabilité
    return np.concatenate(resultats)


if MODELE == "gru":
    modele = ModeleGRU(X_app.shape[2])
else:
    modele = ModeleCNN(X_app.shape[2])

# les données sont données au réseau par lots de 512 séquences mélangés à chaque époque
lots = DataLoader(TensorDataset(torch.from_numpy(X_app),
                                torch.from_numpy(y_app.astype("float32"))),
                  batch_size=512, shuffle=True)

# fonction d'erreur pour une classification binaire
# pos_weight donne plus de poids aux ignitions (même idée que class_weight="balanced")
poids_positifs = torch.tensor((y_app == 0).sum() / (y_app == 1).sum(), dtype=torch.float32)
fonction_erreur = nn.BCEWithLogitsLoss(pos_weight=poids_positifs)
optimiseur = torch.optim.Adam(modele.parameters(), lr=1e-3, weight_decay=1e-5)

# entraînement 30 époques maximum arrêt anticipé si la validation ne progresse plus
meilleur_score = -1.0
patience = 0
meilleur_etat = None
debut_total = time.time()

for epoque in range(1, 31):
    modele.train()   # mode entraînement le dropout est actif
    debut = time.time()
    erreur_totale = 0.0

    for x_lot, y_lot in lots:
        optimiseur.zero_grad()                         # on remet les gradients à zéro
        erreur = fonction_erreur(modele(x_lot), y_lot)
        erreur.backward()                              # calcul des gradients
        optimiseur.step()                              # mise à jour des poids
        erreur_totale += erreur.item() * len(x_lot)

    score_val = average_precision_score(y_val, predire(modele, X_val))
    print(f"époque {epoque:2d} | erreur {erreur_totale / len(X_app):.4f} | "
          f"PR-AUC validation {score_val:.4f} | {time.time() - debut:.0f} s", flush=True)

    # on garde une copie du meilleur modèle vu jusqu'ici
    if score_val > meilleur_score:
        meilleur_score = score_val
        patience = 0
        meilleur_etat = {k: v.clone() for k, v in modele.state_dict().items()}
    else:
        patience += 1
        if patience >= 4:   # 4 époques sans progrès : on arrête
            print("arrêt anticipé")
            break

duree = time.time() - debut_total
modele.load_state_dict(meilleur_etat)   # on revient au meilleur modèle

# seuil qui maximise le F1 sur la validation puis évaluation sur le test
precision, rappel, seuils = precision_recall_curve(y_val, predire(modele, X_val))
f1 = 2 * precision * rappel / (precision + rappel + 1e-12)
seuil = seuils[np.argmax(f1[:-1])]

proba = predire(modele, X_test)
pred = (proba >= seuil).astype(int)

res = pd.DataFrame([{
    "modèle": MODELE.upper(),
    "seuil": seuil,
    "ROC-AUC": roc_auc_score(y_test, proba),
    "PR-AUC": average_precision_score(y_test, proba),
    "précision": precision_score(y_test, pred),
    "rappel": recall_score(y_test, pred),
    "F1": f1_score(y_test, pred),
    "temps total (s)": duree,
}]).round(3)
print()
print(res.to_string(index=False))
res.to_csv(f"modeles/resultats_dl_{MODELE}_mois.csv", index=False)
torch.save(modele.state_dict(), f"modeles/{MODELE}_mois.pt")

# taux d'ignition parmi les séquences jugées les plus à risque (comme dans 05_evaluation.py)
ordre = np.argsort(-proba)
taux = {}
for k in [5, 10, 20, 50]:
    top = ordre[:int(len(ordre) * k / 100)]
    taux[f"top {k} %"] = round(float(y_test[top].mean()), 3)
print("\nTaux moyen :", round(float(y_test.mean()), 3), "|", MODELE.upper(), ":", taux)