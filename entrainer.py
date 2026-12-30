# Entraîne le réseau 64 -> 32 (ReLU) -> 10 et enregistre ses poids.
# Chaque entraînement est noté dans la table entrainements, et ses réponses
# sur la validation dans la table predictions (pour les statistiques SQL).
# Écrit avec l'aide de Claude (à indiquer dans le rapport).
import sqlite3
from datetime import datetime

import numpy as np

import modele
from base import charger_dessins
from donnees import X_train, y_train, X_val, y_val, id_val

NB_NEURONES = 32     # taille de la couche cachée
TAUX = 0.1           # taille de chaque correction des poids
EPOQUES = 200        # nombre de passages sur toutes les images d'entraînement
TAILLE_LOT = 32      # nombre d'images regardées avant chaque correction
GRAINE = 0           # même graine = même résultat à chaque lancement

# On ajoute les dessins corrigés à l'entraînement (jamais à la validation ni au test)
dessins = charger_dessins("entrainement")
if dessins:
    X_dessins = np.array([pixels for pixels, label in dessins]) / 16
    y_dessins = np.array([label for pixels, label in dessins])
    # chaque dessin est répété 10 fois pour peser face aux 1077 images
    X_train = np.vstack([X_train, np.repeat(X_dessins, 10, axis=0)])
    y_train = np.concatenate([y_train, np.repeat(y_dessins, 10)])
print(len(dessins), "dessins ajoutés")


def precision(X, y, p):
    return (modele.predire(X, p).argmax(axis=1) == y).mean()


p = modele.initialiser(n_caches=NB_NEURONES, graine=GRAINE)
rng = np.random.default_rng(GRAINE)
historique = {"perte": [], "entrainement": [], "validation": []}

for epoque in range(1, EPOQUES + 1):
    ordre = rng.permutation(len(X_train))          # on mélange les images à chaque époque
    for debut in range(0, len(ordre), TAILLE_LOT):
        lot = ordre[debut:debut + TAILLE_LOT]
        P, memoire = modele.propagation_avant(X_train[lot], p)      # 1. le réseau devine
        gradients = modele.retropropagation(P, y_train[lot], memoire, p)  # 2. les pentes
        for nom in p:
            p[nom] -= TAUX * gradients[nom]        # 3. on corrige dans le sens qui baisse la perte

    P, _ = modele.propagation_avant(X_train, p)
    historique["perte"].append(modele.perte(P, y_train))
    historique["entrainement"].append((P.argmax(axis=1) == y_train).mean())
    historique["validation"].append(precision(X_val, y_val, p))
    if epoque % 50 == 0:
        print(f"époque {epoque} : perte {historique['perte'][-1]:.3f}, "
              f"validation {historique['validation'][-1]:.1%}")

modele.sauver(p)
np.savez("historique.npz", **{nom: np.array(v) for nom, v in historique.items()})
print("poids enregistrés dans poids.npz")

# --- On note l'entraînement et ses réponses sur la validation dans la base ---
P_val = modele.predire(X_val, p)
connexion = sqlite3.connect("neurodigits.db")
curseur = connexion.execute(
    """INSERT INTO entrainements
       (date, nb_neurones, taux, epoques, nb_dessins, perte_finale, precision_validation)
       VALUES (?, ?, ?, ?, ?, ?, ?)""",
    (datetime.now().isoformat(timespec="seconds"), NB_NEURONES, TAUX, EPOQUES,
     len(dessins), float(historique["perte"][-1]), float(historique["validation"][-1])),
)
numero = curseur.lastrowid
connexion.executemany(
    "INSERT INTO predictions (image_id, entrainement_id, predit, confiance) VALUES (?, ?, ?, ?)",
    [(int(i), numero, int(ligne.argmax()), float(ligne.max())) for i, ligne in zip(id_val, P_val)],
)
connexion.commit()
connexion.close()
print(f"entraînement n°{numero} enregistré dans la base")
