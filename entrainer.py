# Entraîne le réseau simple (64 entrées -> 10 sorties) et enregistre ses poids.
# Écrit avec l'aide de Claude (à indiquer dans le rapport).
import numpy as np

from base import charger_dessins
from donnees import X_train, y_train, X_val, y_val

# On ajoute les dessins corrigés à l'entraînement (jamais à la validation ni au test)
dessins = charger_dessins()
if dessins:
    X_dessins = np.array([pixels for pixels, label in dessins]) / 16
    y_dessins = np.array([label for pixels, label in dessins])
    # chaque dessin est répété 10 fois pour peser face aux 1077 images
    X_train = np.vstack([X_train, np.repeat(X_dessins, 10, axis=0)])
    y_train = np.concatenate([y_train, np.repeat(y_dessins, 10)])
print(len(dessins), "dessins ajoutés")


def softmax(scores):
    # Transforme les scores en probabilités (une ligne par image, total = 1)
    e = np.exp(scores - scores.max(axis=1, keepdims=True))  # évite les nombres géants
    return e / e.sum(axis=1, keepdims=True)


W = np.zeros((10, 64))              # les poids : 10 chiffres x 64 cases
b = np.zeros(10)                    # les biais
reponses = np.eye(10)[y_train]      # le chiffre 2 devient [0,0,1,0,0,0,0,0,0,0]
taux = 0.5                          # taille de chaque correction

for epoque in range(1, 501):
    p = softmax(X_train @ W.T + b)              # 1. le réseau devine
    erreur = p - reponses                       # 2. écart avec la bonne réponse
    W -= taux * erreur.T @ X_train / len(X_train)   # 3. corrige les poids
    b -= taux * erreur.mean(axis=0)                 #    et les biais

    if epoque % 100 == 0:
        perte = -np.log(p[range(len(y_train)), y_train]).mean()
        reussite = ((X_val @ W.T + b).argmax(axis=1) == y_val).mean()
        print(f"époque {epoque} : perte {perte:.3f}, validation {reussite:.1%}")

np.savez("poids.npz", W=W, b=b)
print("poids enregistrés dans poids.npz")
