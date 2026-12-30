# Le réseau de neurones : 64 entrées -> 32 neurones cachés (ReLU) -> 10 sorties (softmax).
# Tout est écrit avec NumPy, sans bibliothèque d'apprentissage automatique.
# Ce fichier est utilisé à la fois par entrainer.py et par application.py,
# pour être sûr que le réseau calcule exactement la même chose dans les deux.
# Écrit avec l'aide de Claude (à indiquer dans le rapport).
import numpy as np


def initialiser(n_entrees=64, n_caches=32, n_sorties=10, graine=0):
    """Crée des poids au hasard et des biais à zéro.

    Initialisation de He : écart-type sqrt(2 / nombre d'entrées). Avec ReLU,
    ça garde des valeurs ni trop petites ni trop grandes d'une couche à l'autre.
    """
    rng = np.random.default_rng(graine)
    return {
        "W1": rng.normal(0, np.sqrt(2 / n_entrees), (n_caches, n_entrees)),
        "b1": np.zeros(n_caches),
        "W2": rng.normal(0, np.sqrt(2 / n_caches), (n_sorties, n_caches)),
        "b2": np.zeros(n_sorties),
    }


def relu(z):
    return np.maximum(z, 0)


def softmax(z):
    """Transforme les scores en probabilités (une ligne par image, total = 1)."""
    e = np.exp(z - z.max(axis=1, keepdims=True))  # on retire le max : évite exp(1000)
    return e / e.sum(axis=1, keepdims=True)


def propagation_avant(X, p):
    """X : une image par ligne (64 valeurs entre 0 et 1).

    Renvoie les probabilités (une ligne de 10 par image) et ce qu'il faut garder
    pour la rétropropagation.
    """
    Z1 = X @ p["W1"].T + p["b1"]   # (n, 32) : scores de la couche cachée
    A1 = relu(Z1)                  # (n, 32) : on garde seulement le positif
    Z2 = A1 @ p["W2"].T + p["b2"]  # (n, 10) : scores des 10 chiffres
    P = softmax(Z2)                # (n, 10) : probabilités
    return P, (X, Z1, A1)


def perte(P, y):
    """Entropie croisée : moyenne de -log(probabilité donnée au bon chiffre)."""
    return -np.log(P[np.arange(len(y)), y] + 1e-12).mean()


def retropropagation(P, y, memoire, p):
    """Calcule la pente de la perte par rapport à chaque poids (les gradients)."""
    X, Z1, A1 = memoire
    n = len(y)
    Y = np.eye(P.shape[1])[y]          # le chiffre 2 devient [0,0,1,0,0,0,0,0,0,0]

    dZ2 = (P - Y) / n                  # softmax + entropie croisée : la pente est P - Y
    dW2 = dZ2.T @ A1                   # (10, 32)
    db2 = dZ2.sum(axis=0)              # (10,)

    dA1 = dZ2 @ p["W2"]                # on renvoie l'erreur vers la couche cachée
    dZ1 = dA1 * (Z1 > 0)               # ReLU laisse passer la pente seulement là où Z1 > 0
    dW1 = dZ1.T @ X                    # (32, 64)
    db1 = dZ1.sum(axis=0)              # (32,)

    return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}


def predire(X, p):
    """Probabilités pour une ou plusieurs images."""
    P, _ = propagation_avant(np.atleast_2d(X), p)
    return P


def sauver(p, fichier="poids.npz"):
    np.savez(fichier, **p)


def charger(fichier="poids.npz"):
    donnees = np.load(fichier)
    return {nom: donnees[nom] for nom in ("W1", "b1", "W2", "b2")}
