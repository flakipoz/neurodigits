# Compare mon réseau NumPy à scikit-learn, la bibliothèque de référence.
# Mêmes images, même découpage, aucun dessin ajouté : la comparaison est équitable.
# Chaque modèle est entraîné 5 fois avec des graines différentes (moyenne et écart-type).
# Les réglages ont été choisis en regardant seulement la validation.
# Écrit avec l'aide de Claude (à indiquer dans le rapport).
import time
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

import modele
from donnees import X_train, y_train, X_val, y_val, X_test, y_test

warnings.filterwarnings("ignore", category=ConvergenceWarning)
GRAINES = range(5)


def regression_numpy(graine):
    """Version 1 du projet : 64 -> 10 directement, descente de gradient sur tout le lot."""
    W, b = np.zeros((10, 64)), np.zeros(10)
    Y = np.eye(10)[y_train]
    for _ in range(500):
        P = modele.softmax(X_train @ W.T + b)
        W -= 0.5 * (P - Y).T @ X_train / len(X_train)
        b -= 0.5 * (P - Y).mean(axis=0)
    return lambda X: (X @ W.T + b).argmax(axis=1)


def reseau_numpy(graine):
    """Version 2 : 64 -> 32 (ReLU) -> 10, mêmes réglages que entrainer.py."""
    p = modele.initialiser(graine=graine)
    rng = np.random.default_rng(graine)
    for _ in range(200):
        ordre = rng.permutation(len(X_train))
        for debut in range(0, len(ordre), 32):
            lot = ordre[debut:debut + 32]
            P, memoire = modele.propagation_avant(X_train[lot], p)
            g = modele.retropropagation(P, y_train[lot], memoire, p)
            for nom in p:
                p[nom] -= 0.1 * g[nom]
    return lambda X: modele.predire(X, p).argmax(axis=1)


def sklearn_modele(construire):
    def entrainer(graine):
        m = construire(graine).fit(X_train, y_train)
        return m.predict
    return entrainer


MODELES = {
    "Régression NumPy (v1, la mienne)": regression_numpy,
    "Réseau NumPy 64-32-10 (v2, le mien)": reseau_numpy,
    "scikit-learn LogisticRegression": sklearn_modele(
        lambda g: LogisticRegression(max_iter=2000)),
    "scikit-learn MLP, mêmes réglages que le mien": sklearn_modele(
        lambda g: MLPClassifier(hidden_layer_sizes=(32,), solver="sgd", momentum=0,
                                learning_rate_init=0.1, batch_size=32, alpha=0,
                                max_iter=200, tol=0, n_iter_no_change=10**6,
                                random_state=g)),
    "scikit-learn MLP, réglages par défaut (Adam)": sklearn_modele(
        lambda g: MLPClassifier(hidden_layer_sizes=(32,), max_iter=1000, random_state=g)),
}


def mesurer():
    resultats = {}
    for nom, entrainer in MODELES.items():
        val, test, durees = [], [], []
        for g in GRAINES:
            debut = time.perf_counter()
            predire = entrainer(g)
            durees.append(time.perf_counter() - debut)
            val.append((predire(X_val) == y_val).mean())
            test.append((predire(X_test) == y_test).mean())
        resultats[nom] = (np.array(val), np.array(test), np.median(durees))
        print(f"{nom:47s} validation {np.mean(val):.1%} ± {np.std(val):.1%}   "
              f"test {np.mean(test):.1%} ± {np.std(test):.1%}   {np.median(durees):.2f} s")
    return resultats


def validation_croisee():
    """Le test ne contient que 360 images : une image = 0,28 point.
    Pour savoir si la couche cachée aide vraiment, on refait la comparaison v1 / v2
    sur 10 découpages différents des 1437 images hors test (2 fois 5 parts)."""
    from sklearn.model_selection import StratifiedKFold
    from donnees import X, y, id_test
    hors_test = np.setdiff1d(np.arange(len(y)), id_test)
    Xa, ya = X[hors_test], y[hors_test]
    global X_train, y_train
    sauvegarde = X_train, y_train
    v1, v2 = [], []
    for repetition in range(2):
        parts = StratifiedKFold(5, shuffle=True, random_state=repetition)
        for appr, eval_ in parts.split(Xa, ya):
            X_train, y_train = Xa[appr], ya[appr]
            v1.append((regression_numpy(0)(Xa[eval_]) == ya[eval_]).mean())
            v2.append((reseau_numpy(0)(Xa[eval_]) == ya[eval_]).mean())
    X_train, y_train = sauvegarde
    v1, v2 = np.array(v1), np.array(v2)
    print(f"\nValidation croisée (10 découpages) : v1 {v1.mean():.1%} ± {v1.std():.1%}, "
          f"v2 {v2.mean():.1%} ± {v2.std():.1%}, v2 meilleure dans {(v2 > v1).sum()} cas sur 10")
    return v1, v2


if __name__ == "__main__":
    mesurer()
    validation_croisee()
