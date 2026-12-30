# Vérifie que la rétropropagation calcule les bonnes pentes.
# Idée : on bouge un poids d'un tout petit epsilon dans un sens puis dans l'autre,
# on regarde de combien la perte change, et on compare avec le gradient calculé.
# Si les deux sont presque égaux (écart relatif < 1e-6), la rétropropagation est juste.
# Écrit avec l'aide de Claude (à indiquer dans le rapport).
import numpy as np

import modele
from donnees import X_train, y_train

X, y = X_train[:20], y_train[:20]          # 20 images suffisent pour vérifier
p = modele.initialiser(graine=1)

P, memoire = modele.propagation_avant(X, p)
print(f"perte de départ : {modele.perte(P, y):.3f} (attendu vers ln 10 = {np.log(10):.3f})")
gradients = modele.retropropagation(P, y, memoire, p)

rng = np.random.default_rng(0)
eps = 1e-5
pire = 0
for nom in ("W1", "b1", "W2", "b2"):
    for _ in range(5):                     # 5 poids pris au hasard par tableau
        i = tuple(rng.integers(0, n) for n in p[nom].shape)
        ancien = p[nom][i]
        p[nom][i] = ancien + eps
        plus = modele.perte(modele.propagation_avant(X, p)[0], y)
        p[nom][i] = ancien - eps
        moins = modele.perte(modele.propagation_avant(X, p)[0], y)
        p[nom][i] = ancien
        numerique = (plus - moins) / (2 * eps)
        calcule = gradients[nom][i]
        ecart = abs(numerique - calcule) / max(1e-8, abs(numerique) + abs(calcule))
        pire = max(pire, ecart)
    print(f"{nom} : vérifié")

print(f"plus grand écart relatif : {pire:.1e}", "-> OK" if pire < 1e-6 else "-> PROBLÈME")
