# Évaluation finale : le jeu de test n'a servi à RIEN pendant l'entraînement
# ni pour choisir les réglages. On le regarde une seule fois, ici, à la fin.
# Mesure aussi le réseau sur les dessins mis de côté pour le test (s'il y en a).
# Écrit avec l'aide de Claude (à indiquer dans le rapport).
import sqlite3

import numpy as np

import modele
from base import charger_dessins
from donnees import X_test, y_test

p = modele.charger()
reussite = (modele.predire(X_test, p).argmax(axis=1) == y_test).mean()
print(f"précision sur le test (360 images jamais vues) : {reussite:.1%}")

connexion = sqlite3.connect("neurodigits.db")
connexion.execute(
    "UPDATE entrainements SET precision_test = ? WHERE id = (SELECT MAX(id) FROM entrainements)",
    (float(reussite),),
)
connexion.commit()
connexion.close()

dessins_test = charger_dessins("test")
if dessins_test:
    X_d = np.array([pixels for pixels, label in dessins_test]) / 16
    y_d = np.array([label for pixels, label in dessins_test])
    r = (modele.predire(X_d, p).argmax(axis=1) == y_d).mean()
    print(f"précision sur tes dessins de test ({len(y_d)} dessins) : {r:.1%}")
else:
    print("pas encore de dessins mis de côté pour le test (case à cocher dans l'application)")
