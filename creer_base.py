import sqlite3

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

FICHIER = "neurodigits.db"

SCHEMA = """
DROP TABLE IF EXISTS predictions;
DROP TABLE IF EXISTS entrainements;
DROP TABLE IF EXISTS images;

CREATE TABLE images (
    id        INTEGER PRIMARY KEY,
    pixels    BLOB    NOT NULL,                              -- les 64 pixels (0 à 16)
    etiquette INTEGER NOT NULL CHECK (etiquette BETWEEN 0 AND 9),
    jeu       TEXT    NOT NULL CHECK (jeu IN ('entrainement', 'test'))
);

CREATE TABLE entrainements (
    id             INTEGER PRIMARY KEY,
    date           TEXT    NOT NULL,
    nb_neurones    INTEGER NOT NULL,
    taux           REAL    NOT NULL,
    epoques        INTEGER NOT NULL,
    precision_test REAL
);

CREATE TABLE predictions (
    id              INTEGER PRIMARY KEY,
    image_id        INTEGER NOT NULL REFERENCES images(id),
    entrainement_id INTEGER NOT NULL REFERENCES entrainements(id),
    predit          INTEGER NOT NULL CHECK (predit BETWEEN 0 AND 9),
    confiance       REAL    NOT NULL
);
"""

digits = load_digits()
nb = len(digits.target)

# Même séparation que dans donnees.py (même random_state)
indices_train, indices_test = train_test_split(range(nb), test_size=0.2, random_state=42)
jeu = {i: "entrainement" for i in indices_train}
jeu.update({i: "test" for i in indices_test})

connexion = sqlite3.connect(FICHIER)
connexion.executescript(SCHEMA)

lignes = []
for i in range(nb):
    pixels = digits.data[i].astype(np.uint8).tobytes()   # 64 octets
    lignes.append((i, pixels, int(digits.target[i]), jeu[i]))

connexion.executemany(
    "INSERT INTO images (id, pixels, etiquette, jeu) VALUES (?, ?, ?, ?)", lignes
)
connexion.commit()
connexion.close()

print(nb, "images enregistrées dans", FICHIER)
