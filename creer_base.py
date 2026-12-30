# Crée (ou recrée) les tables du jeu de données, des entraînements et des prédictions.
# La table des dessins n'est pas touchée : tes corrections sont gardées.
import sqlite3

import numpy as np

from donnees import digits, id_train, id_val, id_test

FICHIER = "neurodigits.db"

SCHEMA = """
DROP TABLE IF EXISTS predictions;
DROP TABLE IF EXISTS entrainements;
DROP TABLE IF EXISTS images;

CREATE TABLE images (
    id        INTEGER PRIMARY KEY,
    pixels    BLOB    NOT NULL,                              -- les 64 pixels (0 à 16)
    etiquette INTEGER NOT NULL CHECK (etiquette BETWEEN 0 AND 9),
    jeu       TEXT    NOT NULL CHECK (jeu IN ('entrainement', 'validation', 'test'))
);

CREATE TABLE entrainements (
    id                   INTEGER PRIMARY KEY,
    date                 TEXT    NOT NULL,
    nb_neurones          INTEGER NOT NULL,
    taux                 REAL    NOT NULL,
    epoques              INTEGER NOT NULL,
    nb_dessins           INTEGER NOT NULL DEFAULT 0,
    perte_finale         REAL,
    precision_validation REAL,
    precision_test       REAL                                -- rempli une seule fois, à la fin
);

CREATE TABLE predictions (
    id              INTEGER PRIMARY KEY,
    image_id        INTEGER NOT NULL REFERENCES images(id),
    entrainement_id INTEGER NOT NULL REFERENCES entrainements(id),
    predit          INTEGER NOT NULL CHECK (predit BETWEEN 0 AND 9),
    confiance       REAL    NOT NULL
);
"""

if __name__ == "__main__":
    # Même découpage que dans donnees.py (on réutilise ses numéros d'images)
    jeu = {int(i): "entrainement" for i in id_train}
    jeu.update({int(i): "validation" for i in id_val})
    jeu.update({int(i): "test" for i in id_test})

    connexion = sqlite3.connect(FICHIER)
    connexion.executescript(SCHEMA)

    lignes = []
    for i in range(len(digits.target)):
        pixels = digits.data[i].astype(np.uint8).tobytes()   # 64 octets
        lignes.append((i, pixels, int(digits.target[i]), jeu[i]))

    connexion.executemany(
        "INSERT INTO images (id, pixels, etiquette, jeu) VALUES (?, ?, ?, ?)", lignes
    )
    connexion.commit()
    connexion.close()

    print(len(lignes), "images enregistrées dans", FICHIER)
