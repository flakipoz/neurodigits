# Enregistre et relit les dessins de l'utilisateur dans la base SQLite.
# Écrit avec l'aide de Claude (à indiquer dans le rapport).
import json
import sqlite3


def connecter():
    connexion = sqlite3.connect("neurodigits.db")
    connexion.execute("""
        CREATE TABLE IF NOT EXISTS dessins (
            id          INTEGER PRIMARY KEY,
            pixels_json TEXT    NOT NULL,
            predit      INTEGER NOT NULL CHECK (predit BETWEEN 0 AND 9),
            label       INTEGER NOT NULL CHECK (label BETWEEN 0 AND 9),
            created_at  TEXT    NOT NULL DEFAULT CURRENT_TIMESTAMP
        )
    """)
    return connexion


def enregistrer_dessin(pixels, predit, label):
    connexion = connecter()
    connexion.execute(
        "INSERT INTO dessins (pixels_json, predit, label) VALUES (?, ?, ?)",
        (json.dumps(pixels), predit, label),
    )
    connexion.commit()
    connexion.close()


def charger_dessins():
    connexion = connecter()
    lignes = connexion.execute("SELECT pixels_json, label FROM dessins").fetchall()
    connexion.close()
    return [(json.loads(pixels), label) for pixels, label in lignes]
