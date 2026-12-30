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
    # jeu = 'entrainement' : le dessin sert à réapprendre.
    # jeu = 'test' : le dessin est mis de côté pour mesurer le réseau sur de vrais dessins.
    colonnes = [ligne[1] for ligne in connexion.execute("PRAGMA table_info(dessins)")]
    if "jeu" not in colonnes:   # ancienne base : on ajoute la colonne sans rien perdre
        connexion.execute(
            "ALTER TABLE dessins ADD COLUMN jeu TEXT NOT NULL DEFAULT 'entrainement'"
        )
    return connexion


def enregistrer_dessin(pixels, predit, label, jeu="entrainement"):
    connexion = connecter()
    connexion.execute(
        "INSERT INTO dessins (pixels_json, predit, label, jeu) VALUES (?, ?, ?, ?)",
        (json.dumps(pixels), predit, label, jeu),
    )
    connexion.commit()
    connexion.close()


def charger_dessins(jeu="entrainement"):
    connexion = connecter()
    lignes = connexion.execute(
        "SELECT pixels_json, label FROM dessins WHERE jeu = ?", (jeu,)
    ).fetchall()
    connexion.close()
    return [(json.loads(pixels), label) for pixels, label in lignes]
