# Statistiques calculées en SQL sur les réponses du dernier entraînement
# (table predictions, jointe à la table images pour connaître la bonne réponse).
# Utilisé par application.py, et lançable seul : python statistiques.py
# Écrit avec l'aide de Claude (à indiquer dans le rapport).
import sqlite3

FICHIER = "neurodigits.db"

# Réussite pour chaque chiffre
PAR_CHIFFRE = """
SELECT i.etiquette                            AS chiffre,
       COUNT(*)                               AS images,
       SUM(p.predit = i.etiquette)            AS justes,
       ROUND(AVG(p.predit = i.etiquette), 3)  AS reussite
FROM predictions AS p
JOIN images AS i ON i.id = p.image_id
WHERE p.entrainement_id = (SELECT MAX(id) FROM entrainements)
GROUP BY i.etiquette
ORDER BY reussite, chiffre
"""

# Les erreurs les plus fréquentes : « le vrai chiffre était X, le réseau a dit Y »
CONFUSIONS = """
SELECT i.etiquette AS vrai, p.predit AS predit, COUNT(*) AS fois
FROM predictions AS p
JOIN images AS i ON i.id = p.image_id
WHERE p.entrainement_id = (SELECT MAX(id) FROM entrainements)
  AND p.predit <> i.etiquette
GROUP BY i.etiquette, p.predit
ORDER BY fois DESC, vrai
LIMIT 5
"""

# Confiance moyenne quand le réseau a raison, et quand il a tort
CONFIANCE = """
SELECT CASE WHEN p.predit = i.etiquette THEN 'juste' ELSE 'faux' END AS reponse,
       COUNT(*)                   AS nombre,
       ROUND(AVG(p.confiance), 3) AS confiance_moyenne
FROM predictions AS p
JOIN images AS i ON i.id = p.image_id
WHERE p.entrainement_id = (SELECT MAX(id) FROM entrainements)
GROUP BY reponse
"""

# L'historique de tous les entraînements
HISTORIQUE = """
SELECT id, date, nb_neurones, epoques, nb_dessins,
       ROUND(precision_validation, 4) AS validation, precision_test AS test
FROM entrainements
ORDER BY id
"""


def lancer(requete):
    connexion = sqlite3.connect(FICHIER)
    curseur = connexion.execute(requete)
    colonnes = [c[0] for c in curseur.description]
    lignes = curseur.fetchall()
    connexion.close()
    return colonnes, lignes


def afficher(titre, requete):
    colonnes, lignes = lancer(requete)
    print(f"\n{titre}")
    print(" | ".join(colonnes))
    for ligne in lignes:
        print(" | ".join(str(v) for v in ligne))


if __name__ == "__main__":
    afficher("Réussite par chiffre (validation, dernier entraînement)", PAR_CHIFFRE)
    afficher("Confusions les plus fréquentes", CONFUSIONS)
    afficher("Confiance du réseau", CONFIANCE)
    afficher("Historique des entraînements", HISTORIQUE)
