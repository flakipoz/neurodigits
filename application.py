# Application : on dessine un chiffre, le réseau le reconnaît.
# Écrit avec l'aide de Claude (à indiquer dans le rapport).
# Lancer avec : python -m streamlit run application.py
import base64
import io
import json
import subprocess
import sys

import numpy as np
import streamlit as st
from PIL import Image

import interface
import modele
import statistiques
from base import charger_dessins, connecter, enregistrer_dessin
from pile import Pile

st.set_page_config(page_title="NeuroDigits", page_icon="✏️", layout="wide")
interface.style()


def preparer(image_url):
    """Transforme le dessin 280x280 en image 8x8, comme celles du jeu digits."""
    octets = base64.b64decode(image_url.split(",")[1])
    dessin = Image.open(io.BytesIO(octets)).getchannel("A")  # 0 = vide, 255 = trait
    boite = dessin.getbbox()                  # le rectangle qui entoure le chiffre
    if boite is None:
        return None
    chiffre = dessin.crop(boite)

    # On agrandit ou réduit le chiffre pour qu'il tienne dans 32x32, au centre
    echelle = 32 / max(chiffre.size)
    taille = [max(1, round(c * echelle)) for c in chiffre.size]
    chiffre = chiffre.resize(taille)
    carre = Image.new("L", (32, 32), 0)
    carre.paste(chiffre, ((32 - taille[0]) // 2, (32 - taille[1]) // 2))

    # Chaque bloc de 4x4 devient une case de 0 à 16
    noirs = (np.array(carre) > 127).astype(float)
    return noirs.reshape(8, 4, 8, 4).sum(axis=(1, 3))


interface.entete()
try:
    parametres = modele.charger()         # les poids appris par entrainer.py
except (FileNotFoundError, KeyError):     # pas de poids, ou poids de l'ancien réseau
    st.error("Pas de réseau entraîné : lance d'abord  python entrainer.py")
    st.stop()

# --- La pile garde l'image du dessin après chaque trait ---
if "pile" not in st.session_state:        # créée une seule fois
    st.session_state["pile"] = Pile()
    st.session_state["version"] = 0
pile = st.session_state["pile"]


def nouveau_trait():
    dessin = st.session_state["dessin"].image
    if dessin is None:                    # bouton Effacer : on vide la pile
        while not pile.est_vide():
            pile.depiler()
    else:
        pile.empiler(dessin)


def annuler():
    if not pile.est_vide():
        pile.depiler()
        st.session_state["version"] += 1  # la case noire doit redessiner


atelier, carnet, mesures = st.tabs(["Atelier", "Carnet", "Mesures"])

# ==================== Atelier : dessiner et reconnaître ====================
with atelier:
    colonne_dessin, colonne_reponse = st.columns([5, 6], gap="medium")

    with colonne_dessin, st.container(key="ardoise"):
        interface.zone_dessin(key="dessin", on_image_change=nouveau_trait,
                              data={"image": pile.sommet(), "version": st.session_state["version"]})
        st.button("Annuler le dernier trait", on_click=annuler, width="stretch")

    courant = pile.sommet()                   # le dessin actuel
    image = preparer(courant) if courant else None
    p = None
    if image is not None:
        x = image.flatten() / 16              # 64 nombres entre 0 et 1
        P, (_, _, A1) = modele.propagation_avant(x[None, :], parametres)  # même calcul qu'à l'entraînement
        p, cachee = P[0], A1[0]               # 10 probabilités, 32 neurones cachés
        predit = int(p.argmax())

    with colonne_reponse, st.container(key="verdict"):
        interface.verdict(p)

        # --- Correction par l'utilisateur ---
        if p is None:
            pass
        elif st.session_state.get("enregistre") == courant:
            st.success("Dessin enregistré. Efface pour en faire un autre.")
        else:
            bon = st.selectbox("Si c'est faux, quel était le chiffre ?", range(10),
                               index=None, placeholder="Choisis le bon chiffre")
            pour_test = st.checkbox("Garder ce dessin pour mesurer le réseau (il ne l'apprendra pas)")
            gauche_b, droite_b = st.columns(2)
            juste = gauche_b.button("C'est juste", type="primary", width="stretch")
            faux = droite_b.button("Faux, enregistrer", disabled=bon is None, width="stretch")
            if juste or faux:
                pixels = [int(v) for v in image.flatten()]
                enregistrer_dessin(pixels, predit, predit if juste else bon,
                                   "test" if pour_test else "entrainement")
                st.session_state["enregistre"] = courant
                st.rerun()

    # --- Dans la tête du réseau ---
    if p is not None:
        st.html("<div class='carte'>"
                + interface.titre("Dans la tête du réseau",
                                  "Regarde le calcul avancer : les pixels, puis les neurones cachés, puis les chiffres.")
                + interface.reseau(x, cachee, p, parametres["W1"], parametres["W2"]) + "</div>")

        k = int(cachee.argmax())              # le neurone caché le plus allumé
        gauche, droite = st.columns(2, gap="medium")
        gauche.html(
            "<div class='carte'>"
            + interface.titre("Ce que le réseau voit",
                              "Ton dessin réduit à 8 × 8, et le neurone caché le plus actif.")
            + "<div class='duo'><figure>" + interface.grille(image)
            + "<figcaption>ton dessin en 8 × 8</figcaption></figure><figure>"
            + interface.grille(parametres["W1"][k], divergente=True)
            + f"<figcaption>neurone n°{k} : bleu l'allume, corail l'éteint</figcaption></figure></div></div>")
        droite.html(
            "<div class='carte'>"
            + interface.titre("Les 32 neurones cachés",
                              "Plus la colonne est haute, plus le neurone est actif. Survole-la.")
            + interface.colonnes(cachee, [f"neurone n°{j} : {v:.2f}" for j, v in enumerate(cachee)],
                                 "n°0", "n°31")
            + "</div>")

# ==================== Carnet : les dessins gardés dans la base ====================
with carnet:
    connexion = connecter()
    lignes = connexion.execute(
        "SELECT pixels_json, predit, label, jeu FROM dessins ORDER BY id DESC"
    ).fetchall()
    connexion.close()
    if not lignes:
        st.info("Aucun dessin pour l'instant. Dessine dans l'atelier, puis valide ou corrige la réponse.")
    else:
        interface.carnet([(json.loads(pixels), dit, label, jeu) for pixels, dit, label, jeu in lignes])

# ==================== Mesures : réentraîner et statistiques SQL ====================
with mesures:
    st.html(f"""<div class='tuiles'>
      <div class='carte tuile'><b>{len(charger_dessins('entrainement'))}</b><span>dessins pour apprendre</span></div>
      <div class='carte tuile'><b>{len(charger_dessins('test'))}</b><span>dessins mis de côté pour mesurer</span></div>
    </div>""")

    # --- Réapprendre avec les dessins enregistrés ---
    if st.button("Réentraîner le réseau", type="primary"):
        with st.spinner("Le réseau apprend..."):
            fin = subprocess.run([sys.executable, "entrainer.py"])
        if fin.returncode == 0:
            st.success("Réseau réentraîné. Efface et redessine pour voir la différence.")
        else:
            st.error("L'entraînement a échoué : regarde le terminal.")

    # --- Statistiques calculées en SQL (statistiques.py) ---
    cartes = [("Réussite par chiffre sur la validation", statistiques.PAR_CHIFFRE),
              ("Confusions les plus fréquentes", statistiques.CONFUSIONS),
              ("Confiance quand il a raison ou tort", statistiques.CONFIANCE),
              ("Historique des entraînements", statistiques.HISTORIQUE)]
    cote = st.columns(2, gap="medium")
    for n, (titre, requete) in enumerate(cartes):
        noms, lignes = statistiques.lancer(requete)
        place = cote[n] if n < 2 else st     # 2 petits tableaux côte à côte, puis pleine largeur
        place.html("<div class='carte'>" + interface.titre(titre)
                         + interface.tableau(noms, lignes) + "</div>")
