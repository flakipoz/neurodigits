# Application : on dessine un chiffre, le réseau le reconnaît.
# Écrit avec l'aide de Claude (à indiquer dans le rapport).
# Lancer avec : python -m streamlit run application.py
import base64
import io
import subprocess
import sys

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from PIL import Image
from pile import Pile
from base import charger_dessins, enregistrer_dessin

# --- La zone de dessin (un peu de HTML et de JavaScript) ---
HTML = """
<canvas width="280" height="280"></canvas><br>
<button>Effacer</button>
"""

CSS = """
canvas { background: black; border-radius: 8px; touch-action: none; cursor: crosshair; }
button { margin-top: 8px; padding: 6px 16px; }
"""

JS = """
export default function ({ parentElement, setStateValue, data }) {
    const canvas = parentElement.querySelector("canvas");
    const ctx = canvas.getContext("2d");

    // Si Python envoie une nouvelle "version", on redessine son image (pour Annuler)
    if (data && canvas.dataset.version !== String(data.version)) {
        canvas.dataset.version = data.version;
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        if (data.image) {
            const ancienne = new Image();
            ancienne.onload = () => ctx.drawImage(ancienne, 0, 0);
            ancienne.src = data.image;
        }
    }
    ctx.strokeStyle = "white";
    ctx.lineWidth = 22;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    let enCours = false;

    canvas.onpointerdown = (e) => {
        enCours = true;
        canvas.setPointerCapture(e.pointerId);
        ctx.beginPath();
        ctx.moveTo(e.offsetX, e.offsetY);
        ctx.lineTo(e.offsetX, e.offsetY);
        ctx.stroke();
    };
    canvas.onpointermove = (e) => {
        if (!enCours) return;
        ctx.lineTo(e.offsetX, e.offsetY);
        ctx.stroke();
    };
    canvas.onpointerup = () => {
        enCours = false;
        setStateValue("image", canvas.toDataURL());   // envoie le dessin à Python
    };
    parentElement.querySelector("button").onclick = () => {
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        setStateValue("image", null);
    };
}
"""

zone_dessin = st.components.v2.component("zone_dessin", html=HTML, css=CSS, js=JS)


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


def softmax(scores):
    e = np.exp(scores - scores.max())
    return e / e.sum()


st.title("NeuroDigits")
poids = np.load("poids.npz")              # les poids appris par entrainer.py
W, b = poids["W"], poids["b"]

st.write("Dessine un chiffre de 0 à 9, en grand.")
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


zone_dessin(key="dessin", on_image_change=nouveau_trait,
            data={"image": pile.sommet(), "version": st.session_state["version"]})
st.button("Annuler le dernier trait", on_click=annuler)

courant = pile.sommet()                   # le dessin actuel
image = preparer(courant) if courant else None

if image is not None:
    x = image.flatten() / 16              # 64 nombres entre 0 et 1
    p = softmax(W @ x + b)                # le même calcul que dans reseau.py
    predit = int(p.argmax())

    st.header(f"Je pense que c'est un {predit}")
    st.write(f"Confiance : {p[predit]:.0%}")

    # --- Correction par l'utilisateur ---
    if st.session_state.get("enregistre") == courant:
        st.success("Dessin enregistré. Efface pour en faire un autre.")
    else:
        bon = st.selectbox("Si c'est faux, quel était le chiffre ?", range(10),
                           index=None, placeholder="Choisis le bon chiffre")
        gauche_b, droite_b = st.columns(2)
        juste = gauche_b.button("C'est juste")
        faux = droite_b.button("C'est faux, enregistrer", disabled=bon is None)
        if juste or faux:
            pixels = [int(v) for v in image.flatten()]
            enregistrer_dessin(pixels, predit, predit if juste else bon)
            st.session_state["enregistre"] = courant
            st.rerun()

    st.subheader("Ce que le réseau voit, puis les poids du chiffre choisi")
    figure, (gauche, droite) = plt.subplots(1, 2, figsize=(6, 3))
    gauche.imshow(image, cmap="gray_r", vmin=0, vmax=16)
    gauche.set_title("ton dessin en 8 x 8")
    m = np.abs(W[predit]).max()           # échelle centrée : blanc = poids nul
    droite.imshow(W[predit].reshape(8, 8), cmap="bwr_r", vmin=-m, vmax=m)
    droite.set_title(f"poids du {predit} (bleu : pour)")
    gauche.axis("off")
    droite.axis("off")
    st.pyplot(figure)
    plt.close(figure)

    st.subheader("Probabilité de chaque chiffre")
    st.bar_chart({"probabilité": p})

# --- Réapprendre avec les dessins enregistrés ---
st.divider()
st.write(f"Dessins enregistrés : {len(charger_dessins())}")
if st.button("Réentraîner le réseau"):
    with st.spinner("Le réseau apprend..."):
        fin = subprocess.run([sys.executable, "entrainer.py"])
    if fin.returncode == 0:
        st.success("Réseau réentraîné. Efface et redessine pour voir la différence.")
    else:
        st.error("L'entraînement a échoué : regarde le terminal.")
