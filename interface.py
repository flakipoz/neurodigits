# Tout ce qui sert à AFFICHER l'application (le design).
# Les calculs restent dans application.py et modele.py.
# Chaque fonction fabrique un morceau de page en HTML (du texte), puis st.html l'affiche.
# Écrit avec l'aide de Claude (à indiquer dans le rapport).
import base64
from html import escape
from pathlib import Path

import numpy as np
import streamlit as st

BLEU = (47, 59, 224)
CORAIL = (229, 83, 61)
ENCRE = (14, 18, 48)
VIDE = (238, 240, 244)

# --- La zone de dessin (un peu de HTML et de JavaScript) ---
HTML = """
<div class="ardoise">
  <canvas width="280" height="280" aria-label="Zone de dessin"></canvas>
  <div class="guide">dessine ici</div>
</div>
<button>Effacer</button>
"""

CSS = """
.ardoise { position: relative; max-width: 440px; margin: 0 auto; aspect-ratio: 1;
           border-radius: 16px; background: #0E1230; overflow: hidden; }
.ardoise::before { content: ""; position: absolute; inset: 0; pointer-events: none;
           background-image: linear-gradient(rgba(255,255,255,.09) 1px, transparent 1px),
                             linear-gradient(90deg, rgba(255,255,255,.09) 1px, transparent 1px);
           background-size: 12.5% 12.5%; }
canvas { position: relative; display: block; width: 100%; height: 100%; touch-action: none; cursor: crosshair; }
.guide { position: absolute; inset: auto 0 1rem; text-align: center; pointer-events: none;
         color: #8D93B8; font: 500 .9rem "Instrument Sans", "Segoe UI", sans-serif; transition: opacity .3s; }
.guide.cache { opacity: 0; }
button { display: block; width: 100%; max-width: 440px; margin: .8rem auto 0; padding: .65rem;
         border-radius: 12px; border: 1.5px solid #D9DCE6; background: #fff; color: #0E1230;
         font: 600 .95rem "Instrument Sans", "Segoe UI", sans-serif; cursor: pointer;
         transition: border-color .2s, transform .15s; }
button:hover { border-color: #E5533D; transform: translateY(-2px); }
button:active { transform: scale(.98); }
"""

JS = """
export default function ({ parentElement, setStateValue, data }) {
    const canvas = parentElement.querySelector("canvas");
    const guide = parentElement.querySelector(".guide");
    const ctx = canvas.getContext("2d");

    // Si Python envoie une nouvelle "version", on redessine son image (pour Annuler)
    if (data && canvas.dataset.version !== String(data.version)) {
        canvas.dataset.version = data.version;
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        guide.classList.toggle("cache", !!data.image);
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

    // La case peut être affichée plus grande que 280 pixels : on remet à l'échelle
    const point = (e) => [e.offsetX * canvas.width / canvas.clientWidth,
                          e.offsetY * canvas.height / canvas.clientHeight];

    canvas.onpointerdown = (e) => {
        enCours = true;
        guide.classList.add("cache");
        canvas.setPointerCapture(e.pointerId);
        ctx.beginPath();
        ctx.moveTo(...point(e));
        ctx.lineTo(...point(e));
        ctx.stroke();
    };
    canvas.onpointermove = (e) => {
        if (!enCours) return;
        ctx.lineTo(...point(e));
        ctx.stroke();
    };
    canvas.onpointerup = () => {
        enCours = false;
        setStateValue("image", canvas.toDataURL());   // envoie le dessin à Python
    };
    parentElement.querySelector("button").onclick = () => {
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        guide.classList.remove("cache");
        setStateValue("image", null);
    };
}
"""

zone_dessin = st.components.v2.component("zone_dessin", html=HTML, css=CSS, js=JS)


def style():
    """Charge la feuille de style."""
    css = Path(__file__).with_name("style.css").read_text(encoding="utf-8")
    st.html(f"<style>{css}</style>")


def entete():
    carres = "".join(f"<i class='{'on' if n in (1, 3, 4, 5, 7) else ''}'></i>" for n in range(9))
    st.html(f"""<div class="entete">
      <div class="marque"><div class="logo">{carres}</div><div class="nom">NeuroDigits</div></div>
      <div class="accroche">Dessine un chiffre. Un réseau de neurones écrit à la main avec NumPy
      le lit en 64 pixels et te dit ce qu'il voit.</div></div>""")


def titre(texte, aide=""):
    return f"<div class='surtitre'>{escape(texte)}</div><div class='aide'>{escape(aide)}</div>"


def verdict(p=None):
    """Le grand chiffre, la confiance et les 10 barres. p = None tant qu'on n'a rien dessiné."""
    if p is None:
        chiffre = "<div class='chiffre vide'>?</div>"
        texte = ("<div class='phrase'>J'attends ton dessin</div>"
                 "<div class='aide'>Trace un chiffre de 0 à 9, en grand.</div>")
        p, gagnant = np.zeros(10), -1
    else:
        gagnant = int(p.argmax())
        chiffre = f"<div class='chiffre'>{gagnant}</div>"
        texte = (f"<div class='phrase'>Je pense que c'est un {gagnant}</div>"
                 f"<div class='confiance'>{p[gagnant]:.0%}<small>de confiance</small></div>")
    barres = "".join(
        f"<div class='proba{' gagnant' if n == gagnant else ''}'><span>{n}</span>"
        f"<div class='piste'><div class='barre' style='width:{v:.1%};animation-delay:{n * 25}ms'></div></div>"
        f"<span>{v:.1%}</span></div>"
        for n, v in enumerate(p)
    )
    st.html(f"<div class='verdict'>{chiffre}<div>{texte}</div></div><div class='probas'>{barres}</div>")


def melange(depart, arrivee, t):
    """Couleur entre deux couleurs : t = 0 donne depart, t = 1 donne arrivee."""
    return "rgb(%d,%d,%d)" % tuple(round(a + (b - a) * t) for a, b in zip(depart, arrivee))


def image_svg(contenu, largeur, hauteur, classe, description, style_svg=""):
    """st.html efface les balises SVG (sécurité) : on transforme donc le dessin en image."""
    svg = (f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {largeur} {hauteur}' "
           f"width='{largeur}' height='{hauteur}'><style>{style_svg}</style>{contenu}</svg>")
    code = base64.b64encode(svg.encode()).decode()
    return f"<img class='{classe}' alt='{escape(description)}' src='data:image/svg+xml;base64,{code}'>"


# L'animation du schéma : en boucle de 6 secondes, les étapes s'allument l'une après l'autre.
# (le style doit être dans l'image)
STYLE_RESEAU = """
text { font: 13px Consolas, monospace; fill: #0E1230; }
.titre { font-weight: bold; font-size: 15px; }
.lien { stroke: #2F3BE0; fill: none; stroke-dasharray: 1; }
.e1, .e3, .e5 { animation-duration: 6s; animation-iteration-count: infinite; }
.e2, .e4 { animation-duration: 6s; animation-iteration-count: infinite; }
.e1 { animation-name: e1; }  .e2 { animation-name: e2; }  .e3 { animation-name: e3; }
.e4 { animation-name: e4; }  .e5 { animation-name: e5; }
@keyframes e1 { 0% {opacity:.12} 8%, 94% {opacity:1} 100% {opacity:.12} }
@keyframes e2 { 0%, 14% {stroke-dashoffset:1} 32%, 96% {stroke-dashoffset:0} 100% {stroke-dashoffset:1} }
@keyframes e3 { 0%, 28% {opacity:.12} 38%, 94% {opacity:1} 100% {opacity:.12} }
@keyframes e4 { 0%, 44% {stroke-dashoffset:1} 62%, 96% {stroke-dashoffset:0} 100% {stroke-dashoffset:1} }
@keyframes e5 { 0%, 58% {opacity:.12} 68%, 94% {opacity:1} 100% {opacity:.12} }
@media (prefers-reduced-motion: reduce) { * { animation: none !important; } }
"""


def grille(valeurs, divergente=False):
    """64 valeurs -> un dessin SVG de 8 x 8 carrés.

    Normale : du clair (0) à l'encre (16). Divergente : bleu = positif, corail = négatif.
    """
    valeurs = np.asarray(valeurs, dtype=float).reshape(64)
    maximum = np.abs(valeurs).max() or 1
    carres = ""
    for n, v in enumerate(valeurs):
        if divergente:
            couleur = melange(VIDE, BLEU if v > 0 else CORAIL, abs(v) / maximum)
        else:
            couleur = melange(VIDE, ENCRE, min(v / 16, 1))
        carres += (f"<rect x='{n % 8 * 10}' y='{n // 8 * 10}' width='9' height='9' "
                   f"rx='2' fill='{couleur}'/>")
    return image_svg(carres, 79, 79, "grille", "grille de 8 x 8 pixels")


def reseau(x, cachee, p, W1, W2):
    """Dessine le réseau : 64 pixels -> 32 neurones cachés -> 10 chiffres."""
    k = int(p.argmax())                            # la réponse du réseau
    plus_fort = cachee.max() or 1

    def entree(i):                                 # position du pixel n° i
        return 40 + i % 8 * 32, 110 + i // 8 * 32

    def cache(j):                                  # position du neurone caché n° j
        return 540, 52 + j * 13

    def sortie(n):                                 # position du chiffre n
        return 880, 62 + n * 42

    def courbe(a, b, epaisseur, opacite, classe):
        milieu = (a[0] + b[0]) / 2
        return (f"<path class='lien {classe}' pathLength='1' stroke-width='{epaisseur:.2f}' "
                f"opacity='{opacite:.2f}' d='M{a[0]},{a[1]} C{milieu},{a[1]} {milieu},{b[1]} {b[0]},{b[1]}'/>")

    # Étape 2 : des pixels vers les 12 neurones les plus actifs
    liens1 = ""
    for j in np.argsort(cachee)[::-1][:12]:
        venant = x * W1[j]                         # ce que chaque pixel apporte à ce neurone
        force = cachee[j] / plus_fort
        for i in np.argsort(venant)[::-1][:3]:
            if force > 0 and venant[i] > 0:
                depart = (entree(i)[0] + 14, entree(i)[1])
                liens1 += courbe(depart, cache(j), .6 + 2 * force, .2 + .5 * force, "e2")

    # Étape 4 : des neurones vers les chiffres (en fort : ce qui pousse vers la réponse)
    apports = cachee[:, None] * W2.T               # 32 x 10 : ce que chaque neurone ajoute à chaque score
    maximum = apports.max() or 1
    liens2 = ""
    for j in range(32):
        for n in range(10):
            force = apports[j, n] / maximum
            if force > .08:
                fort = n == k
                liens2 += courbe(cache(j), sortie(n), (.8 + 3 * force) if fort else .8,
                                 (.25 + .65 * force) if fort else .12, "e4")

    pixels = "".join(
        f"<rect x='{entree(i)[0] - 14}' y='{entree(i)[1] - 14}' width='28' height='28' rx='6' "
        f"fill='{melange((226, 229, 238), ENCRE, float(v))}'/>" for i, v in enumerate(x))
    points = "".join(
        f"<circle cx='{cache(j)[0]}' cy='{cache(j)[1]}' r='5.8' "
        f"fill='{melange((205, 208, 222), BLEU, float(v / plus_fort))}'/>" for j, v in enumerate(cachee))
    chiffres = ""
    for n, v in enumerate(p):
        cx, cy = sortie(n)
        chiffres += (f"<circle cx='{cx}' cy='{cy}' r='17' fill='{melange((226, 229, 238), BLEU, float(v))}'/>"
                     f"<text x='{cx}' y='{cy + 5}' text-anchor='middle' "
                     f"style='font-weight:bold;fill:{'#fff' if v > .5 else '#0E1230'}'>{n}</text>"
                     f"<text x='{cx + 26}' y='{cy + 5}'>{v:.0%}</text>")

    contenu = (f"<g class='e1'>{pixels}<text class='titre' x='152' y='24' text-anchor='middle'>1. les 64 pixels</text></g>"
               f"{liens1}"
               f"<g class='e3'>{points}<text class='titre' x='540' y='24' text-anchor='middle'>2. les 32 neurones</text></g>"
               f"{liens2}"
               f"<g class='e5'>{chiffres}<text class='titre' x='880' y='24' text-anchor='middle'>3. les 10 chiffres</text></g>")
    return image_svg(contenu, 970, 468, "reseau", f"schéma du réseau, réponse {k}", STYLE_RESEAU)


def colonnes(valeurs, infos, gauche, droite):
    """Petit graphique en colonnes. infos = le texte qui s'affiche au survol."""
    maximum = max(valeurs, default=0) or 1
    barres = "".join(
        f"<div title='{escape(info)}' style='height:{v / maximum:.1%};animation-delay:{n * 15}ms'></div>"
        for n, (v, info) in enumerate(zip(valeurs, infos)))
    return (f"<div class='colonnes'>{barres}</div>"
            f"<div class='legende-axe'><span>{escape(gauche)}</span><span>{escape(droite)}</span></div>")


def carnet(lignes):
    """Les dessins enregistrés : (pixels, predit, label, jeu)."""
    vignettes = ""
    for pixels, dit, label, jeu in lignes:
        etat = "juste" if dit == label else f"<span class='faux'>il avait dit {dit}</span>"
        usage = "test" if jeu == "test" else "apprend"
        vignettes += (f"<figure class='vignette'>{grille(pixels)}"
                      f"<figcaption><b>{label}</b>{etat} · {usage}</figcaption></figure>")
    st.html(f"<div class='carnet'>{vignettes}</div>")


def tableau(noms, lignes):
    """Un tableau HTML à partir du résultat d'une requête SQL."""
    entetes = "".join(f"<th>{escape(str(n))}</th>" for n in noms)
    corps = "".join(
        "<tr>" + "".join(f"<td>{'—' if v is None else escape(str(v))}</td>" for v in ligne) + "</tr>"
        for ligne in lignes)
    return f"<div class='table-scroll'><table class='mesures'><tr>{entetes}</tr>{corps}</table></div>"
