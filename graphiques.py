# Dessine les figures du README dans le dossier figures/.
# À lancer après entrainer.py : python graphiques.py
# Écrit avec l'aide de Claude (à indiquer dans le rapport).
import os

import matplotlib
matplotlib.use("Agg")                     # pas de fenêtre : on enregistre seulement
import matplotlib.pyplot as plt
import numpy as np

import modele
from donnees import X_val, y_val

OR, LAPIS, GRIS = "#b8892f", "#2a4fb8", "#8a8a8a"
os.makedirs("figures", exist_ok=True)
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})

# --- 1. Courbes d'apprentissage ---
h = np.load("historique.npz")
epoques = np.arange(1, len(h["perte"]) + 1)
fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.6))
a.plot(epoques, h["perte"], color=OR, lw=2)
a.set_yscale("log")
a.set_title("Perte (entropie croisée)")
a.set_xlabel("époque")
b.plot(epoques, h["entrainement"] * 100, color=GRIS, lw=2, label="entraînement")
b.plot(epoques, h["validation"] * 100, color=LAPIS, lw=2, label="validation")
b.set_ylim(90, 100.5)
b.set_title("Précision (%)")
b.set_xlabel("époque")
b.legend(frameon=False, loc="lower right")
fig.tight_layout()
fig.savefig("figures/courbes.png", dpi=150)
plt.close(fig)

# --- 2. Matrice de confusion sur la validation ---
p = modele.charger()
predit = modele.predire(X_val, p).argmax(axis=1)
M = np.zeros((10, 10), dtype=int)
for vrai, dit in zip(y_val, predit):
    M[vrai, dit] += 1
fig, ax = plt.subplots(figsize=(5.2, 4.6))
erreurs = M.copy()
np.fill_diagonal(erreurs, 0)
ax.imshow(erreurs, cmap="Oranges", vmin=0, vmax=max(1, erreurs.max()))
for i in range(10):
    for j in range(10):
        if M[i, j]:
            ax.text(j, i, M[i, j], ha="center", va="center", fontsize=9,
                    color=LAPIS if i == j else "black", fontweight="bold" if i != j else None)
ax.set_xticks(range(10))
ax.set_yticks(range(10))
ax.set_xlabel("chiffre prédit")
ax.set_ylabel("vrai chiffre")
ax.set_title(f"Validation : {np.trace(M)}/{M.sum()} justes")
fig.tight_layout()
fig.savefig("figures/confusion.png", dpi=150)
plt.close(fig)

# --- 3. Ce que regardent les 32 neurones cachés ---
fig, axes = plt.subplots(4, 8, figsize=(8, 4.4))
for k, ax in enumerate(axes.flat):
    w = p["W1"][k].reshape(8, 8)
    m = np.abs(w).max()
    ax.imshow(w, cmap="bwr_r", vmin=-m, vmax=m)
    ax.set_title(f"n°{k}", fontsize=8)
    ax.axis("off")
fig.suptitle("Poids d'entrée des 32 neurones cachés (bleu : le pixel allume le neurone, rouge : il l'éteint)",
             fontsize=10)
fig.tight_layout()
fig.savefig("figures/neurones.png", dpi=150)
plt.close(fig)

# --- 4. Comparaison avec scikit-learn ---
import comparer
resultats = comparer.mesurer()
noms = list(resultats)
fig, ax = plt.subplots(figsize=(10, 3.8))
y = np.arange(len(noms))
val = [resultats[n][0].mean() * 100 for n in noms]
test = [resultats[n][1].mean() * 100 for n in noms]
ax.barh(y - 0.2, val, 0.38, color=LAPIS, label="validation")
ax.barh(y + 0.2, test, 0.38, color=OR, label="test")
for yy, v, t in zip(y, val, test):
    ax.text(v + 0.05, yy - 0.2, f"{v:.1f} %", va="center", fontsize=9)
    ax.text(t + 0.05, yy + 0.2, f"{t:.1f} %", va="center", fontsize=9)
ax.set_yticks(y)
ax.set_yticklabels(noms)
ax.invert_yaxis()
ax.set_xlim(94, 99)
ax.set_xlabel("précision moyenne sur 5 graines (%)")
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.12), ncol=2)
fig.tight_layout()
fig.savefig("figures/comparaison.png", dpi=150)
plt.close(fig)

print("figures enregistrées dans figures/")
