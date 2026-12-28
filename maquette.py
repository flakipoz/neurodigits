# MAQUETTE : toutes les valeurs "prédit", "confiance", "précision"... sont FAUSSES.
# Elles seront remplacées plus tard par les vraies (réseau + base SQLite).
import random

import matplotlib.pyplot as plt
import streamlit as st
from sklearn.datasets import load_digits

digits = load_digits()

st.title("NeuroDigits")
st.caption("Maquette : les résultats affichés sont inventés")

# --- Choix d'une image ---
n = st.number_input("Image n°", min_value=0, max_value=len(digits.images) - 1, value=100)

# --- Fausse prédiction (à remplacer par le réseau) ---
reponse = int(digits.target[n])
random.seed(n)                       # même image -> même fausse prédiction
predit = reponse if random.random() < 0.95 else random.randint(0, 9)
confiance = random.randint(60, 99)

colonne_image, colonne_texte = st.columns(2)

with colonne_image:
    fig, ax = plt.subplots(figsize=(2.5, 2.5))
    ax.imshow(digits.images[n], cmap="gray_r")
    ax.axis("off")
    st.pyplot(fig)

with colonne_texte:
    st.metric("Chiffre prédit", predit)
    st.metric("Bonne réponse", reponse)
    if predit == reponse:
        st.success("Correct")
    else:
        st.error("Erreur")
    st.write("Confiance :", confiance, "%")

# --- Statistiques (fausses) ---
st.header("Statistiques")
st.metric("Précision sur le jeu de test", "95 %")
st.write("Chiffres les plus confondus : 8 pris pour 1, 9 pris pour 4 (exemple)")
st.write("Ici viendront la matrice de confusion et la courbe de perte.")
