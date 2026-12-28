import matplotlib.pyplot as plt
from sklearn.datasets import load_digits

digits = load_digits()

# --- Exercice 1 : afficher l'image n° n ---
n = 100
plt.imshow(digits.images[n], cmap="gray_r")
plt.title("Étiquette : " + str(digits.target[n]))
plt.savefig("image" + str(n) + ".png")   # remplace par plt.show() pour ouvrir une fenêtre

# --- Exercice 2 : compter les images de chaque chiffre ---
compteurs = [0] * 10            # [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
for chiffre in digits.target:   # on parcourt les 1797 étiquettes
    compteurs[chiffre] = compteurs[chiffre] + 1

for chiffre in range(10):
    print(chiffre, ":", compteurs[chiffre])
print("total :", sum(compteurs))
