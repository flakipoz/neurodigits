import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

digits = load_digits()

# X : les images, une ligne de 64 pixels par image
# y : les étiquettes (les bonnes réponses, de 0 à 9)
X = digits.data / 16    # pixels entre 0 et 1 au lieu de 0 à 16
y = digits.target

# On découpe les numéros des images (0 à 1796) plutôt que les images elles-mêmes :
# ça donne exactement le même découpage, et on sait à quelle ligne de la table
# images correspond chaque prédiction.
numeros = np.arange(len(y))

# 80 % pour entraîner, 20 % mis de côté pour tester
id_train, id_test = train_test_split(numeros, test_size=0.2, random_state=42)

# 2e coupe : on retire la validation du groupe d'entraînement
id_train, id_val = train_test_split(id_train, test_size=0.25, random_state=42)

X_train, y_train = X[id_train], y[id_train]
X_val, y_val = X[id_val], y[id_val]
X_test, y_test = X[id_test], y[id_test]

if __name__ == "__main__":
    print("entraînement :", len(X_train), "images")
    print("validation :", len(X_val), "images")
    print("test :", len(X_test), "images")
    print("une image :", X_train[0].shape, "valeurs, min", X_train[0].min(), "max", X_train[0].max())
