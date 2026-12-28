from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

digits = load_digits()

# X : les images, une ligne de 64 pixels par image
# y : les étiquettes (les bonnes réponses, de 0 à 9)
X = digits.data / 16    # pixels entre 0 et 1 au lieu de 0 à 16
y = digits.target

# 80 % pour entraîner, 20 % mis de côté pour tester
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("entraînement :", len(X_train), "images")
print("test :", len(X_test), "images")
print("une image :", X_train[0].shape, "valeurs, min", X_train[0].min(), "max", X_train[0].max())
