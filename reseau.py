import numpy as np
from donnees import X_train, y_train

rng = np.random.default_rng(42)
W = rng.normal(0, 0.01, (10, 64))
b = np.zeros(10)

x = X_train[0]
scores = W @ x + b

print(scores)
print("prédit :", scores.argmax())
print("réponse :", y_train[0])