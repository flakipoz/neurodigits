# NeuroDigits

Dessine un chiffre de 0 à 9, un réseau de neurones essaie de le reconnaître. S'il se trompe, tu le corriges et il réapprend.

> Projet de Terminale NSI (décembre 2026 – février 2027). 🚧 En cours.

**Problématique :** comment combiner des calculs matriciels, un algorithme d'apprentissage et une base relationnelle pour reconnaître des chiffres et mesurer les performances du programme ?

## Pourquoi ce projet

J'ai voulu mélanger mes deux spécialités, les maths et la NSI. Comme je fais aussi maths expertes, je connais les matrices, et un réseau de neurones, c'est en grande partie des calculs de matrices. Ce qui me passionne, c'est de mélanger le code et les maths.

## Ce que fait l'application

- Reconnaît un chiffre dessiné à la souris et affiche sa confiance.
- Montre ce que le réseau « voit » (l'image réduite en 8 × 8), les poids du chiffre choisi et les 10 probabilités.
- Annule le dernier trait (avec une pile).
- Enregistre les corrections dans une base SQLite et permet de réentraîner le réseau.

## Lancer le projet

Il faut Python 3.12.

```
pip install -r requirements.txt
python creer_base.py
python entrainer.py
python -m streamlit run application.py
```

## Comment ça marche

```
dessin 280×280 → image 8×8 → 64 nombres → W @ x + b → softmax → 10 probabilités
```

- **Données :** les 1797 images de chiffres de scikit-learn, réparties en entraînement (1077), validation (360) et test (360).
- **Réseau actuel :** 64 entrées, 10 sorties, programmé avec NumPy.
- **Apprentissage :** descente de gradient, 500 passages sur les images d'entraînement.
- **Résultat :** 95,6 % de bonnes réponses sur la validation. Le test est gardé pour la fin.

**Limite :** les chiffres dessinés à la main sont moins bien reconnus que ceux du jeu de données, car le réseau n'a pas appris avec des dessins comme les nôtres. Les corrections servent à réduire cet écart ; l'amélioration reste à mesurer.

## Les fichiers

| Fichier | Rôle |
|---|---|
| `application.py` | l'interface de dessin |
| `entrainer.py` | entraîne le réseau et enregistre ses poids |
| `donnees.py` | charge et sépare les images |
| `base.py` | enregistre et relit les dessins corrigés |
| `pile.py` | la classe `Pile` |
| `creer_base.py` | crée la base SQLite |
| `explorer.py`, `reseau.py` | exercices de découverte |
| `maquette.py` | première maquette de l'écran (résultats inventés) |

## Base de données

| Table | Contenu | État |
|---|---|---|
| `images` | pixels, chiffre attendu, ensemble | remplie |
| `dessins` | pixels, réponse du réseau, bon chiffre, date | utilisée par l'application |
| `entrainements` | réglages et précision | à utiliser |
| `predictions` | chiffre prédit et confiance | à utiliser |

## À faire

- [ ] Ajouter l'ensemble de validation dans la base et suivre le schéma du cahier des charges
- [ ] Réseau avec une couche cachée de 32 neurones (ReLU) et rétropropagation
- [ ] Enregistrer les prédictions et les expériences
- [ ] Statistiques SQL : erreurs par chiffre, confusions les plus fréquentes
- [ ] Courbes de perte et de réussite

## Usage de l'IA

Le projet est réalisé avec Claude (IA). Claude a écrit la plus grande partie du code actuel, dont le réseau (`entrainer.py`), l'application (avec la zone de dessin en JavaScript), la base et la maquette. La classe `Pile`, `reseau.py` et les exercices de départ ont été faits en étant guidé pas à pas. Mon objectif est de comprendre chaque ligne et de pouvoir l'expliquer.

## Auteur

**flakipoz** : projet, dépôt GitHub, essais, et apprentissage du code avec l'aide de l'IA.

## Et après

Mon but, c'est de comprendre comment marche un réseau de neurones, pour ensuite créer d'autres systèmes, pour moi et pour la communauté. Par exemple, un panel qui intègre directement un réseau de neurones capable de répondre à des questions simples.
