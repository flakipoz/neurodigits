# NeuroDigits

Un réseau de neurones qui reconnaît des chiffres manuscrits (de 0 à 9), avec une base SQL qui enregistre les images et les prédictions.

> Projet de Terminale NSI réalisé en binôme (décembre 2026 – février 2027).
> 🚧 En cours : un premier réseau simple (64 → 10) reconnaît les chiffres dessinés dans l'application. Le réseau à couche cachée est la prochaine étape.

## Pourquoi ce projet

J'ai voulu mélanger mes deux spécialités, les maths et la NSI. Comme je fais aussi maths expertes, je connais les matrices, et un réseau de neurones, c'est en grande partie des calculs de matrices. Ce qui me passionne, c'est de mélanger le code et les maths.

## Ce que fait NeuroDigits

Le programme charge des images de chiffres depuis une base SQLite, le réseau de neurones devine de quel chiffre il s'agit, puis le résultat est enregistré dans la base. L'interface affiche le chiffre proposé, la bonne réponse et des statistiques pour étudier les erreurs du réseau (par exemple, quels chiffres il confond le plus souvent).

Le réseau prévu : 64 entrées (les pixels d'une image 8×8), une couche cachée de 32 neurones avec ReLU, et 10 sorties avec softmax. Il sera programmé à la main avec NumPy, entraîné par descente de gradient.

## Où en est le projet

- [x] Explorer les données : les 1797 images de chiffres de scikit-learn, en 8×8 pixels (`explorer.py`)
- [x] Préparer les données : entraînement (1077), validation (360) et test (360) (`donnees.py`)
- [x] Créer la base SQLite : images, entraînements et prédictions (`creer_base.py`)
- [x] Réseau simple 64 → 10, entraîné par descente de gradient : 95,6 % sur la validation (`entrainer.py`)
- [x] Application de dessin avec correction des erreurs et réentraînement (`application.py`, `base.py`)
- [x] Structure de données : une pile (classe `Pile`) pour annuler le dernier trait (`pile.py`)
- [ ] Ajouter la validation dans la base et adapter le schéma au cahier des charges
- [ ] Réseau à couche cachée de 32 neurones (ReLU) et rétropropagation
- [ ] Enregistrer les prédictions et les expériences dans la base
- [ ] Statistiques SQL : erreurs par chiffre, confusions les plus fréquentes

Les dessins faits à la main sont moins bien reconnus que les images du jeu de données.

## Contributions

- **flakipoz** : mise en place du dépôt, exploration et préparation des données, conception et création de la base SQLite, maquette de l'interface Streamlit, documentation.

## La difficulté principale

Faire comprendre au réseau ce qui a été dessiné. Un 1 mal fait peut par exemple être confondu avec un 7. La solution : l'entraîner avec plus d'images, en particulier celles sur lesquelles il se trompe.

## Usage de l'IA

Le projet est fait avec l'aide de l'IA (Claude). Claude a écrit la plus grande partie du code actuel : `donnees.py`, `creer_base.py`, `maquette.py`, `entrainer.py`, `application.py` (dont la zone de dessin en JavaScript), `base.py`, et a guidé l'écriture de `explorer.py`, `reseau.py` et `pile.py`. Je l'utilise pour avancer, mais mon objectif est de comprendre chaque ligne du code et de pouvoir l'expliquer.

## Et après

Mon but, c'est de comprendre comment marche un réseau de neurones, pour ensuite créer d'autres systèmes, pour moi et pour la communauté. Par exemple, un panel qui intègre directement un réseau de neurones capable de répondre à des questions simples.

## Lancer le projet

```
pip install -r requirements.txt
python creer_base.py
python entrainer.py
python -m streamlit run application.py
```
