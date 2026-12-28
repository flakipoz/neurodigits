# NeuroDigits

Un réseau de neurones qui reconnaît des chiffres manuscrits (de 0 à 9), avec une base SQL qui enregistre les images et les prédictions.

> Projet de Terminale NSI réalisé en binôme (décembre 2026 – février 2027).
> 🚧 En cours : les données, la base SQLite et la maquette de l'interface sont prêtes. Le réseau de neurones est la prochaine étape.

## Pourquoi ce projet

J'ai voulu mélanger mes deux spécialités, les maths et la NSI. Comme je fais aussi maths expertes, je connais les matrices, et un réseau de neurones, c'est en grande partie des calculs de matrices. Ce qui me passionne, c'est de mélanger le code et les maths.

## Ce que fait NeuroDigits

Le programme charge des images de chiffres depuis une base SQLite, le réseau de neurones devine de quel chiffre il s'agit, puis le résultat est enregistré dans la base. L'interface affiche le chiffre proposé, la bonne réponse et des statistiques pour étudier les erreurs du réseau (par exemple, quels chiffres il confond le plus souvent).

Le réseau prévu : 64 entrées (les pixels d'une image 8×8), une couche cachée de 32 neurones avec ReLU, et 10 sorties avec softmax. Il sera programmé à la main avec NumPy, entraîné par descente de gradient.

## Où en est le projet

- [x] Explorer les données : les 1797 images de chiffres de scikit-learn, en 8×8 pixels (`explorer.py`)
- [x] Préparer les données : pixels ramenés entre 0 et 1, 80 % pour l'entraînement et 20 % pour le test (`donnees.py`)
- [x] Créer la base SQLite : tables des images, des entraînements et des prédictions (`creer_base.py`)
- [x] Maquette de l'interface avec Streamlit : pour l'instant, les résultats affichés sont inventés (`maquette.py`)
- [ ] Fonctions Python pour lire et écrire dans la base
- [ ] Coder le réseau de neurones et l'entraîner
- [ ] Brancher le vrai réseau sur l'interface et enregistrer les prédictions
- [ ] Statistiques SQL : erreurs par chiffre, confusions les plus fréquentes

**Extensions possibles** si la version principale est terminée : dessiner son propre chiffre dans l'application, signaler une erreur pour que le réseau se réentraîne dessus, comparer plusieurs architectures.

## Contributions

- **flakipoz** : mise en place du dépôt, exploration et préparation des données, conception et création de la base SQLite, maquette de l'interface Streamlit, documentation.

## La difficulté principale

Faire comprendre au réseau ce qui a été dessiné. Un 1 mal fait peut par exemple être confondu avec un 7. La solution : l'entraîner avec plus d'images, en particulier celles sur lesquelles il se trompe.

## Usage de l'IA

Le projet est fait avec l'aide de l'IA. Je l'utilise pour avancer, mais mon objectif est de comprendre chaque ligne du code et de pouvoir l'expliquer.

## Et après

Mon but, c'est de comprendre comment marche un réseau de neurones, pour ensuite créer d'autres systèmes, pour moi et pour la communauté. Par exemple, un panel qui intègre directement un réseau de neurones capable de répondre à des questions simples.

## Lancer le projet

```
pip install -r requirements.txt
python creer_base.py
streamlit run maquette.py
```
