<h1 align="center">NeuroDigits</h1>

<p align="center">
  <img src="figures/demo.gif" width="560" alt="On dessine un 7 puis un 3, le réseau les reconnaît">
</p>

<p align="center">
  <b>Un réseau de neurones écrit avec NumPy, sans bibliothèque d'apprentissage automatique, qui reconnaît les chiffres dessinés à la souris.</b>
</p>

On dessine un chiffre de 0 à 9 et le réseau essaie de le reconnaître. S'il se trompe, on le corrige, la correction est enregistrée dans une base SQLite et le réseau réapprend avec. La propagation avant, la rétropropagation et l'entraînement sont écrits à la main : le but est de comprendre chaque étape entre 64 pixels et une prédiction, en restant au niveau de la bibliothèque de référence, scikit-learn.

Sur les images de validation, mon réseau atteint **97,8 %**, exactement comme le `MLPClassifier` de scikit-learn réglé de la même façon, et il s'entraîne **environ 3 fois plus vite**. Sur le jeu de test, gardé de côté jusqu'à la fin, il fait **96,7 %** (scikit-learn : 96,9 %).

<p align="center">
  <img src="figures/comparaison.png" width="85%" alt="Comparaison avec scikit-learn">
</p>

> **Statut :** projet de Terminale NSI (décembre 2026 – février 2027), en cours. Le réseau fonctionne ; ce qu'il ne sait pas encore bien faire est écrit dans [Le point faible](#le-point-faible-les-vrais-dessins).

**Problématique :** comment combiner des calculs matriciels, un algorithme d'apprentissage et une base relationnelle pour reconnaître des chiffres et mesurer les performances du programme ?

---

## Pourquoi ce projet

J'ai voulu mélanger mes deux spécialités, les maths et la NSI. Comme je fais aussi maths expertes, je connais les matrices, et un réseau de neurones, c'est en grande partie des calculs de matrices. Ce qui me passionne, c'est de mélanger le code et les maths.

## Ce que fait l'application

- **Reconnaît un chiffre dessiné** à la souris et affiche sa confiance.
- **Montre l'intérieur du réseau** : l'image réduite en 8 × 8, les 10 probabilités, l'activation des 32 neurones cachés et ce que « regarde » le neurone le plus actif.
- **Annule le dernier trait** grâce à une pile (`pile.py`).
- **Apprend de ses erreurs** : les corrections vont dans la base SQLite et un bouton relance l'entraînement avec elles.
- **Met des dessins de côté pour le test** : une case à cocher garde un dessin hors de l'apprentissage, pour mesurer honnêtement le réseau sur de vrais dessins.
- **Redessine les dessins enregistrés** : la base garde 64 nombres par dessin, l'application les réaffiche en 8 × 8.
- **Calcule ses statistiques en SQL** : réussite par chiffre, confusions les plus fréquentes, confiance, historique des entraînements.

---

## Résultats

Mêmes 1077 images d'entraînement, mêmes 360 de validation et 360 de test pour tout le monde, aucun dessin ajouté. Chaque modèle est entraîné 5 fois avec des graines différentes.

| Modèle | Validation | Test | Durée d'entraînement |
|---|---:|---:|---:|
| Régression NumPy, 64 → 10 (v1, la mienne) | 95,6 % | 96,7 % | 0,09 s |
| **Réseau NumPy, 64 → 32 → 10 (v2, le mien)** | **97,8 % ± 0,4** | **96,7 % ± 0,4** | **0,21 s** |
| scikit-learn `LogisticRegression` | 96,9 % | 96,9 % | 0,03 s |
| scikit-learn `MLPClassifier`, mêmes réglages que le mien | 97,8 % ± 0,2 | 96,9 % ± 0,3 | 0,71 s |
| scikit-learn `MLPClassifier`, réglages par défaut (Adam) | 98,2 % ± 0,2 | 96,8 % ± 0,1 | 0,58 s |

À réglages égaux, mon réseau et celui de scikit-learn font jeu égal : les écarts restent dans le bruit d'une graine à l'autre. scikit-learn avec l'optimiseur Adam gagne 0,4 point sur la validation, mais pas sur le test.

**La couche cachée sert-elle vraiment ?** Sur le test, la v1 et la v2 font toutes les deux 96,7 %. Or le test ne contient que 360 images, et une seule image y vaut 0,28 point. J'ai donc refait la comparaison sur 10 découpages différents des 1437 images hors test (validation croisée, 2 × 5 parts) :

| | Précision moyenne | v2 meilleure |
|---|---:|---:|
| v1 (régression) | 95,5 % ± 0,9 | |
| v2 (couche cachée) | 96,9 % ± 0,8 | 7 découpages sur 10 |

La couche cachée apporte en moyenne **+1,4 point**. C'est réel, mais modeste : sur des images de 8 × 8, une simple régression est déjà forte.

### Où le réseau se trompe

<p align="center">
  <img src="figures/confusion.png" width="45%" alt="Matrice de confusion sur la validation">
  <img src="figures/courbes.png" width="53%" alt="Courbes de perte et de précision">
</p>

Statistiques calculées en SQL sur la validation (`statistiques.py`), avec le modèle final :

- **Chiffres les plus difficiles :** le 8 (93,1 %), le 7 (94,4 %) et le 1 (95,2 %). Le 0, le 2, le 4, le 6 et le 9 sont tous reconnus à 100 %.
- **Confiance :** quand le réseau a raison, il est sûr de lui à **98 %** en moyenne ; quand il se trompe, seulement à **64 %**. Une confiance basse est donc un bon signal d'alerte.
- **Surapprentissage :** la précision d'entraînement atteint 100 % alors que la validation plafonne vers 97,8 %. Le réseau commence à apprendre ses images par cœur ; la validation ne baisse pas pour autant, donc 200 époques restent un bon compromis.

<details>
<summary>Méthode de mesure</summary>

- **Données :** les 1797 images de chiffres de scikit-learn (8 × 8 pixels, valeurs de 0 à 16, divisées par 16). Découpage fixé par `random_state=42` : 1077 entraînement, 360 validation, 360 test.
- **Mon réseau :** 64 → 32 (ReLU) → 10 (softmax), initialisation de He, descente de gradient par mini-lots de 32 images, taux 0,1, 200 époques.
- **Choix des réglages :** taux, nombre d'époques et taille des lots choisis en regardant **uniquement la validation**. Le test n'a servi qu'une fois, à la fin (`evaluer_test.py`).
- **scikit-learn « mêmes réglages » :** `solver="sgd"`, `momentum=0`, `alpha=0`, mêmes taux, lots et époques, arrêt anticipé désactivé.
- **Durées :** médiane sur 5 entraînements. Elles dépendent de la machine ; `python comparer.py` refait toutes les mesures.
- **Vérification des gradients :** `verifier_gradients.py` compare la rétropropagation à une dérivée numérique. Plus grand écart relatif : 1e-8.
- **Date :** 30 décembre 2026. Les chiffres bougeront avec le code.

</details>

---

## Le point faible : les vrais dessins

Le réseau apprend sur des chiffres scannés, propres et bien centrés. Un dessin fait à la souris est différent : trait plus épais, chiffre décentré, autre écriture. Il est donc moins bien reconnu, et c'est pour ça que l'application permet de corriger le réseau.

Pour l'instant, je n'ai **pas encore de mesure fiable** de cet écart : mes 13 dessins enregistrés servent à l'apprentissage, donc ils ne peuvent pas servir à le noter. La prochaine étape est d'en mettre au moins 50 de côté (5 par chiffre) avec la case « Garder ce dessin pour mesurer », puis de comparer la précision sur ces dessins avant et après les corrections.

---

## Lancer le projet

Il faut Python 3.12.

```
pip install -r requirements.txt
python creer_base.py           # crée la base SQLite (tes dessins sont gardés)
python entrainer.py            # entraîne le réseau, environ 1 seconde
python -m streamlit run application.py
```

Pour refaire les mesures du README :

```
python verifier_gradients.py   # vérifie la rétropropagation
python comparer.py             # comparaison avec scikit-learn + validation croisée
python evaluer_test.py         # évaluation finale sur le test
python statistiques.py         # statistiques SQL
python graphiques.py           # redessine les figures
```

---

## Comment ça marche

```
dessin 280×280 ──► image 8×8 ──► 64 nombres x
                                     │
                     z₁ = W₁·x + b₁   (32 scores)
                     a₁ = ReLU(z₁)    (on garde le positif)
                     z₂ = W₂·a₁ + b₂  (10 scores)
                     p  = softmax(z₂) (10 probabilités)
                                     │
                             chiffre prédit = argmax(p)
```

**La propagation avant.** Une image, ce sont 64 nombres entre 0 et 1. La première couche les multiplie par une matrice $W_1$ de taille 32 × 64 et ajoute un biais ; ReLU met à zéro les valeurs négatives. La deuxième couche fait pareil avec $W_2$ (10 × 32). Softmax transforme enfin les 10 scores en probabilités qui font 1 au total :

$$p_k = \frac{e^{z_k}}{\sum_j e^{z_j}}$$

**La perte.** Pour savoir à quel point le réseau se trompe, on regarde la probabilité qu'il donne au bon chiffre $y$ : c'est l'entropie croisée, $L = -\log p_y$. Si le réseau donne 100 % au bon chiffre, la perte vaut 0. Au départ, il répond à peu près au hasard (10 % par chiffre), donc la perte vaut environ $\ln 10 \approx 2{,}3$.

**La rétropropagation.** Pour corriger les poids, il faut savoir dans quel sens chacun fait monter ou baisser la perte : c'est la dérivée, le gradient. Le calcul part de la fin et remonte couche par couche (règle de dérivation des fonctions composées) :

$$\frac{\partial L}{\partial z_2} = p - y \qquad \frac{\partial L}{\partial W_2} = (p - y)\, a_1^{\top}$$

$$\frac{\partial L}{\partial z_1} = \left(W_2^{\top}(p - y)\right) \odot \mathbb{1}[z_1 > 0] \qquad \frac{\partial L}{\partial W_1} = \frac{\partial L}{\partial z_1}\, x^{\top}$$

Le premier résultat est le plus important : en combinant softmax et entropie croisée, la pente se simplifie en **probabilités prédites moins la bonne réponse**. Pour ReLU, la pente vaut 1 là où le neurone était allumé et 0 ailleurs.

**La descente de gradient.** On recule chaque poids d'un petit pas dans le sens opposé à sa pente : $W \leftarrow W - 0{,}1 \times \frac{\partial L}{\partial W}$. On le fait par lots de 32 images, et on passe 200 fois sur toutes les images.

### Les choix et leurs raisons

- **Diviser les pixels par 16 :** ils passent de 0–16 à 0–1, les calculs restent dans des ordres de grandeur raisonnables.
- **Soustraire le maximum dans softmax :** $e^{1000}$ dépasse la capacité d'un nombre à virgule. Retirer le plus grand score ne change pas les probabilités mais évite ce débordement.
- **Initialisation de He** ($\sqrt{2/n}$) : des poids trop grands ou trop petits font exploser ou s'éteindre les valeurs d'une couche à l'autre ; ce réglage est adapté à ReLU.
- **Validation et test séparés :** si l'on choisit les réglages en regardant le test, le test n'est plus une vraie mesure. La validation sert à choisir, le test à noter une seule fois.
- **Un seul fichier `modele.py`** pour l'entraînement et l'application : le réseau calcule exactement la même chose dans les deux.
- **Les dessins répétés 10 fois** à l'entraînement : sinon 13 dessins ne pèsent rien face à 1077 images.

<p align="center">
  <img src="figures/neurones.png" width="85%" alt="Poids d'entrée des 32 neurones cachés">
</p>

Chaque case montre ce que « cherche » un neurone caché : les pixels bleus l'allument, les rouges l'éteignent. Sur des images de 8 × 8, ces motifs restent abstraits, mais on reconnaît par endroits des morceaux de traits.

---

## Base de données

| Table | Contenu | Remplie par |
|---|---|---|
| `images` | les 1797 images (64 pixels), leur chiffre et leur jeu (entraînement, validation, test) | `creer_base.py` |
| `entrainements` | date, réglages, nombre de dessins, perte, précision de validation, précision de test | `entrainer.py`, `evaluer_test.py` |
| `predictions` | pour chaque image de validation : chiffre prédit et confiance | `entrainer.py` |
| `dessins` | mes dessins : pixels, réponse du réseau, bon chiffre, jeu (apprend ou test), date | l'application |

Les statistiques sont des requêtes SQL avec jointures et regroupements (`statistiques.py`), par exemple les confusions les plus fréquentes :

```sql
SELECT i.etiquette AS vrai, p.predit, COUNT(*) AS fois
FROM predictions AS p
JOIN images AS i ON i.id = p.image_id
WHERE p.entrainement_id = (SELECT MAX(id) FROM entrainements)
  AND p.predit <> i.etiquette
GROUP BY i.etiquette, p.predit
ORDER BY fois DESC
LIMIT 5;
```

---

## Les fichiers

| Fichier | Rôle |
|---|---|
| `modele.py` | le réseau : propagation avant, perte, rétropropagation, sauvegarde |
| `entrainer.py` | entraîne le réseau, enregistre ses poids et ses résultats dans la base |
| `application.py` | l'application : dessin, reconnaissance, corrections |
| `interface.py`, `style.css` | le design : zone de dessin, schéma animé du réseau, couleurs |
| `donnees.py` | charge et découpe les images |
| `creer_base.py` | crée les tables de la base |
| `base.py` | enregistre et relit les dessins |
| `statistiques.py` | les requêtes SQL de statistiques |
| `comparer.py` | la comparaison avec scikit-learn et la validation croisée |
| `evaluer_test.py` | l'évaluation finale sur le test |
| `verifier_gradients.py` | vérifie la rétropropagation |
| `graphiques.py` | dessine les figures du README |
| `pile.py` | la classe `Pile` |
| `explorer.py`, `reseau.py` | exercices de découverte |
| `maquette.py` | première maquette de l'écran (résultats inventés) |

---

## Feuille de route

Classée par intérêt pour le projet :

- [ ] **Mesurer les vrais dessins :** 50 dessins mis de côté, précision avant et après corrections.
- [ ] **Recentrer les dessins comme le jeu de données** (même épaisseur de trait, même cadrage) pour réduire l'écart.
- [ ] Tester d'autres tailles de couche cachée (16, 64, 128) et noter chaque essai dans la table `entrainements`.
- [ ] Ajouter la régularisation L2 pour limiter le surapprentissage.
- [ ] Afficher la matrice de confusion et les courbes directement dans l'application.

---

## Usage de l'IA

Le projet est réalisé avec Claude (IA). Claude a écrit la plus grande partie du code, dont le réseau (`modele.py`), l'entraînement, l'application (avec la zone de dessin en JavaScript), la base, les mesures et les figures. La classe `Pile`, `reseau.py` et les exercices de départ ont été faits en étant guidé pas à pas. Toutes les mesures du README viennent de l'exécution réelle du code. Mon objectif est de comprendre chaque ligne et de pouvoir l'expliquer.

## Auteur

**flakipoz** : projet, dépôt GitHub, essais, dessins, et apprentissage du code avec l'aide de l'IA.

## Et après

Mon but, c'est de comprendre comment marche un réseau de neurones, pour ensuite créer d'autres systèmes, pour moi et pour la communauté. Par exemple, un panel qui intègre directement un réseau de neurones capable de répondre à des questions simples.
