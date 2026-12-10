# TP2 : reconnaissance de gestes de la main (HaGRID)

Ce projet reconnaît 6 gestes de la main, sur des photos ou en direct à la webcam :

| Geste | Classe HaGRID |
|---|---|
| ✊ pierre | `fist` |
| ✋ feuille (doigts écartés) | `palm` |
| ✌️ ciseaux | `peace` |
| 🤚 stop (doigts serrés) | `stop` |
| 👍 pouce | `like` |
| aucun geste | `no_gesture` |

## Principe en deux mots

Sur les photos du dataset, la main est petite et le décor occupe presque toute l'image. On ne classe donc pas l'image entière :

1. **MediaPipe** (un modèle pré-entraîné de Google) trouve la main et donne la position de ses **21 articulations**.
2. À partir de ces points, on calcule **96 paramètres** qui décrivent la forme de la main : doigts tendus ou pliés, écartement, orientation…
3. Un **classifieur** (réseau de neurones, SVM…) apprend à reconnaître le geste à partir de ces 96 nombres.

```
photo ──► MediaPipe ──► 21 points ──► 96 paramètres ──► classifieur ──► « ciseaux 97 % »
```

---

## 1. Installation (une seule fois)

Il faut **Docker** avec **Docker Compose**. Le conteneur contient Python 3.12 et toutes les bibliothèques (MediaPipe, OpenCV, scikit-learn), sans rien installer sur la machine.

```bash
cd traitement-doc
docker compose build
```

> **Pourquoi ?** Cette commande construit l'image Docker décrite dans le `Dockerfile`. À refaire seulement si `requirements.txt` ou le `Dockerfile` change.
>
> Si votre UID Linux n'est pas 1000 (vérifiez avec `id -u`), construisez avec
> `HOST_UID=$(id -u) HOST_GID=$(id -g) docker compose build`. Sinon, les fichiers créés par le conteneur ne vous appartiendront pas.

Le dossier du projet est **monté** dans le conteneur, dans `/workspace`. Un fichier modifié sur la machine est donc tout de suite visible dans le conteneur, et inversement. Vous éditez le code dans votre éditeur habituel et le lancez dans Docker.

## 2. Lancer une commande

Deux façons de faire, au choix :

```bash
# a) une commande à la fois
docker compose run --rm tp python src/train.py

# b) ouvrir un shell dans le conteneur, puis taper les commandes directement
docker compose run --rm tp
python src/train.py
exit
```

> `--rm` supprime le conteneur à la fin. Rien n'est perdu, car les résultats sont écrits dans le dossier du projet.

Dans la suite, `python src/...` signifie « dans le conteneur » (façon a ou b).

## 3. Le pipeline, étape par étape

Les étapes se lancent **dans l'ordre** la première fois. Chacune produit les fichiers dont la suivante a besoin.

### Étape 1 : télécharger les données

```bash
python src/download_data.py
```

- **Ce qu'elle fait :** télécharge depuis Hugging Face les images des classes choisies (~4 800 images, **≈ 5,5 Go**) dans `dataset/`, ainsi que le modèle MediaPipe dans `models/hand_landmarker.task`.
- **Pourquoi :** le dataset complet a 24 classes, on ne récupère que celles dont on a besoin.
- **Durée :** 10 à 20 minutes selon la connexion.
- **À relancer :** seulement si on change la liste des classes.

### Étape 2 : extraire les points de la main

```bash
python src/extract_features.py
```

- **Ce qu'elle fait :** pour chaque image, MediaPipe cherche la main et en donne les 21 points. Les résultats vont dans `features/train.npz`, `features/val.npz` et `features/test.npz`. Quelques images annotées sont aussi enregistrées dans `outputs/debug/`.
- **Pourquoi une étape à part :** la détection est l'étape **lente** (quelques minutes), alors que l'entraînement est rapide. On la fait une fois et on enregistre les points bruts. On peut ensuite modifier les paramètres ou les modèles autant de fois que voulu sans refaire la détection.
- **À regarder :** le **taux de détection** affiché pour chaque classe (≈ 99,6 % actuellement). Une image sans main détectée ne pourra pas être classée.
- **À relancer :** si on change les classes ou la façon de détecter la main.

### Étape 3 : entraîner le modèle

```bash
python src/train.py
```

- **Ce qu'elle fait :**
  1. Elle calcule les 96 paramètres de chaque main.
  2. Elle entraîne **4 modèles** : k-NN, SVM, forêt aléatoire et réseau de neurones MLP. Pour chacun, elle essaie plusieurs réglages.
  3. Elle choisit les réglages et le meilleur modèle sur les images de **validation**.
  4. Elle mesure la précision finale sur les images de **test**, qu'aucun modèle n'a vues pendant l'apprentissage.
  5. Elle enregistre le meilleur modèle dans `models/gesture_classifier.joblib`.
- **Pourquoi trois jeux d'images :** on apprend sur `train`, on règle sur `val` et on note sur `test`. Si on choisissait le modèle sur le test, la note serait trop optimiste.
- **Durée :** environ 1 minute.
- **À relancer :** après toute modification des paramètres (`src/hand_features.py`) ou des modèles (`src/train.py`).

### Étape 4 : tester

**Sur une photo** (le fichier doit être dans le dossier du projet) :

```bash
python src/demo.py --image chemin/vers/photo.jpg
```

Le résultat annoté est écrit dans `outputs/prediction.jpg`.

**À la webcam :**

```bash
xhost +local:docker                                   # sur la machine, une fois par session
docker compose run --rm tp-webcam python src/demo.py
```

> **Pourquoi `xhost` et `tp-webcam` ?** Un conteneur n'a par défaut ni écran ni caméra. `xhost` l'autorise à ouvrir une fenêtre, et le service `tp-webcam` lui donne accès à `/dev/video0` et à l'affichage. Appuyez sur **q** pour quitter.

## 4. Lire les résultats

`train.py` affiche, pour chaque modèle :

- **`val_accuracy`** : la précision sur la validation, qui sert à choisir le modèle ;
- **`test_accuracy_detected`** : la précision sur les images de test où une main a été trouvée, c'est-à-dire la qualité du classifieur seul ;
- **`test_accuracy_end_to_end`** : la précision sur **toutes** les images de test, en comptant comme erreur une main non détectée. C'est la performance réelle du système.

Les fichiers produits :

| Fichier | Contenu |
|---|---|
| `outputs/results.json` | Les scores et les meilleurs réglages de chaque modèle |
| `outputs/confusion_<modèle>.png` | La matrice de confusion : quels gestes sont confondus entre eux. La colonne « non détecté » isole les échecs de MediaPipe |
| `outputs/debug/*.jpg` | Des exemples de mains détectées, pour vérifier le prétraitement |
| `models/gesture_classifier.joblib` | Le modèle entraîné, utilisé par `demo.py` |

Résultats obtenus actuellement (test, 720 images) :

| Modèle | Validation | Test (main détectée) | Test (bout en bout) |
|---|---|---|---|
| k-NN | 97,4 % | 97,9 % | 97,5 % |
| SVM RBF | 97,2 % | 98,5 % | 98,1 % |
| Forêt aléatoire | 96,8 % | 98,5 % | 98,1 % |
| **MLP (retenu)** | **98,2 %** | 97,8 % | 97,4 % |

## 5. Modifier le projet : que relancer ?

| Modification | Fichier | À relancer |
|---|---|---|
| Changer les gestes reconnus | `CLASSES` dans `src/config.py` | étapes 1, 2 et 3 |
| Changer la détection de la main (seuils, fenêtres…) | `src/hand_features.py` (`detect_hands`, `create_landmarker`) | étapes 2 et 3 |
| Ajouter ou modifier des paramètres | `landmarks_to_features()` dans `src/hand_features.py` | étape 3 seulement |
| Changer les modèles ou leurs réglages | `candidate_models()` dans `src/train.py` | étape 3 seulement |
| Ajouter une bibliothèque Python | `requirements.txt` | `docker compose build` |

## 6. Choix techniques (section 2.1 du sujet)

| Point demandé | Choix |
|---|---|
| Type d'application | Reconnaissance de gestes de la main (classification) |
| Type d'image | Photos couleur prises en intérieur, une personne par image, une ou deux mains, souvent petites dans le cadre |
| Données | [`ntsrigaud/hagrid-subset`](https://huggingface.co/datasets/ntsrigaud/hagrid-subset), 800 images par classe : 608 train / 72 val / 120 test |
| Nombre de classes | 6 (voir le tableau en haut) |
| Prétraitements | Réduction à 1280 px max, conversion BGR→RGB, détection de la main par MediaPipe (avec un parcours en 3×3 fenêtres si la main est trop petite), choix de la main levée quand il y en a deux |
| Paramètres extraits | 96 valeurs : coordonnées des 21 points (origine au poignet, normalisées par la taille de la paume, main gauche ramenée en main droite), profondeur, extension des doigts, angles de flexion, écartement entre doigts voisins, distances entre les bouts des doigts, orientation de la main |
| Méthode | Comparaison de k-NN, SVM RBF, forêt aléatoire et **réseau de neurones MLP**. Réglages choisis sur la validation, évaluation sur le test |

Remarques :
- Dans HaGRID, la classe `rock` est le signe 🤘, **pas** la pierre du chifoumi, qui est `fist`.
- `palm` et `stop` ne diffèrent que par l'écartement des doigts. C'est la paire la plus difficile, d'où les paramètres d'écartement.

## Structure du projet

```
Dockerfile, docker-compose.yml   environnement Docker
requirements.txt                 bibliothèques Python
src/config.py                    chemins, liste des classes, paramètres
src/download_data.py             étape 1 : téléchargement
src/hand_features.py             détection MediaPipe + calcul des 96 paramètres
src/extract_features.py          étape 2 : détection sur tout le dataset
src/train.py                     étape 3 : entraînement et évaluation
src/demo.py                      étape 4 : démo webcam / image
dataset/  features/  models/  outputs/   données et résultats (générés)
```

## Sans Docker

Il faut **Python 3.12**, car MediaPipe ne fonctionne pas forcément avec les versions plus récentes.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
source .venv/bin/activate
# puis les mêmes commandes python src/... que ci-dessus
```

# Explications détaillé du fonctionnement du projet

Voici le fonctionnement complet, de la photo jusqu'à la prédiction, puis le rôle des données train, validation et test.

# Vue d'ensemble

```
photo ──► [1] MediaPipe ──► 21 points ──► [2] 96 paramètres ──► [3] classifieur ──► « pierre 99 % »
          (déjà entraîné      (x, y, z)      (calculés par           (entraîné par
           par Google)                        nos formules)           nous)
```

Le projet n'apprend qu'une seule chose : l'étape 3. Les étapes 1 et 2 transforment une photo en une liste de nombres qui décrivent la main.

# Étape 1 : trouver la main (MediaPipe)

## Pourquoi ne pas donner la photo entière au modèle ?
Sur les photos HaGRID, la main occupe environ 1 % de l'image. Le reste, c'est la personne, le mur, les meubles. Un modèle entraîné sur l'image entière risque d'apprendre le décor plutôt que le geste. Il faut donc d'abord isoler la main.

## Ce que fait MediaPipe
MediaPipe Hand Landmarker est un modèle de Google, déjà entraîné sur des millions de mains. On l'utilise tel quel, sans le réentraîner. Il travaille en deux temps :
1. **Détecteur de paume** : il trouve où se trouve la main dans l'image.
2. **Modèle de points** : il zoome sur la main et place **21 points**, un pour le poignet et quatre par doigt (base, deux articulations, bout du doigt).

```
        8   12  16  20        ← bouts des doigts
        7   11  15  19
        6   10  14  18
   4    5    9  13  17        ← bases des doigts
    3
     2
      1
         0                    ← poignet
```

Chaque point a des coordonnées x et y dans l'image, plus une profondeur z estimée.

## Les prétraitements ajoutés (dans `hand_features.py`)
- **Redimensionnement à 1280 px** : les photos font jusqu'à 1920 px, et les réduire accélère le traitement sans perte utile.
- **Conversion BGR → RGB** : OpenCV lit les couleurs dans l'ordre bleu-vert-rouge, alors que MediaPipe attend rouge-vert-bleu.
- **Recherche en 3×3 fenêtres** : le détecteur réduit l'image en interne. Une main toute petite peut alors disparaître. Si aucune main n'est trouvée sur l'image entière, on la découpe en 9 morceaux qui se chevauchent et on cherche dans chacun, ce qui revient à zoomer. C'est ce qui donne le taux de détection de 99,6 %.
- **Choix de la main levée** : s'il y a deux mains, on garde la plus haute dans l'image. Dans HaGRID, la main qui fait le geste est levée.

C'est l'étape lente, d'où un script à part (`extract_features.py`) qui enregistre les points une fois pour toutes dans `features/*.npz`.

# Étape 2 : transformer les points en paramètres

Les 21 points bruts ne suffisent pas, parce qu'ils dépendent de choses sans rapport avec le geste :
- la **position** de la main dans la photo ;
- sa **taille**, selon que la personne est près ou loin de l'appareil ;
- la **main** utilisée : gauche ou droite.

La fonction `landmarks_to_features()` les **normalise** d'abord :
1. **Main gauche → main droite** : on retourne horizontalement les mains gauches, pour qu'un « ciseaux » de la main gauche ressemble à un « ciseaux » de la main droite.
2. **Origine au poignet** : on soustrait la position du poignet. La main est alors au même endroit, qu'elle soit en haut à gauche ou en bas à droite de la photo.
3. **Mise à l'échelle** : on divise par la distance entre le poignet et la base du majeur, c'est-à-dire la taille de la paume. Une main proche et une main lointaine ont alors la même taille.

Elle calcule ensuite des **paramètres qui ont un sens** pour distinguer les gestes :

| Paramètres | Nombre | Ce qu'ils mesurent | Gestes qu'ils séparent |
|---|---|---|---|
| Coordonnées x, y | 40 | La forme générale de la main | Tous |
| Profondeur z | 20 | Les doigts vers l'avant ou vers l'arrière | Poing de face ou de profil |
| Extension | 5 | Distance du bout de chaque doigt au poignet, divisée par celle de sa base : plus de 1 = doigt tendu | Pierre (tous pliés) / feuille (tous tendus) / ciseaux (2 tendus) |
| Flexion | 15 | L'angle de chaque articulation | Même idée, plus finement |
| Écartement | 4 | L'angle entre deux doigts voisins | **Feuille** (doigts écartés) / **stop** (doigts serrés) |
| Distances entre bouts | 10 | L'écart entre les bouts des doigts deux à deux | Ciseaux (index et majeur écartés) |
| Orientation | 2 | La direction de la main dans l'image | **Pouce** (main de côté) / pierre (main de face) |

Au total, **96 nombres par image**. C'est la partie « paramètres à extraire » du sujet.

# Étape 3 : le classifieur (ce qu'on entraîne)

Chaque image est maintenant une ligne de 96 nombres avec son étiquette (`fist`, `palm`…). Le classifieur doit apprendre la règle qui passe des 96 nombres au geste.

## Mise à l'échelle des paramètres (`StandardScaler`)
Les paramètres n'ont pas la même échelle : les angles vont de 0 à 3,14, alors que les distances peuvent dépasser 2. On ramène chacun à une moyenne de 0 et un écart-type de 1, pour qu'aucun ne pèse plus lourd juste à cause de son unité.

## Les 4 modèles comparés

| Modèle | Principe |
|---|---|
| **k-NN** (k plus proches voisins) | Il ne fait aucun calcul à l'avance. Pour une nouvelle main, il cherche les k mains d'entraînement les plus ressemblantes et vote. |
| **SVM RBF** | Il trace des frontières courbes entre les classes, aussi éloignées que possible des exemples. |
| **Forêt aléatoire** | 400 arbres de décision du type « si l'index est tendu et le majeur aussi, alors… ». Chaque arbre vote. |
| **MLP** (réseau de neurones) | 96 entrées, une couche cachée de 128 neurones, puis une sortie par classe. Il ajuste ses poids petit à petit pour réduire ses erreurs. |

Chaque modèle a des **hyperparamètres**, des réglages choisis par nous et non appris : le nombre de voisins k, la taille du réseau, etc. Le script essaie plusieurs combinaisons (`GridSearchCV`) et garde la meilleure.

# Train, validation et test

C'est le point le plus important pour évaluer honnêtement un modèle. Les 800 images de chaque classe sont réparties en trois groupes **sans recouvrement** :

| Jeu | Images par classe | Rôle | Analogie |
|---|---|---|---|
| **train** (entraînement) | 608 | Le modèle **apprend** dessus : il voit les images et leurs étiquettes | Le cours et les exercices corrigés |
| **validation** | 72 | On **choisit** les réglages et le modèle | Les examens blancs |
| **test** | 120 | On donne la **note finale**, une seule fois, à la fin | L'examen final |

## Pourquoi ne pas tout mettre dans l'entraînement ?
Un modèle peut **apprendre par cœur**. Le k-NN, par exemple, retrouve toujours parfaitement une image qu'il a déjà vue. On appelle ça le **surapprentissage** (*overfitting*). Mesurer la précision sur les images d'entraînement donnerait un score proche de 100 % qui ne veut rien dire.

C'est pour ça que la démo sur une image de `train/` tout à l'heure n'était pas un vrai test : le modèle l'avait déjà vue.

## Pourquoi un jeu de validation **et** un jeu de test ?
- On essaie des dizaines de réglages et 4 modèles, et on garde celui qui réussit le mieux sur la validation. En choisissant ainsi, on adapte un peu le modèle à ces 72 images : son score de validation devient légèrement optimiste.
- Le jeu de test n'a servi à **aucune décision**. Son score est donc une estimation honnête de ce que donnera le modèle sur des photos qu'il n'a jamais vues.

C'est pour ça que le script garde le **MLP** (meilleur en validation, 98,2 %) et non le SVM, alors que le SVM fait un peu mieux sur le test (98,5 % contre 97,8 %). Choisir d'après le test reviendrait à regarder le corrigé de l'examen avant de rendre sa copie.

## Ce que fait `train.py`, concrètement
1. Pour chaque modèle et chaque combinaison de réglages : il entraîne sur **train**, puis mesure la précision sur **validation**.
2. Il garde les meilleurs réglages de chaque modèle et **réentraîne** ce modèle sur train + validation. Une fois les choix faits, plus d'exemples donnent un meilleur modèle.
3. Il évalue chaque modèle **une fois** sur **test**.
4. Il enregistre dans `models/gesture_classifier.joblib` le modèle qui avait le meilleur score de **validation**.

## Les deux scores de test
- **Main détectée** : la précision du classifieur seul, sur les images où MediaPipe a trouvé une main.
- **Bout en bout** : la précision sur toutes les images, une main non trouvée comptant comme une erreur. C'est ce que vivrait un vrai utilisateur.

La matrice de confusion (`outputs/confusion_mlp.png`) montre en plus **quels gestes sont confondus entre eux**. Chaque ligne est le vrai geste et chaque colonne le geste prédit. Le plus souvent, ce sont feuille et stop, puisqu'ils ne diffèrent que par l'écartement des doigts.

# Résumé du parcours d'une photo dans la démo

1. La photo est réduite à 1280 px et convertie en RGB.
2. MediaPipe trouve la main et place 21 points.
3. Les points sont normalisés (main droite, origine au poignet, taille de la paume), puis transformés en 96 paramètres.
4. Le `StandardScaler` met ces 96 paramètres à l'échelle, avec les moyennes calculées pendant l'entraînement.
5. Le MLP calcule une probabilité pour chaque classe, et la plus forte est affichée : « pierre 99 % ».