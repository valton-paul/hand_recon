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
