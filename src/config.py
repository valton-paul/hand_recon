"""Paramètres partagés par tous les scripts du TP."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / "dataset"          # copie locale (partielle) du dépôt Hugging Face
DATA_DIR = DATASET_DIR / "data"         # data/{train,val,test}/{classe}/*.jpg
FEATURES_DIR = ROOT / "features"
MODELS_DIR = ROOT / "models"
OUTPUTS_DIR = ROOT / "outputs"

REPO_ID = "ntsrigaud/hagrid-subset"
SPLITS = ("train", "val", "test")

# Classe HaGRID -> libellé affiché.
# Attention : dans HaGRID, "rock" est le signe 🤘, pas la pierre du chifoumi.
CLASSES = {
    "fist": "pierre",
    "palm": "feuille",
    "peace": "ciseaux",
    "stop": "stop",
    "like": "pouce",
    "middle_finger": "middle_finger",
    "one": "un",
    "two_up": "deux",
    "three": "trois",
    "no_gesture": "aucun geste",
}
CLASS_NAMES = list(CLASSES)             # ordre fixe des indices de classes

# Détecteur de mains MediaPipe (modèle pré-entraîné, ~8 Mo)
HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)
HAND_MODEL_PATH = MODELS_DIR / "hand_landmarker.task"
CLASSIFIER_PATH = MODELS_DIR / "gesture_classifier.joblib"

# Les photos HaGRID font jusqu'à 1920 px : on les réduit avant détection.
MAX_IMAGE_SIDE = 1280
