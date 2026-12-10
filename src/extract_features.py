"""Étape 1 : détecte la main dans chaque image et sauvegarde ses 21 points.

On sauvegarde les points bruts (pas les caractéristiques) : on peut ainsi modifier
landmarks_to_features() sans refaire la détection, qui est l'étape lente.

Sortie : features/{split}.npz
"""

import argparse
import multiprocessing as mp_proc
import os

import cv2
import numpy as np
from tqdm import tqdm

from config import (CLASSES, DATA_DIR, FEATURES_DIR, HAND_MODEL_PATH,
                    MAX_IMAGE_SIDE, OUTPUTS_DIR, SPLITS)
from hand_features import (create_landmarker, detect_hands, draw_hand,
                           resize_max_side, select_main_hand)

_LANDMARKER = None


def _init_worker():
    global _LANDMARKER
    _LANDMARKER = create_landmarker(HAND_MODEL_PATH)


def _process(path):
    bgr = cv2.imread(path)
    if bgr is None:
        return None
    bgr = resize_max_side(bgr, MAX_IMAGE_SIDE)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    hand = select_main_hand(detect_hands(_LANDMARKER, rgb, tiles=True))
    if hand is None:
        return None
    return hand.points, hand.handedness, hand.score


def extract_split(split, workers):
    paths, labels = [], []
    for cls in CLASSES:
        files = sorted((DATA_DIR / split / cls).glob("*.jpg"))
        paths += [str(f) for f in files]
        labels += [cls] * len(files)
    if not paths:
        raise SystemExit(f"Aucune image dans {DATA_DIR / split} : lancer download_data.py d'abord.")

    ctx = mp_proc.get_context("spawn")
    with ctx.Pool(workers, initializer=_init_worker) as pool:
        results = list(tqdm(pool.imap(_process, paths, chunksize=4),
                            total=len(paths), desc=split))

    n = len(paths)
    landmarks = np.full((n, 21, 3), np.nan, dtype=np.float32)
    handedness = np.full(n, "", dtype=object)
    scores = np.zeros(n, dtype=np.float32)
    detected = np.zeros(n, dtype=bool)
    for i, res in enumerate(results):
        if res is not None:
            landmarks[i], handedness[i], scores[i] = res
            detected[i] = True

    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        FEATURES_DIR / f"{split}.npz",
        landmarks=landmarks, handedness=handedness.astype(str), scores=scores,
        detected=detected, labels=np.array(labels), paths=np.array(paths),
    )

    labels = np.array(labels)
    print(f"[{split}] main détectée : {detected.mean():.1%}")
    for cls in CLASSES:
        m = labels == cls
        print(f"    {cls:<12} {detected[m].mean():.1%}  ({detected[m].sum()}/{m.sum()})")
    return paths, labels, landmarks, detected


def save_debug_images(paths, labels, landmarks, detected, per_class):
    """Quelques images annotées avec la main retenue, pour le rapport."""
    out = OUTPUTS_DIR / "debug"
    out.mkdir(parents=True, exist_ok=True)
    for cls in CLASSES:
        idx = np.flatnonzero((labels == cls) & detected)[:per_class]
        for k, i in enumerate(idx):
            bgr = resize_max_side(cv2.imread(paths[i]), MAX_IMAGE_SIDE)
            cv2.imwrite(str(out / f"{cls}_{k}.jpg"), draw_hand(bgr, landmarks[i]))
    print(f"Images annotées dans {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", nargs="+", default=list(SPLITS), choices=SPLITS)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    parser.add_argument("--save-debug", type=int, default=3, metavar="N",
                        help="nombre d'images annotées à sauver par classe (0 = aucune)")
    args = parser.parse_args()

    if not HAND_MODEL_PATH.exists():
        raise SystemExit(f"Modèle introuvable : {HAND_MODEL_PATH} (lancer download_data.py)")

    for split in args.splits:
        paths, labels, landmarks, detected = extract_split(split, args.workers)
        if split == "train" and args.save_debug > 0:
            save_debug_images(paths, labels, landmarks, detected, args.save_debug)


if __name__ == "__main__":
    main()
