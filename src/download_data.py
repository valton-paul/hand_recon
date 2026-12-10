"""Télécharge uniquement les classes choisies du dataset + le modèle de détection de mains."""

import urllib.request

from huggingface_hub import snapshot_download

from config import (CLASSES, DATA_DIR, DATASET_DIR, HAND_MODEL_PATH,
                    HAND_MODEL_URL, REPO_ID, SPLITS)


def main():
    patterns = ["annotations.csv"] + [f"data/{s}/{c}/*" for s in SPLITS for c in CLASSES]
    print(f"Téléchargement de {len(CLASSES)} classes depuis {REPO_ID} ...")
    snapshot_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        local_dir=DATASET_DIR,
        allow_patterns=patterns,
        max_workers=8,
    )

    for split in SPLITS:
        counts = {c: len(list((DATA_DIR / split / c).glob("*.jpg"))) for c in CLASSES}
        print(f"{split:>5}: {counts}")

    if not HAND_MODEL_PATH.exists():
        HAND_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        print(f"Téléchargement du modèle MediaPipe -> {HAND_MODEL_PATH}")
        urllib.request.urlretrieve(HAND_MODEL_URL, HAND_MODEL_PATH)


if __name__ == "__main__":
    main()
