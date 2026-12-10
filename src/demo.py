"""Étape 3 : démonstration.

    python src/demo.py                    # webcam en temps réel (q pour quitter)
    python src/demo.py --image photo.jpg  # une image -> outputs/prediction.jpg
"""

import argparse
import time

import cv2
import joblib
import numpy as np

from config import CLASSES, CLASSIFIER_PATH, HAND_MODEL_PATH, MAX_IMAGE_SIDE, OUTPUTS_DIR
from hand_features import (create_landmarker, detect_hands, draw_hand,
                           landmarks_to_features, resize_max_side)


def annotate(bgr, hands, bundle):
    model, classes = bundle["model"], bundle["classes"]
    for hand in hands:
        proba = model.predict_proba(landmarks_to_features(hand.points, hand.handedness)[None])[0]
        k = int(np.argmax(proba))
        label = f"{CLASSES[classes[k]]} {proba[k]:.0%}"
        draw_hand(bgr, hand.points)
        x, y = int(hand.points[:, 0].min()), int(hand.points[:, 1].min()) - 10
        cv2.putText(bgr, label, (x, max(y, 25)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4)
        cv2.putText(bgr, label, (x, max(y, 25)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    return bgr


def run_image(path, bundle):
    bgr = cv2.imread(path)
    if bgr is None:
        raise SystemExit(f"Impossible de lire {path}")
    bgr = resize_max_side(bgr, MAX_IMAGE_SIDE)
    landmarker = create_landmarker(HAND_MODEL_PATH)
    hands = detect_hands(landmarker, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), tiles=True)
    print(f"{len(hands)} main(s) détectée(s)")
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    out = OUTPUTS_DIR / "prediction.jpg"
    cv2.imwrite(str(out), annotate(bgr, hands, bundle))
    print(f"Résultat -> {out}")


def run_webcam(camera, bundle):
    cap = cv2.VideoCapture(camera)
    if not cap.isOpened():
        raise SystemExit(f"Webcam {camera} indisponible")
    landmarker = create_landmarker(HAND_MODEL_PATH, video=True)
    t0, last = time.monotonic(), time.monotonic()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)  # effet miroir, plus naturel ; le modèle est invariant G/D
        ts = int((time.monotonic() - t0) * 1000)
        hands = detect_hands(landmarker, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), timestamp_ms=ts)
        annotate(frame, hands, bundle)
        now = time.monotonic()
        cv2.putText(frame, f"{1 / max(now - last, 1e-6):.0f} FPS", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        last = now
        cv2.imshow("Reconnaissance de gestes (q pour quitter)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--image", help="image à classer (sinon : webcam)")
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()

    if not CLASSIFIER_PATH.exists():
        raise SystemExit(f"{CLASSIFIER_PATH} introuvable : lancer train.py d'abord.")
    bundle = joblib.load(CLASSIFIER_PATH)
    if args.image:
        run_image(args.image, bundle)
    else:
        run_webcam(args.camera, bundle)


if __name__ == "__main__":
    main()
