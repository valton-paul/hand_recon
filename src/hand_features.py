"""Détection de la main (MediaPipe) et extraction des paramètres géométriques.

Chaîne de traitement d'une image :
    image RGB -> HandLandmarker -> 21 points (x, y, z) -> vecteur de caractéristiques
"""

import os
from dataclasses import dataclass

os.environ.setdefault("GLOG_minloglevel", "2")  # rend MediaPipe moins bavard

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# Indices des 21 points MediaPipe : 0 = poignet, puis 4 points par doigt (MCP, PIP, DIP, bout)
FINGERS = {
    "pouce": (1, 2, 3, 4),
    "index": (5, 6, 7, 8),
    "majeur": (9, 10, 11, 12),
    "annulaire": (13, 14, 15, 16),
    "auriculaire": (17, 18, 19, 20),
}
FINGER_TIPS = [f[3] for f in FINGERS.values()]
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
]


@dataclass
class Hand:
    points: np.ndarray   # (21, 3) en pixels de l'image (z à l'échelle de x)
    handedness: str      # "Left" / "Right" selon MediaPipe
    score: float


# --------------------------------------------------------------------------- détection

def create_landmarker(model_path, video=False, num_hands=2, min_conf=0.3):
    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO if video else vision.RunningMode.IMAGE,
        num_hands=num_hands,
        min_hand_detection_confidence=min_conf,
        min_hand_presence_confidence=min_conf,
        min_tracking_confidence=min_conf,
    )
    return vision.HandLandmarker.create_from_options(options)


def resize_max_side(img, max_side):
    h, w = img.shape[:2]
    scale = max_side / max(h, w)
    if scale >= 1:
        return img
    return cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)


def _run(landmarker, rgb, timestamp_ms=None):
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
    if timestamp_ms is None:
        return landmarker.detect(image)
    return landmarker.detect_for_video(image, timestamp_ms)


def _collect(result, x0, y0, w, h):
    """Convertit les points normalisés d'une (sous-)image en pixels de l'image complète."""
    hands = []
    for lms, handed in zip(result.hand_landmarks, result.handedness):
        pts = np.array([[lm.x * w + x0, lm.y * h + y0, lm.z * w] for lm in lms], dtype=np.float32)
        hands.append(Hand(pts, handed[0].category_name, float(handed[0].score)))
    return hands


def detect_hands(landmarker, rgb, tiles=False, timestamp_ms=None):
    """Détecte les mains. Avec tiles=True, si rien n'est trouvé sur l'image entière,
    on la parcourt en 3x3 fenêtres (moitié de la taille, recouvrement 50 %) :
    les mains sont souvent petites dans HaGRID et le détecteur travaille en basse résolution."""
    h, w = rgb.shape[:2]
    hands = _collect(_run(landmarker, rgb, timestamp_ms), 0, 0, w, h)
    if hands or not tiles:
        return hands
    cw, ch = w // 2, h // 2
    for y0 in (0, h // 4, h // 2):
        for x0 in (0, w // 4, w // 2):
            crop = rgb[y0:y0 + ch, x0:x0 + cw]
            hands += _collect(_run(landmarker, crop), x0, y0, cw, ch)
    return hands


def select_main_hand(hands):
    """Dans HaGRID, la main qui fait le geste est levée : on garde la plus haute."""
    if not hands:
        return None
    return min(hands, key=lambda hd: hd.points[:, 1].mean())


# --------------------------------------------------------------------------- caractéristiques

def _angle(a, b, c):
    """Angle (radians) au point b entre les segments b->a et b->c."""
    v1, v2 = a - b, c - b
    cos = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)
    return np.arccos(np.clip(cos, -1.0, 1.0))


def landmarks_to_features(points, handedness):
    """Vecteur de 96 caractéristiques invariant à la position, à l'échelle et à la main (G/D)."""
    p = np.asarray(points, dtype=np.float64).copy()
    if handedness == "Left":                 # on ramène tout à une main droite
        p[:, 0] = -p[:, 0]
    p -= p[0]                                # origine = poignet
    scale = np.linalg.norm(p[9, :2])         # taille de la paume (poignet -> base du majeur)
    p /= scale if scale > 1e-6 else 1.0

    coords_xy = p[1:, :2].ravel()            # 40 : forme globale de la main
    coords_z = p[1:, 2]                      # 20 : profondeur relative

    # 5 : extension de chaque doigt (bout éloigné du poignet = doigt tendu)
    extension = [np.linalg.norm(p[tip, :2]) / (np.linalg.norm(p[mcp, :2]) + 1e-6)
                 for mcp, _, _, tip in FINGERS.values()]

    # 15 : flexion aux 3 articulations de chaque doigt
    flexion = []
    for a, b, c, d in FINGERS.values():
        flexion += [_angle(p[0], p[a], p[b]), _angle(p[a], p[b], p[c]), _angle(p[b], p[c], p[d])]

    # 4 : écartement entre doigts voisins (distingue "feuille" doigts écartés de "stop" doigts serrés)
    dirs = [p[d, :2] - p[a, :2] for a, _, _, d in FINGERS.values()]
    spread = [_angle(dirs[i], np.zeros(2), dirs[i + 1]) for i in range(4)]

    # 10 : distances entre bouts de doigts
    tips = p[FINGER_TIPS, :2]
    tip_dists = [np.linalg.norm(tips[i] - tips[j]) for i in range(5) for j in range(i + 1, 5)]

    # 2 : orientation de la main dans l'image (pouce vers le haut vs poing de face, etc.)
    theta = np.arctan2(p[9, 1], p[9, 0])
    orientation = [np.sin(theta), np.cos(theta)]

    return np.concatenate([coords_xy, coords_z, extension, flexion, spread,
                           tip_dists, orientation]).astype(np.float32)


# --------------------------------------------------------------------------- affichage

def draw_hand(bgr, points, color=(0, 255, 0)):
    pts = [(int(x), int(y)) for x, y, _ in points]
    for i, j in HAND_CONNECTIONS:
        cv2.line(bgr, pts[i], pts[j], color, 2)
    for pt in pts:
        cv2.circle(bgr, pt, 4, (0, 0, 255), -1)
    return bgr
