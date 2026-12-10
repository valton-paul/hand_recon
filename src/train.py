"""Étape 2 : entraîne et compare plusieurs classifieurs sur les caractéristiques de la main.

- Hyperparamètres choisis sur le split "val" (PredefinedSplit), puis réentraînement sur train+val.
- Évaluation sur "test" de deux façons :
    * précision sur les images où une main a été détectée ;
    * précision de bout en bout : une image sans main détectée compte comme une erreur.

Sorties : models/gesture_classifier.joblib, outputs/results.json, outputs/confusion_*.png
"""

import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, PredefinedSplit
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from config import CLASS_NAMES, CLASSES, CLASSIFIER_PATH, FEATURES_DIR, OUTPUTS_DIR
from hand_features import landmarks_to_features

NOT_DETECTED = len(CLASS_NAMES)   # indice "pas de main détectée"


def load_split(split):
    path = FEATURES_DIR / f"{split}.npz"
    if not path.exists():
        raise SystemExit(f"{path} introuvable : lancer extract_features.py d'abord.")
    d = np.load(path, allow_pickle=False)
    y_all = np.array([CLASS_NAMES.index(lbl) for lbl in d["labels"]])
    det = d["detected"]
    X = np.stack([landmarks_to_features(lm, hd)
                  for lm, hd in zip(d["landmarks"][det], d["handedness"][det])])
    return X, y_all[det], y_all, det


def candidate_models():
    def pipe(clf):
        return Pipeline([("scaler", StandardScaler()), ("clf", clf)])

    return {
        "knn": (pipe(KNeighborsClassifier()),
                {"clf__n_neighbors": [3, 5, 9, 15], "clf__weights": ["uniform", "distance"]}),
        # calibration -> predict_proba disponible pour la démo
        "svm_rbf": (pipe(CalibratedClassifierCV(SVC(random_state=0), ensemble=False)),
                    {"clf__estimator__C": [1, 10, 100],
                     "clf__estimator__gamma": ["scale", 0.003, 0.01, 0.03]}),
        "random_forest": (pipe(RandomForestClassifier(n_estimators=400, n_jobs=-1, random_state=0)),
                          {"clf__max_depth": [None, 20], "clf__min_samples_leaf": [1, 3]}),
        "mlp": (pipe(MLPClassifier(max_iter=2000, early_stopping=True, random_state=0)),
                {"clf__hidden_layer_sizes": [(128,), (128, 64), (256, 128)],
                 "clf__alpha": [1e-4, 1e-3, 1e-2]}),
    }


def plot_confusion(y_true, y_pred, title, path):
    labels = list(range(len(CLASS_NAMES) + 1))
    cm = confusion_matrix(y_true, y_pred, labels=labels)[: len(CLASS_NAMES)]  # lignes = vraies classes
    cm_norm = cm / cm.sum(axis=1, keepdims=True)
    names = [CLASSES[c] for c in CLASS_NAMES]

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(labels, names + ["non détecté"], rotation=45, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("Prédiction")
    ax.set_ylabel("Vérité")
    ax.set_title(title)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm[i, j]:
                ax.text(j, i, f"{cm_norm[i, j]:.0%}\n({cm[i, j]})", ha="center", va="center",
                        fontsize=8, color="white" if cm_norm[i, j] > 0.5 else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    X_tr, y_tr, _, _ = load_split("train")
    X_va, y_va, _, _ = load_split("val")
    X_te, y_te, y_te_all, det_te = load_split("test")
    print(f"Caractéristiques : {X_tr.shape[1]} | train {len(X_tr)} | val {len(X_va)} | test {len(X_te)}"
          f" (sur {len(y_te_all)} images, {det_te.mean():.1%} avec main détectée)")

    X_trva = np.concatenate([X_tr, X_va])
    y_trva = np.concatenate([y_tr, y_va])
    split = PredefinedSplit(np.r_[np.full(len(X_tr), -1), np.zeros(len(X_va))])

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    results, best_name, best_model = {}, None, None
    for name, (model, grid) in candidate_models().items():
        search = GridSearchCV(model, grid, cv=split, scoring="accuracy", n_jobs=-1, refit=True)
        search.fit(X_trva, y_trva)

        pred = search.predict(X_te)
        pred_all = np.full(len(y_te_all), NOT_DETECTED)
        pred_all[det_te] = pred
        results[name] = {
            "best_params": search.best_params_,
            "val_accuracy": round(float(search.best_score_), 4),
            "test_accuracy_detected": round(float(accuracy_score(y_te, pred)), 4),
            "test_accuracy_end_to_end": round(float(accuracy_score(y_te_all, pred_all)), 4),
        }
        print(f"\n== {name} ==  {results[name]}")
        plot_confusion(y_te_all, pred_all, f"{name} (test, bout en bout)",
                       OUTPUTS_DIR / f"confusion_{name}.png")

        if best_name is None or search.best_score_ > results[best_name]["val_accuracy"]:
            best_name, best_model = name, search.best_estimator_

    # Le meilleur modèle est choisi sur la validation, jamais sur le test.
    print(f"\nMeilleur modèle (validation) : {best_name}")
    pred = best_model.predict(X_te)
    print(classification_report(y_te, pred, target_names=[CLASSES[c] for c in CLASS_NAMES]))

    CLASSIFIER_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": best_model, "classes": CLASS_NAMES, "name": best_name}, CLASSIFIER_PATH)
    results["best"] = best_name
    results["detection_rate_test"] = round(float(det_te.mean()), 4)
    (OUTPUTS_DIR / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"Modèle -> {CLASSIFIER_PATH}\nRésultats -> {OUTPUTS_DIR}")


if __name__ == "__main__":
    main()
