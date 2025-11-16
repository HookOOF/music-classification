"""
Music Genre Classification — reproducible experiment pipeline.

Runs the full study on the GTZAN low-level audio-feature dataset:
  - loads the pre-extracted 30-second GTZAN features (1000 tracks, 10 genres);
  - trains a baseline + five classical ML classifiers;
  - evaluates with a stratified 80/20 hold-out AND 5-fold stratified CV;
  - produces per-class metrics, a confusion matrix, Random-Forest feature
    importances and a feature-group ablation;
  - writes every number the paper cites to results/results.json and renders
    all figures to results/figures/*.png.

Everything is deterministic (RANDOM_STATE = 42) so the reported numbers are
exactly reproducible with `python src/run_experiments.py`.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")

RANDOM_STATE = 42
TEST_SIZE = 0.20
N_FOLDS = 5

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "gtzan_features" / "features_30_sec.csv"
RESULTS = ROOT / "results"
FIGS = RESULTS / "figures"
RESULTS.mkdir(exist_ok=True)
FIGS.mkdir(parents=True, exist_ok=True)

GENRES = ["blues", "classical", "country", "disco", "hiphop",
          "jazz", "metal", "pop", "reggae", "rock"]

# Canonical low-level feature groups (used for the ablation study).
FEATURE_GROUPS = {
    "MFCC": lambda c: c.startswith("mfcc"),
    "Chroma": lambda c: c.startswith("chroma_stft"),
    "Spectral centroid": lambda c: c.startswith("spectral_centroid"),
    "Spectral bandwidth": lambda c: c.startswith("spectral_bandwidth"),
    "Spectral rolloff": lambda c: c.startswith("rolloff"),
    "Zero-crossing rate": lambda c: c.startswith("zero_crossing_rate"),
    "Tempo": lambda c: c == "tempo",
    "RMS energy": lambda c: c.startswith("rms"),
    "Harmony/Perceptr": lambda c: c.startswith("harmony") or c.startswith("perceptr"),
}


def load_data():
    df = pd.read_csv(DATA)
    # drop non-feature columns
    drop = [c for c in ("filename", "length") if c in df.columns]
    y_raw = df["label"].values
    X = df.drop(columns=drop + ["label"])
    feat_names = list(X.columns)
    le = LabelEncoder()
    # keep the canonical genre order for stable confusion-matrix axes
    le.fit(GENRES)
    y = le.transform(y_raw)
    return X.values.astype(float), y, feat_names, le


def build_models():
    return {
        "Baseline (stratified)": DummyClassifier(strategy="stratified", random_state=RANDOM_STATE),
        "Logistic Regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=5000, C=1.0, random_state=RANDOM_STATE)),
        "k-NN (k=5)": make_pipeline(
            StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
        "SVM (RBF)": make_pipeline(
            StandardScaler(), SVC(kernel="rbf", C=10.0, gamma="scale", random_state=RANDOM_STATE)),
        "Random Forest": make_pipeline(
            StandardScaler(), RandomForestClassifier(
                n_estimators=500, random_state=RANDOM_STATE, n_jobs=-1)),
    }


def maybe_add_xgboost(models):
    try:
        from xgboost import XGBClassifier
        models["XGBoost"] = make_pipeline(
            StandardScaler(),
            XGBClassifier(
                n_estimators=400, max_depth=6, learning_rate=0.1,
                subsample=0.9, colsample_bytree=0.9, eval_metric="mlogloss",
                tree_method="hist", random_state=RANDOM_STATE, n_jobs=-1))
        print("  + XGBoost available")
    except Exception as e:  # pragma: no cover
        print(f"  ! XGBoost unavailable ({e}); skipping")
    return models


def main():
    print("Loading real GTZAN 30-sec features ...")
    X, y, feat_names, le = load_data()
    print(f"  matrix: {X.shape[0]} tracks x {X.shape[1]} features, {len(le.classes_)} genres")

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)
    print(f"  split: train={X_tr.shape[0]}  test={X_te.shape[0]} (stratified)")

    models = maybe_add_xgboost(build_models())
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    results = {
        "meta": {
            "dataset": "GTZAN Genre Collection (pre-extracted 30-sec features)",
            "n_samples": int(X.shape[0]), "n_features": int(X.shape[1]),
            "n_classes": int(len(le.classes_)), "genres": list(le.classes_),
            "test_size": TEST_SIZE, "n_folds": N_FOLDS, "random_state": RANDOM_STATE,
            "chance_accuracy": round(1.0 / len(le.classes_), 4),
        },
        "models": {}, "per_class": {}, "confusion_pairs": [],
        "feature_importance": [], "ablation": {},
    }

    print("\nTraining / evaluating models (hold-out + %d-fold CV):" % N_FOLDS)
    fitted = {}
    for name, model in models.items():
        cv = cross_validate(model, X_tr, y_tr, cv=skf,
                            scoring=["accuracy", "f1_macro"], n_jobs=-1)
        model.fit(X_tr, y_tr)
        fitted[name] = model
        y_pred = model.predict(X_te)
        acc = accuracy_score(y_te, y_pred)
        f1m = f1_score(y_te, y_pred, average="macro")
        f1w = f1_score(y_te, y_pred, average="weighted")
        results["models"][name] = {
            "test_accuracy": round(float(acc), 4),
            "test_macro_f1": round(float(f1m), 4),
            "test_weighted_f1": round(float(f1w), 4),
            "cv_accuracy_mean": round(float(cv["test_accuracy"].mean()), 4),
            "cv_accuracy_std": round(float(cv["test_accuracy"].std()), 4),
            "cv_macro_f1_mean": round(float(cv["test_f1_macro"].mean()), 4),
            "cv_macro_f1_std": round(float(cv["test_f1_macro"].std()), 4),
        }
        print(f"  {name:24s} test acc={acc:.3f} macroF1={f1m:.3f} | "
              f"CV acc={cv['test_accuracy'].mean():.3f}+/-{cv['test_accuracy'].std():.3f}")

    # ----- best model (excluding baseline) -----
    ranked = sorted(
        [(n, r["test_accuracy"]) for n, r in results["models"].items()
         if not n.startswith("Baseline")],
        key=lambda t: t[1], reverse=True)
    best_name = ranked[0][0]
    results["meta"]["best_model"] = best_name
    print(f"\nBest model: {best_name}")

    best = fitted[best_name]
    y_pred = best.predict(X_te)

    # ----- per-class report -----
    rep = classification_report(y_te, y_pred, target_names=le.classes_,
                                output_dict=True, zero_division=0)
    for g in le.classes_:
        results["per_class"][g] = {
            "precision": round(rep[g]["precision"], 3),
            "recall": round(rep[g]["recall"], 3),
            "f1": round(rep[g]["f1-score"], 3),
            "support": int(rep[g]["support"]),
        }

    # ----- confusion matrix + most-confused pairs -----
    cm = confusion_matrix(y_te, y_pred, labels=range(len(le.classes_)))
    results["confusion_matrix"] = cm.tolist()
    pairs = []
    for i in range(len(le.classes_)):
        for j in range(len(le.classes_)):
            if i != j and cm[i, j] > 0:
                pairs.append((le.classes_[i], le.classes_[j], int(cm[i, j])))
    pairs.sort(key=lambda t: t[2], reverse=True)
    results["confusion_pairs"] = [
        {"true": t, "pred": p, "count": c} for t, p, c in pairs[:8]]

    # ----- RF feature importance (own RF, robust regardless of best model) -----
    rf = make_pipeline(StandardScaler(), RandomForestClassifier(
        n_estimators=500, random_state=RANDOM_STATE, n_jobs=-1))
    rf.fit(X_tr, y_tr)
    imp = rf.named_steps["randomforestclassifier"].feature_importances_
    order = np.argsort(imp)[::-1]
    results["feature_importance"] = [
        {"feature": feat_names[k], "importance": round(float(imp[k]), 4)}
        for k in order[:15]]

    # ----- feature-group ablation (RF, hold-out accuracy per group) -----
    print("\nFeature-group ablation (Random Forest, single group each):")
    for gname, pred in FEATURE_GROUPS.items():
        cols = [k for k, c in enumerate(feat_names) if pred(c)]
        if not cols:
            continue
        m = make_pipeline(StandardScaler(), RandomForestClassifier(
            n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1))
        m.fit(X_tr[:, cols], y_tr)
        a = accuracy_score(y_te, m.predict(X_te[:, cols]))
        results["ablation"][gname] = {"n_features": len(cols),
                                      "accuracy": round(float(a), 4)}
        print(f"  {gname:22s} ({len(cols):2d} feats) acc={a:.3f}")

    # ================= FIGURES =================
    _fig_model_comparison(results, FIGS / "model_comparison.png")
    _fig_confusion(cm, le.classes_, best_name, FIGS / "confusion_matrix.png")
    _fig_importance(results["feature_importance"], FIGS / "feature_importance.png")
    _fig_ablation(results["ablation"], FIGS / "ablation.png")
    _fig_perclass(results["per_class"], FIGS / "per_class_f1.png")

    (RESULTS / "results.json").write_text(json.dumps(results, indent=2))
    print(f"\nWrote {RESULTS/'results.json'} and 5 figures to {FIGS}")
    return results


# --------------------------- plotting helpers ---------------------------
def _fig_model_comparison(results, path):
    names, acc, f1 = [], [], []
    for n, r in results["models"].items():
        names.append(n.replace(" (stratified)", ""))
        acc.append(r["test_accuracy"])
        f1.append(r["test_macro_f1"])
    idx = np.argsort(acc)
    names = [names[i] for i in idx]; acc = [acc[i] for i in idx]; f1 = [f1[i] for i in idx]
    y = np.arange(len(names)); h = 0.38
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.barh(y + h/2, acc, h, label="Accuracy", color="#3b6ea5")
    ax.barh(y - h/2, f1, h, label="Macro-F1", color="#c46a3f")
    ax.axvline(results["meta"]["chance_accuracy"], ls="--", color="grey", lw=1, label="Chance (0.10)")
    ax.set_yticks(y); ax.set_yticklabels(names, fontsize=9)
    ax.set_xlabel("Score"); ax.set_xlim(0, 1)
    ax.set_title("Model comparison on GTZAN (test set)")
    ax.legend(fontsize=8, loc="lower right"); fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


def _fig_confusion(cm, classes, best, path):
    cmn = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes))); ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(classes, fontsize=8)
    for i in range(len(classes)):
        for j in range(len(classes)):
            v = cm[i, j]
            if v:
                ax.text(j, i, str(v), ha="center", va="center", fontsize=7,
                        color="white" if cmn[i, j] > 0.5 else "black")
    ax.set_xlabel("Predicted genre"); ax.set_ylabel("True genre")
    ax.set_title(f"Confusion matrix — {best}")
    fig.colorbar(im, fraction=0.046, pad=0.04); fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


def _fig_importance(imp, path):
    names = [d["feature"] for d in imp][::-1]
    vals = [d["importance"] for d in imp][::-1]
    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    ax.barh(names, vals, color="#2e7d5b")
    ax.set_xlabel("Gini importance"); ax.set_title("Random Forest — top-15 features")
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


def _fig_ablation(abl, path):
    items = sorted(abl.items(), key=lambda kv: kv[1]["accuracy"])
    names = [k for k, _ in items]; vals = [v["accuracy"] for _, v in items]
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    ax.barh(names, vals, color="#7a5195")
    ax.axvline(0.10, ls="--", color="grey", lw=1, label="Chance")
    ax.set_xlabel("Accuracy (RF, single feature group)")
    ax.set_title("Feature-group ablation"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


def _fig_perclass(per_class, path):
    items = sorted(per_class.items(), key=lambda kv: kv[1]["f1"])
    names = [k for k, _ in items]; vals = [v["f1"] for _, v in items]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    colors = ["#c0392b" if v < 0.6 else "#27ae60" for v in vals]
    ax.barh(names, vals, color=colors)
    ax.set_xlabel("F1-score"); ax.set_xlim(0, 1)
    ax.set_title("Per-genre F1 (best model)")
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


if __name__ == "__main__":
    main()
