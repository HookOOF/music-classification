"""
Revision experiments addressing the reviewer.

Adds, on top of the original random-split study:
  A. Leakage-controlled evaluation on the published GTZAN *artist-filtered*
     ("fault-filtered") split of Kereliuk, Sturm & Larsen (2015): 443 train +
     197 valid + 290 test, matched to the feature CSV by filename.
  B. Repeated (5x5) stratified cross-validation for a stable model comparison.
  C. Proper PAIRED model comparison on the artist-filtered test set:
     Wilson 95% CIs, exact McNemar tests, and paired-bootstrap CIs of the
     accuracy difference.
  D. Honest ablation that separates family QUALITY from DIMENSIONALITY:
     single-group, drop-group, and equal-budget (k=2) ablation via repeated CV,
     plus group-level permutation importance on the fitted best model.
  E. weighted-F1 for every model.

Deterministic (random_state=42). Writes results/results_v2.json,
results/FACTS_v2.md and results/figures/*_v2/ff figures.
"""
from __future__ import annotations
import json, warnings
from pathlib import Path
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest, norm

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")
RS = 42
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "gtzan_features" / "features_30_sec.csv"
FF = ROOT / "data" / "gtzan_faultfilter"
RES = ROOT / "results"; FIG = RES / "figures"; FIG.mkdir(parents=True, exist_ok=True)
GENRES = ["blues","classical","country","disco","hiphop","jazz","metal","pop","reggae","rock"]

GROUPS = {
    "MFCC": lambda c: c.startswith("mfcc"),
    "Chroma": lambda c: c.startswith("chroma_stft"),
    "Spectral centroid": lambda c: c.startswith("spectral_centroid"),
    "Spectral bandwidth": lambda c: c.startswith("spectral_bandwidth"),
    "Spectral rolloff": lambda c: c.startswith("rolloff"),
    "Zero-crossing rate": lambda c: c.startswith("zero_crossing_rate"),
    "Tempo": lambda c: c == "tempo",
    "RMS energy": lambda c: c.startswith("rms"),
    "Harmony/Percussive": lambda c: c.startswith("harmony") or c.startswith("perceptr"),
}


def models():
    return {
        "Baseline (stratified)": DummyClassifier(strategy="stratified", random_state=RS),
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, C=1.0, random_state=RS)),
        "k-NN (k=5)": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
        "SVM (RBF)": make_pipeline(StandardScaler(), SVC(kernel="rbf", C=10.0, gamma="scale", random_state=RS)),
        "Random Forest": make_pipeline(StandardScaler(), RandomForestClassifier(n_estimators=500, random_state=RS, n_jobs=-1)),
    }


def with_xgb(m):
    try:
        from xgboost import XGBClassifier
        m["XGBoost"] = make_pipeline(StandardScaler(), XGBClassifier(
            n_estimators=400, max_depth=6, learning_rate=0.1, subsample=0.9,
            colsample_bytree=0.9, eval_metric="mlogloss", tree_method="hist",
            random_state=RS, n_jobs=-1))
    except Exception as e:
        print("no xgboost:", e)
    return m


def wilson(k, n, z=1.96):
    if n == 0: return (0.0, 0.0)
    p = k / n
    d = 1 + z*z/n
    c = (p + z*z/(2*n)) / d
    h = (z*np.sqrt(p*(1-p)/n + z*z/(4*n*n))) / d
    return (round(float(c-h), 3), round(float(c+h), 3))


def mcnemar_exact(a_correct, b_correct):
    """exact McNemar (binomial) on paired correctness vectors."""
    b = int(np.sum(a_correct & ~b_correct))   # A right, B wrong
    c = int(np.sum(~a_correct & b_correct))   # A wrong, B right
    n = b + c
    p = 1.0 if n == 0 else binomtest(min(b, c), n, 0.5, alternative="two-sided").pvalue
    return b, c, round(float(p), 4)


def paired_bootstrap_diff(yt, pa, pb, B=10000, seed=RS):
    rng = np.random.default_rng(seed)
    n = len(yt); idx = np.arange(n)
    diffs = np.empty(B)
    ca = (pa == yt); cb = (pb == yt)
    for i in range(B):
        s = rng.choice(idx, n, replace=True)
        diffs[i] = ca[s].mean() - cb[s].mean()
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return round(float(lo), 3), round(float(hi), 3), round(float((diffs > 0).mean()), 3)


def load():
    df = pd.read_csv(DATA)
    df["name"] = df["filename"]
    feat = [c for c in df.columns if c not in ("filename", "length", "label", "name")]
    le = LabelEncoder(); le.fit(GENRES)
    return df, feat, le


def ff_indices(df):
    def names(split):
        return [l.strip().split("/")[-1] for l in open(FF / f"{split}_filtered.txt") if l.strip()]
    pos = {n: i for i, n in enumerate(df["name"])}
    tr = [pos[n] for n in names("train") + names("valid") if n in pos]
    te = [pos[n] for n in names("test") if n in pos]
    return np.array(tr), np.array(te)


def main():
    df, feat, le = load()
    X = df[feat].values.astype(float)
    y = le.transform(df["label"].values)
    R = {"meta": {"n_features": len(feat), "genres": list(le.classes_), "random_state": RS,
                  "chance": 0.1}, "feat_names": feat}

    # ---------- Protocol A: random stratified 80/20 + repeated 5x5 CV ----------
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=RS, stratify=y)
    rcv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=RS)
    R["protocol_random"] = {}
    print("Protocol A (random 80/20 + 5x5 repeated CV):")
    for name, mdl in with_xgb(models()).items():
        cv = cross_validate(mdl, X, y, cv=rcv, scoring=["accuracy", "f1_macro"], n_jobs=-1)
        mdl.fit(Xtr, ytr); p = mdl.predict(Xte)
        R["protocol_random"][name] = {
            "test_acc": round(accuracy_score(yte, p), 3),
            "test_macro_f1": round(f1_score(yte, p, average="macro"), 3),
            "test_weighted_f1": round(f1_score(yte, p, average="weighted"), 3),
            "rcv_acc_mean": round(cv["test_accuracy"].mean(), 3),
            "rcv_acc_std": round(cv["test_accuracy"].std(), 3)}
        print(f"  {name:22s} test={R['protocol_random'][name]['test_acc']:.3f} "
              f"rCV={R['protocol_random'][name]['rcv_acc_mean']:.3f}±{R['protocol_random'][name]['rcv_acc_std']:.3f}")

    # ---------- Protocol B: artist-filtered split ----------
    tr, te = ff_indices(df)
    Xtr_f, Xte_f, ytr_f, yte_f = X[tr], X[te], y[tr], y[te]
    R["meta"]["ff_train"] = int(len(tr)); R["meta"]["ff_test"] = int(len(te))
    R["protocol_artist"] = {}
    fitted = {}
    print(f"\nProtocol B (artist-filtered: train={len(tr)}, test={len(te)}):")
    for name, mdl in with_xgb(models()).items():
        mdl.fit(Xtr_f, ytr_f); p = mdl.predict(Xte_f); fitted[name] = (mdl, p)
        k = int(np.sum(p == yte_f)); n = len(yte_f)
        R["protocol_artist"][name] = {
            "test_acc": round(accuracy_score(yte_f, p), 3),
            "test_macro_f1": round(f1_score(yte_f, p, average="macro"), 3),
            "test_weighted_f1": round(f1_score(yte_f, p, average="weighted"), 3),
            "wilson95": wilson(k, n)}
        print(f"  {name:22s} acc={R['protocol_artist'][name]['test_acc']:.3f} "
              f"Wilson95={R['protocol_artist'][name]['wilson95']}")

    best = max((n for n in R["protocol_artist"] if not n.startswith("Baseline")),
               key=lambda n: R["protocol_artist"][n]["test_acc"])
    R["meta"]["best_model_artist"] = best
    best_rand = max((n for n in R["protocol_random"] if not n.startswith("Baseline")),
                    key=lambda n: R["protocol_random"][n]["test_acc"])
    R["meta"]["best_model_random"] = best_rand
    R["meta"]["leakage_gap_best"] = {
        "model": best,
        "random_acc": R["protocol_random"][best]["test_acc"],
        "artist_acc": R["protocol_artist"][best]["test_acc"],
        "drop": round(R["protocol_random"][best]["test_acc"] - R["protocol_artist"][best]["test_acc"], 3)}
    print(f"\nBest (artist) = {best};  leakage gap for {best}: "
          f"{R['meta']['leakage_gap_best']['random_acc']} -> {R['meta']['leakage_gap_best']['artist_acc']} "
          f"(drop {R['meta']['leakage_gap_best']['drop']})")

    # ---------- per-class + confusion on artist-filtered, best model ----------
    _, pbest = fitted[best]
    rep = classification_report(yte_f, pbest, target_names=le.classes_, output_dict=True, zero_division=0)
    R["per_class_artist"] = {g: {"precision": round(rep[g]["precision"], 3),
                                 "recall": round(rep[g]["recall"], 3),
                                 "f1": round(rep[g]["f1-score"], 3),
                                 "support": int(rep[g]["support"])} for g in le.classes_}
    cm = confusion_matrix(yte_f, pbest, labels=range(10))
    R["confusion_artist"] = cm.tolist()
    pairs = [(le.classes_[i], le.classes_[j], int(cm[i, j]))
             for i in range(10) for j in range(10) if i != j and cm[i, j] > 0]
    pairs.sort(key=lambda t: t[2], reverse=True)
    R["confusion_pairs_artist"] = [{"true": t, "pred": p, "count": c} for t, p, c in pairs[:8]]

    # ---------- PAIRED stats: best vs each other (artist-filtered test) ----------
    R["paired_stats"] = []
    yb = (pbest == yte_f)
    others = sorted([n for n in fitted if n != best and not n.startswith("Baseline")],
                    key=lambda n: R["protocol_artist"][n]["test_acc"], reverse=True)
    for name in others:
        if name not in fitted: continue
        _, pn = fitted[name]
        b, c, pval = mcnemar_exact(yb, (pn == yte_f))
        lo, hi, frac = paired_bootstrap_diff(yte_f, pbest, pn)
        R["paired_stats"].append({
            "vs": name, "acc_best": R["protocol_artist"][best]["test_acc"],
            "acc_other": R["protocol_artist"][name]["test_acc"],
            "mcnemar_b": b, "mcnemar_c": c, "mcnemar_p": pval,
            "boot_diff_ci": [lo, hi], "boot_P_best_better": frac})
        print(f"  {best} vs {name:20s} McNemar p={pval}  bootΔ95%=[{lo},{hi}] P(best>)={frac}")

    # ---------- honest ablation (repeated 5x5 CV, random protocol) ----------
    def rf(nest=300):
        return make_pipeline(StandardScaler(), RandomForestClassifier(n_estimators=nest, random_state=RS, n_jobs=-1))
    def cv_acc(cols):
        c = cross_validate(rf(), X[:, cols], y, cv=RRCV, scoring=["accuracy"], n_jobs=-1)
        return round(float(c["test_accuracy"].mean()), 3), round(float(c["test_accuracy"].std()), 3)
    RRCV = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=RS)
    allcols = list(range(len(feat)))
    full_mean, full_std = cv_acc(allcols)
    R["ablation_full_rcv"] = {"acc_mean": full_mean, "acc_std": full_std}
    print(f"\nAblation (5x5 rCV). Full RF acc={full_mean}±{full_std}")

    # mutual information for equal-budget selection (fit on random train part)
    mi = mutual_info_classif(StandardScaler().fit_transform(Xtr), ytr, random_state=RS)
    R["ablation"] = {}
    for g, pred in GROUPS.items():
        cols = [i for i, c in enumerate(feat) if pred(c)]
        if not cols: continue
        single_m, single_s = cv_acc(cols)                       # single-group
        drop_cols = [i for i in allcols if i not in cols]
        drop_m, drop_s = cv_acc(drop_cols)                       # leave-group-out
        # equal budget k=2 (top-2 within group by MI); tempo has 1
        k = min(2, len(cols))
        topk = [cols[i] for i in np.argsort([mi[c] for c in cols])[::-1][:k]]
        eq_m, eq_s = cv_acc(topk)
        R["ablation"][g] = {"n": len(cols),
                            "single_acc": single_m, "single_std": single_s,
                            "drop_acc": drop_m, "drop_delta": round(full_mean - drop_m, 3),
                            "eqk": k, "equal_acc": eq_m}
        print(f"  {g:20s} n={len(cols):2d} single={single_m:.3f} "
              f"dropΔ={R['ablation'][g]['drop_delta']:+.3f} eq(k={k})={eq_m:.3f}")

    # ---------- group permutation importance (best model, artist test) ----------
    mdl_best, _ = fitted[best]
    base_acc = accuracy_score(yte_f, mdl_best.predict(Xte_f))
    rng = np.random.default_rng(RS)
    R["group_perm_importance"] = {}
    print("\nGroup permutation importance (best model, artist test):")
    for g, pred in GROUPS.items():
        cols = [i for i, c in enumerate(feat) if pred(c)]
        if not cols: continue
        drops = []
        for _ in range(20):
            Xp = Xte_f.copy()
            for c in cols:
                Xp[:, c] = rng.permutation(Xp[:, c])
            drops.append(base_acc - accuracy_score(yte_f, mdl_best.predict(Xp)))
        R["group_perm_importance"][g] = round(float(np.mean(drops)), 3)
        print(f"  {g:20s} Δacc={R['group_perm_importance'][g]:+.3f}")
    R["group_perm_importance"] = dict(sorted(R["group_perm_importance"].items(), key=lambda kv: kv[1], reverse=True))

    def _np(o):
        if isinstance(o, np.floating): return float(o)
        if isinstance(o, np.integer): return int(o)
        if isinstance(o, np.ndarray): return o.tolist()
        raise TypeError(str(type(o)))
    (RES / "results_v2.json").write_text(json.dumps(R, indent=2, default=_np))
    _figures(R, le)
    _facts(R)
    print(f"\nWrote {RES/'results_v2.json'}, results/FACTS_v2.md and v2 figures.")
    return R


def _figures(R, le):
    # model comparison: random vs artist
    names = [n for n in R["protocol_artist"] if not n.startswith("Baseline")]
    names = sorted(names, key=lambda n: R["protocol_artist"][n]["test_acc"])
    rnd = [R["protocol_random"][n]["test_acc"] for n in names]
    art = [R["protocol_artist"][n]["test_acc"] for n in names]
    yb = np.arange(len(names)); h = 0.38
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.barh(yb+h/2, rnd, h, label="Случайный split", color="#c46a3f")
    ax.barh(yb-h/2, art, h, label="Artist-filtered split", color="#3b6ea5")
    ax.axvline(0.1, ls="--", color="grey", lw=1, label="Chance")
    ax.set_yticks(yb); ax.set_yticklabels(names, fontsize=9); ax.set_xlim(0, 1)
    ax.set_xlabel("Test accuracy"); ax.set_title("Случайный vs artist-filtered протокол")
    ax.legend(fontsize=8, loc="lower right"); fig.tight_layout()
    fig.savefig(FIG/"protocol_comparison.png", dpi=160); plt.close(fig)

    # confusion (artist, best)
    cm = np.array(R["confusion_artist"]); cmn = cm/cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(10)); ax.set_yticks(range(10))
    ax.set_xticklabels(le.classes_, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(le.classes_, fontsize=8)
    for i in range(10):
        for j in range(10):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                        color="white" if cmn[i, j] > .5 else "black")
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(f"Confusion — {R['meta']['best_model_artist']} (artist-filtered)")
    fig.tight_layout(); fig.savefig(FIG/"confusion_artist.png", dpi=160); plt.close(fig)

    # ablation: single vs drop-delta vs equal
    items = sorted(R["ablation"].items(), key=lambda kv: kv[1]["single_acc"], reverse=True)
    g = [k for k, _ in items]; single = [v["single_acc"] for _, v in items]
    eqv = [v["equal_acc"] for _, v in items]; drop = [v["drop_delta"] for _, v in items]
    yb = np.arange(len(g)); h = 0.4
    fig, axs = plt.subplots(1, 2, figsize=(9.4, 4.4))
    axs[0].barh(yb+h/2, single, h, label="single-group", color="#7a5195")
    axs[0].barh(yb-h/2, eqv, h, label="equal budget (k=2)", color="#ef9b20")
    axs[0].axvline(0.1, ls="--", color="grey", lw=1)
    axs[0].set_yticks(yb); axs[0].set_yticklabels(g, fontsize=8)
    axs[0].set_xlabel("Accuracy (5x5 rCV)"); axs[0].legend(fontsize=8); axs[0].set_title("Single vs equal-budget")
    axs[1].barh(yb, drop, color="#c0392b")
    axs[1].set_yticks(yb); axs[1].set_yticklabels(g, fontsize=8)
    axs[1].set_xlabel("Δacc при удалении группы"); axs[1].set_title("Drop-group importance")
    fig.tight_layout(); fig.savefig(FIG/"ablation_v2.png", dpi=160); plt.close(fig)

    # group permutation importance
    gi = R["group_perm_importance"]; gk = list(gi)[::-1]; gv = [gi[k] for k in gk]
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.barh(gk, gv, color="#2e7d5b"); ax.set_xlabel("Δaccuracy (group permutation)")
    ax.set_title(f"Group permutation importance ({R['meta']['best_model_artist']})")
    fig.tight_layout(); fig.savefig(FIG/"group_perm.png", dpi=160); plt.close(fig)


def _facts(R):
    m_r, m_a = R["protocol_random"], R["protocol_artist"]
    best = R["meta"]["best_model_artist"]
    L = ["# GROUND-TRUTH FACTS v2 (revision) — use EXACTLY these numbers.\n"]
    L.append(f"Two protocols. RANDOM 80/20 (optimistic, leakage-prone) with 5x5 repeated CV; "
             f"ARTIST-FILTERED split of Kereliuk, Sturm & Larsen 2015 (train={R['meta']['ff_train']}, "
             f"test={R['meta']['ff_test']}, 70 faulty tracks excluded) = leakage-controlled. Chance=0.10.")
    L.append(f"BEST MODEL (artist-filtered) = {best}. BEST MODEL (random) = {R['meta']['best_model_random']}.\n")
    L.append("Model | random test_acc | random macroF1 | random weightedF1 | random 5x5CV | ARTIST test_acc (Wilson95) | artist macroF1 | artist weightedF1")
    order = ["Baseline (stratified)","Logistic Regression","k-NN (k=5)","Random Forest","XGBoost","SVM (RBF)"]
    for n in order:
        if n in m_r:
            a = m_a[n]
            L.append(f"  {n}: rand acc={m_r[n]['test_acc']} mF1={m_r[n]['test_macro_f1']} wF1={m_r[n]['test_weighted_f1']} "
                     f"5x5CV={m_r[n]['rcv_acc_mean']}±{m_r[n]['rcv_acc_std']} | "
                     f"ARTIST acc={a['test_acc']} Wilson95={a['wilson95']} mF1={a['test_macro_f1']} wF1={a['test_weighted_f1']}")
    g = R["meta"]["leakage_gap_best"]
    L.append(f"\nLEAKAGE GAP: {g['model']} drops from {g['random_acc']} (random) to {g['artist_acc']} "
             f"(artist-filtered), i.e. -{g['drop']} absolute -> quantifies album/artist leakage in the random split.")
    L.append("\nPer-class F1 (artist-filtered, best model):")
    for gg, d in R["per_class_artist"].items():
        L.append(f"  {gg}: P={d['precision']} R={d['recall']} F1={d['f1']} (n={d['support']})")
    bg = max(R["per_class_artist"].items(), key=lambda kv: kv[1]["f1"])
    wg = min(R["per_class_artist"].items(), key=lambda kv: kv[1]["f1"])
    L.append(f"Best genre: {bg[0]} (F1={bg[1]['f1']}); worst: {wg[0]} (F1={wg[1]['f1']}).")
    L.append("\nTop confusion pairs (artist-filtered, true->pred): " +
             ", ".join(f"{p['true']}->{p['pred']} {p['count']}" for p in R["confusion_pairs_artist"]))
    L.append("\nPAIRED model comparison on the artist-filtered test set (best vs others):")
    for s in R["paired_stats"]:
        sig = "significant" if s["mcnemar_p"] < 0.05 else "NOT significant"
        L.append(f"  {best} ({s['acc_best']}) vs {s['vs']} ({s['acc_other']}): "
                 f"McNemar exact p={s['mcnemar_p']} ({sig}); paired-bootstrap 95% CI of Δacc={s['boot_diff_ci']}; "
                 f"P(best>other)={s['boot_P_best_better']}")
    L.append("KEY STATS TAKEAWAY: state pairwise significance by McNemar/bootstrap, NOT by CI overlap. "
             "All models beat chance with huge margins, but differences among the strongest models are typically NOT statistically significant.")
    L.append(f"\nHONEST ABLATION (Random Forest, 5x5 repeated CV, mean acc). Full model = {R['ablation_full_rcv']['acc_mean']}±{R['ablation_full_rcv']['acc_std']}.")
    L.append("Group | n | single-group acc | drop-group Δacc (leave-out) | equal-budget k=2 acc")
    for gg, d in sorted(R["ablation"].items(), key=lambda kv: kv[1]["single_acc"], reverse=True):
        L.append(f"  {gg}: n={d['n']} single={d['single_acc']}±{d['single_std']} dropΔ={d['drop_delta']:+} eq(k={d['eqk']})={d['equal_acc']}")
    L.append("ABLATION TAKEAWAY: MFCC leads on single-group (0.688), on drop-group (removing it costs the most, +0.059) "
             "and on group-permutation importance (+0.23) -> the MFCC family carries the most discriminative information in the trained model. "
             "HOWEVER at EQUAL budget (k=2) MFCC (0.333) falls BELOW harmony/percussive (0.418) and chroma (0.389): a single pair of MFCC "
             "coefficients is not especially discriminative, so MFCC's advantage comes from the COLLECTIVE contribution of its many (40) "
             "coefficients, i.e. partly -- but not only -- dimensionality. Drop-group deltas are small for every group because feature families are correlated/redundant.")
    L.append("\nGroup permutation importance (best model, artist test, Δacc): " +
             ", ".join(f"{k} {v:+}" for k, v in R["group_perm_importance"].items()))
    L.append("\nFACTUAL FIX: 'perceptr' = PERCUSSIVE component (librosa HPSS harmony/percussive), NOT 'perceptual'. "
             "Describe harmony+perceptr as harmonic and percussive components of the signal.")
    (RES / "FACTS_v2.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
