"""
Second-revision experiments (addressing reviewer round 2).

Adds to results_v2.json (in place):
  A. MATCHED random control: same 930 fault-filtered tracks, same 640/290 sizes,
     stratified by genre, averaged over 10 seeds. The difference
     matched-random - artist-filtered isolates the ARTIST-FILTER effect while
     holding dataset size, faulty-track removal and class balance constant.
  B. Holm correction of the four McNemar p-values.
  C. Gini feature importance recomputed on the ARTIST-FILTERED training set
     (so the importance table matches the honest protocol).
  D. Baseline 5x5-CV accuracy std at full precision (sanity check).
Also regenerates the protocol-comparison figure with three protocols.
Deterministic. Run after run_analysis_v2.py.
"""
from __future__ import annotations
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate, train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.pipeline import make_pipeline

import importlib.util
spec = importlib.util.spec_from_file_location("v2", Path(__file__).with_name("run_analysis_v2.py"))
v2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(v2)

RS = 42
ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"; FIG = RES / "figures"
GENRES = v2.GENRES
SEEDS = list(range(50))


def main():
    R = json.load(open(RES / "results_v2.json"))
    df, feat, le = v2.load()
    X = df[feat].values.astype(float); y = le.transform(df["label"].values)
    tr, te = v2.ff_indices(df)
    pool = np.concatenate([tr, te])                 # 930 fault-filtered tracks
    Xp, yp = X[pool], y[pool]
    n_test = int(len(te)); n_train = int(len(tr))    # 290 / 640

    # ---------- A. matched random control (same 930, same sizes, 10 seeds) ----------
    print(f"Matched control: {len(pool)} tracks, {n_train}/{n_test}, {len(SEEDS)} seeds")
    R["protocol_matched"] = {}
    base_models = v2.with_xgb(v2.models())
    for name, mdl in base_models.items():
        accs, f1s = [], []
        for sd in SEEDS:
            Xtr, Xte, ytr, yte = train_test_split(
                Xp, yp, test_size=n_test, train_size=n_train, random_state=sd, stratify=yp)
            m = clone(mdl); m.fit(Xtr, ytr); p = m.predict(Xte)
            accs.append(accuracy_score(yte, p)); f1s.append(f1_score(yte, p, average="macro"))
        R["protocol_matched"][name] = {
            "acc_mean": round(float(np.mean(accs)), 3), "acc_std": round(float(np.std(accs)), 3),
            "macro_f1_mean": round(float(np.mean(f1s)), 3)}
        a_art = R["protocol_artist"][name]["test_acc"]
        R["protocol_matched"][name]["artist_effect"] = round(float(np.mean(accs)) - a_art, 3)
        print(f"  {name:22s} matched={R['protocol_matched'][name]['acc_mean']:.3f}"
              f"±{R['protocol_matched'][name]['acc_std']:.3f}  artist={a_art:.3f}"
              f"  artist-effect={R['protocol_matched'][name]['artist_effect']:+.3f}")

    # decomposition of the total gap for the two headline models
    R["gap_decomposition"] = {}
    for name in ("SVM (RBF)", "XGBoost"):
        rnd = R["protocol_random"][name]["test_acc"]       # naive 1000, 800/200
        mat = R["protocol_matched"][name]["acc_mean"]      # 930, 640/290, random
        art = R["protocol_artist"][name]["test_acc"]       # 930, 640/290, artist
        R["gap_decomposition"][name] = {
            "random_1000": rnd, "matched_930": mat, "artist_930": art,
            "total_gap": round(rnd - art, 3),
            "size_and_cleaning": round(rnd - mat, 3),    # naive->matched (design differences)
            "artist_filter": round(mat - art, 3)}        # matched->artist (leakage)
        print(f"  gap[{name}]: total {rnd-art:+.3f} = size/cleaning {rnd-mat:+.3f} + artist-filter {mat-art:+.3f}")

    # ---------- A2. per-model artist-filter share + theoretical chance ----------
    shares = {}
    for name in ["Logistic Regression", "k-NN (k=5)", "Random Forest", "XGBoost", "SVM (RBF)"]:
        total = R["protocol_random"][name]["test_acc"] - R["protocol_artist"][name]["test_acc"]
        eff = R["protocol_matched"][name]["artist_effect"]
        shares[name] = round(eff / total, 3) if total > 0 else None
    R["artist_filter_share"] = shares
    vals = [v for v in shares.values() if v is not None]
    R["meta"]["artist_filter_share_range"] = [round(min(vals), 2), round(max(vals), 2)]
    R["meta"]["artist_filter_share_leaders"] = {n: shares[n] for n in ("XGBoost", "SVM (RBF)")}
    print("Artist-filter share of total gap:", {k: f"{v:.0%}" for k, v in shares.items()})

    def chance(idx):
        c = np.bincount(y[idx], minlength=10) / len(idx)
        return round(float((c ** 2).sum()), 4)
    R["meta"]["theoretical_chance"] = {"naive_test": 0.10, "artist_test": chance(te)}
    print("Theoretical chance (sum p_c^2): artist test =", R["meta"]["theoretical_chance"]["artist_test"])

    # ---------- A3. LEAKAGE-CONTROLLED ablation on the artist-filtered split ----------
    Xtr_a, Xte_a, ytr_a, yte_a = X[tr], X[te], y[tr], y[te]
    def rf(nest=500):  # match the main Random Forest (Table 1) so full-model == 0.493
        return make_pipeline(StandardScaler(), RandomForestClassifier(n_estimators=nest, random_state=RS, n_jobs=-1))
    def acc_on(cols):
        m = rf(); m.fit(Xtr_a[:, cols], ytr_a)
        return round(float(accuracy_score(yte_a, m.predict(Xte_a[:, cols]))), 3)
    allcols = list(range(len(feat)))
    full_a = acc_on(allcols)
    mi = mutual_info_classif(StandardScaler().fit_transform(Xtr_a), ytr_a, random_state=RS)
    R["ablation_artist_full"] = full_a
    R["ablation_artist"] = {}
    print(f"Leakage-controlled ablation (artist-filtered 640->290). Full = {full_a}")
    for g, pred in v2.GROUPS.items():
        cols = [i for i, c in enumerate(feat) if pred(c)]
        if not cols:
            continue
        single = acc_on(cols)
        drop = acc_on([i for i in allcols if i not in cols])
        k = min(2, len(cols))
        topk = [cols[i] for i in np.argsort([mi[c] for c in cols])[::-1][:k]]
        eq = acc_on(topk)
        R["ablation_artist"][g] = {"n": len(cols), "single_acc": single,
                                   "drop_delta": round(full_a - drop, 3), "eqk": k, "equal_acc": eq}
        print(f"  {g:20s} single={single:.3f} dropΔ={full_a-drop:+.3f} eq(k={k})={eq:.3f}")

    # ---------- B. Holm correction of the 4 McNemar tests ----------
    ps = [(i, s["mcnemar_p"]) for i, s in enumerate(R["paired_stats"])]
    order = sorted(ps, key=lambda t: t[1]); m = len(order)
    running = 0.0
    holm = {}
    for rank, (i, p) in enumerate(order):
        adj = (m - rank) * p
        running = max(running, adj)
        holm[i] = round(min(1.0, running), 4)
    for i, s in enumerate(R["paired_stats"]):
        s["mcnemar_p_holm"] = holm[i]
        s["holm_significant"] = bool(holm[i] < 0.05)
    print("Holm-adjusted McNemar p:", [ (R['paired_stats'][i]['vs'], holm[i]) for i in range(m) ])

    # ---------- C. Gini importance on the artist-filtered TRAIN set ----------
    rf = make_pipeline(StandardScaler(), RandomForestClassifier(
        n_estimators=500, random_state=RS, n_jobs=-1))
    rf.fit(X[tr], y[tr])
    imp = rf.named_steps["randomforestclassifier"].feature_importances_
    o = np.argsort(imp)[::-1]
    R["gini_importance_artist"] = [
        {"feature": feat[k], "importance": round(float(imp[k]), 4)} for k in o[:10]]
    R["meta"]["gini_protocol"] = "artist-filtered training set (640 tracks)"
    print("Gini top-3 (artist train):", [d["feature"] for d in R["gini_importance_artist"][:3]])

    # ---------- D. baseline 5x5-CV std at full precision ----------
    skf = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=RS)
    cvb = cross_validate(DummyClassifier(strategy="stratified", random_state=RS),
                         X, y, cv=skf, scoring=["accuracy"], n_jobs=-1)
    bmean, bstd = float(cvb["test_accuracy"].mean()), float(cvb["test_accuracy"].std())
    R["protocol_random"]["Baseline (stratified)"]["rcv_acc_mean"] = round(bmean, 4)
    R["protocol_random"]["Baseline (stratified)"]["rcv_acc_std"] = round(bstd, 4)
    R["meta"]["baseline_cv_precise"] = {"mean": round(bmean, 4), "std": round(bstd, 4)}
    print(f"Baseline 5x5-CV acc = {bmean:.4f} ± {bstd:.4f} (full precision)")

    json.dump(R, open(RES / "results_v2.json", "w"), indent=2)
    _fig_three_protocols(R, le)
    _facts_append(R)
    print("Updated results_v2.json, protocol_comparison figure and FACTS_v2.md.")
    return R


def _fig_three_protocols(R, le):
    names = [n for n in R["protocol_artist"] if not n.startswith("Baseline")]
    names = sorted(names, key=lambda n: R["protocol_artist"][n]["test_acc"])
    rnd = [R["protocol_random"][n]["test_acc"] for n in names]
    mat = [R["protocol_matched"][n]["acc_mean"] for n in names]
    art = [R["protocol_artist"][n]["test_acc"] for n in names]
    yb = np.arange(len(names)); h = 0.26
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    ax.barh(yb + h, rnd, h, label="Случайный (1000, 800/200)", color="#c46a3f")
    ax.barh(yb, mat, h, label="Matched random (930, 640/290)", color="#e0b050")
    ax.barh(yb - h, art, h, label="Artist-filtered (930, 640/290)", color="#3b6ea5")
    ax.axvline(0.1, ls="--", color="grey", lw=1, label="Chance")
    ax.set_yticks(yb); ax.set_yticklabels(names, fontsize=9); ax.set_xlim(0, 1)
    ax.set_xlabel("Test accuracy"); ax.set_title("Три протокола: наивный, matched-random, artist-filtered")
    ax.legend(fontsize=7.5, loc="lower right"); fig.tight_layout()
    fig.savefig(FIG / "protocol_comparison.png", dpi=160); plt.close(fig)


def _facts_append(R):
    L = ["\n\n# ===== FACTS v3 additions (reviewer round 2) =====\n"]
    L.append(f"MATCHED RANDOM CONTROL: same 930 fault-filtered tracks, same 640/290 sizes, stratified by genre, mean over {len(SEEDS)} seeds. "
             "The matched-vs-artist comparison ESTIMATES the component of the gap tied to the artist-filtered split at fixed size/cleaning/balance (it does not fully isolate a causal effect).")
    L.append(f"Model | matched-random acc (mean±std, {len(SEEDS)} seeds) | artist-filtered acc | artist-filter effect (matched - artist)")
    for n in ["Logistic Regression","k-NN (k=5)","Random Forest","XGBoost","SVM (RBF)"]:
        mm = R["protocol_matched"][n]; a = R["protocol_artist"][n]["test_acc"]
        L.append(f"  {n}: matched={mm['acc_mean']}±{mm['acc_std']} artist={a} effect={mm['artist_effect']:+}")
    L.append("\nGAP DECOMPOSITION (naive random 1000 -> artist-filtered 930):")
    for n, d in R["gap_decomposition"].items():
        L.append(f"  {n}: total {d['total_gap']:+} = size/cleaning {d['size_and_cleaning']:+} (naive->matched) + artist-filter {d['artist_filter']:+} (matched->artist)")
    L.append("PER-MODEL artist-filter SHARE of total drop: " +
             ", ".join(f"{k} {int(v*100)}%" for k, v in R["artist_filter_share"].items()) +
             f". Range {int(R['meta']['artist_filter_share_range'][0]*100)}-{int(R['meta']['artist_filter_share_range'][1]*100)}%; leading models XGBoost/SVM 77-79%. "
             "WORDING: say '77-92% of the total drop (77-79% for the two leading models)', NOT 'about three quarters' for all models.")
    L.append("WORDING on causality: matched control (50 seeds) ESTIMATES the component of the gap tied to moving to the artist-filtered split at fixed size/cleaning; it does NOT fully isolate a causal effect (matched = average over 50 splits vs one fixed artist split whose difficulty depends on which artists are in the test). Avoid 'изолирует'; use 'оценивает компоненту разрыва, связанную с переходом к artist-filtered разбиению при контроле размера и очистки'.")
    L.append(f"THEORETICAL CHANCE = sum of squared class priors ~0.10 (naive test 0.10; artist test {R['meta']['theoretical_chance']['artist_test']}). 0.086 is ONE empirical DummyClassifier realization on the artist test, NOT the chance level. Do not call 0.086 the random level; drop the '0.090+-0.000' baseline CV entry.")
    L.append(f"\nLEAKAGE-CONTROLLED ABLATION on the artist-filtered split (train 640 -> test 290; full model {R['ablation_artist_full']}). Group | single | drop-delta | equal k=2:")
    for g, d in sorted(R["ablation_artist"].items(), key=lambda kv: kv[1]["single_acc"], reverse=True):
        L.append(f"  {g}: single={d['single_acc']} dropDelta={d['drop_delta']:+} eq(k={d['eqk']})={d['equal_acc']}")
    L.append("NOTE: this ablation is now leakage-controlled (artist-filtered split). The permutation importance is also on the artist test.")
    L.append("\nHOLM-CORRECTED McNemar (4 tests, best=XGBoost vs):")
    for s in R["paired_stats"]:
        L.append(f"  vs {s['vs']}: raw p={s['mcnemar_p']}, Holm p={s['mcnemar_p_holm']} ({'significant' if s['holm_significant'] else 'ns'})")
    L.append("\nGINI IMPORTANCE now computed on the ARTIST-FILTERED training set (640 tracks). Top: " +
             ", ".join(f"{d['feature']} {d['importance']}" for d in R["gini_importance_artist"][:6]))
    L.append(f"\nBASELINE 5x5-CV (full precision): {R['meta']['baseline_cv_precise']['mean']} ± {R['meta']['baseline_cv_precise']['std']} (previous 0.000 std was a 3-decimal rounding artifact).")
    L.append("\nPER-CLASS support (artist-filtered test, n per genre): " +
             ", ".join(f"{g}={d['support']}" for g, d in R["per_class_artist"].items()))
    # idempotent: drop any previous v3 block before appending a fresh one
    base = (RES / "FACTS_v2.md").read_text()
    marker = "\n\n# ===== FACTS v3 additions"
    base = base.split(marker)[0].rstrip() + "\n"
    (RES / "FACTS_v2.md").write_text(base + "\n".join(L) + "\n")


if __name__ == "__main__":
    main()
