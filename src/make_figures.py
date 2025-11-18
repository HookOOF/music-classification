"""Regenerate the four paper figures as PDF with Russian, serif labels that
match the article font (Liberation Serif). Run after run_analysis_v3.py."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R = json.load(open(ROOT / "results" / "results_v2.json"))
FIG = ROOT / "results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Liberation Serif", "DejaVu Serif"],
    "font.size": 13, "axes.titlesize": 13, "axes.labelsize": 12,
    "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 12,
    "axes.unicode_minus": False,
})

GENRES = R["meta"]["genres"]
# short Russian labels for feature groups (keep well-known abbreviations)
GRU = {"MFCC": "MFCC", "Chroma": "Chroma", "Spectral centroid": "Спектр. центроид",
       "Spectral bandwidth": "Спектр. ширина", "Spectral rolloff": "Спектр. спад",
       "Zero-crossing rate": "ZCR", "Tempo": "Темп", "RMS energy": "RMS",
       "Harmony/Percussive": "HPSS"}


def save(fig, name):
    fig.savefig(FIG / (name + ".pdf"), bbox_inches="tight")
    plt.close(fig)


def f_protocol():
    names = [n for n in R["protocol_artist"] if not n.startswith("Baseline")]
    names = sorted(names, key=lambda n: R["protocol_artist"][n]["test_acc"])
    rnd = [R["protocol_random"][n]["test_acc"] for n in names]
    mat = [R["protocol_matched"][n]["acc_mean"] for n in names]
    art = [R["protocol_artist"][n]["test_acc"] for n in names]
    y = np.arange(len(names)); h = 0.26
    fig, ax = plt.subplots(figsize=(4.3, 3.4))
    ax.barh(y + h, rnd, h, label="Наивное разбиение", color="#c46a3f")
    ax.barh(y, mat, h, label="Контрольное случайное", color="#e0b050")
    ax.barh(y - h, art, h, label="По исполнителям", color="#3b6ea5")
    ax.axvline(0.1, ls="--", color="grey", lw=1, label="Случайный уровень")
    ax.set_yticks(y); ax.set_yticklabels(names); ax.set_xlim(0, 1)
    ax.set_xlabel("Точность на тестовой выборке")
    ax.legend(loc="lower right", framealpha=0.9)
    save(fig, "protocol_comparison")


def f_cm():
    cm = np.array(R["confusion_artist"]); cmn = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5.2, 4.8))
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(10)); ax.set_yticks(range(10))
    ax.set_xticklabels(GENRES, rotation=45, ha="right"); ax.set_yticklabels(GENRES)
    for i in range(10):
        for j in range(10):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=9,
                        color="white" if cmn[i, j] > .5 else "black")
    ax.set_xlabel("Предсказанный жанр"); ax.set_ylabel("Истинный жанр")
    save(fig, "confusion_artist")


def f_ablation():
    ab = R["ablation_artist"]
    items = sorted(ab.items(), key=lambda kv: kv[1]["single_acc"], reverse=True)
    g = [GRU.get(k, k) for k, _ in items]
    single = [v["single_acc"] for _, v in items]
    eqv = [v["equal_acc"] for _, v in items]
    drop = [v["drop_delta"] for _, v in items]
    y = np.arange(len(g)); h = 0.4
    fig, axs = plt.subplots(1, 2, figsize=(8.6, 4.0))
    axs[0].barh(y + h/2, single, h, label="одна группа", color="#7a5195")
    axs[0].barh(y - h/2, eqv, h, label="$k=2$ признака", color="#ef9b20")
    axs[0].axvline(0.1, ls="--", color="grey", lw=1)
    axs[0].set_yticks(y); axs[0].set_yticklabels(g)
    axs[0].set_xlabel("Точность (разбиение по исполнителям)")
    axs[0].set_title("Одна группа и равное число признаков"); axs[0].legend(loc="lower right")
    axs[1].barh(y, drop, color="#c0392b")
    axs[1].set_yticks(y); axs[1].set_yticklabels([])
    axs[1].set_xlabel("Изменение точности при удалении группы")
    axs[1].set_title("Исключение группы"); axs[1].axvline(0, color="grey", lw=0.8)
    fig.tight_layout()
    save(fig, "ablation_v2")


def f_perm():
    gi = R["group_perm_importance"]
    gk = list(gi)[::-1]
    labels = [GRU.get(k, k) for k in gk]
    gv = [gi[k] for k in gk]
    fig, ax = plt.subplots(figsize=(5.0, 3.4))
    ax.barh(labels, gv, color="#2e7d5b")
    ax.axvline(0, color="grey", lw=0.8)
    ax.set_xlabel("Изменение точности (перестановка группы)")
    ax.set_title("Перестановочная важность групп признаков")
    save(fig, "group_perm")


if __name__ == "__main__":
    for f in (f_protocol, f_cm, f_ablation, f_perm):
        f()
    print("wrote 4 PDF figures to", FIG)
