"""Рисунки ЛР4."""
import os
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .config import OUT_DIR  # noqa: E402

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.grid": False,
                     "savefig.dpi": 150, "savefig.bbox": "tight"})


def _save(fig, name):
    path = os.path.join(OUT_DIR, name)
    fig.savefig(path)
    plt.close(fig)
    return name


def examples(rows, name):
    """rows: [(подпись строки, массив изображений)]."""
    n = max(len(r[1]) for r in rows)
    fig, axes = plt.subplots(len(rows), n, figsize=(1.25 * n, 1.35 * len(rows)))
    axes = np.atleast_2d(axes)
    for i, (label, imgs) in enumerate(rows):
        for j in range(n):
            ax = axes[i, j]
            ax.axis("off")
            if j < len(imgs):
                ax.imshow(imgs[j], interpolation="nearest")
        axes[i, 0].text(-4, 16, label, ha="right", va="center", fontsize=9)
    fig.subplots_adjust(wspace=0.05, hspace=0.08, left=0.2)
    return _save(fig, name)


def pca_curve(ratios, n_used, name):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    labels = {"binary": "бинарная", "multi": "многоклассовая", "multilabel": "многометочная"}
    for (k, r), c in zip(ratios.items(), ["C0", "C1", "C2"]):
        cum = np.cumsum(r)[:600]
        ax.plot(np.arange(1, len(cum) + 1), cum, color=c, label=f"{labels[k]} ({n_used[k]} компонент)")
        ax.axvline(n_used[k], color=c, ls=":", lw=1)
    ax.axhline(0.95, color="grey", ls="--", lw=1)
    ax.set_xlabel("Число главных компонент")
    ax.set_ylabel("Доля объяснённой дисперсии")
    ax.set_ylim(0.4, 1.0)
    ax.legend(loc="lower right")
    return _save(fig, name)


def _fmt(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "None"
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return str(v)


def tuning(grids, task_title, name, metric_label):
    """Зависимость валидационного критерия от главного гиперпараметра каждого метода."""
    spec = {
        "knn": ("n_neighbors", ["weights", "p"], "K ближайших соседей", "k"),
        "svm": ("C", ["gamma_mult"], "Машина опорных векторов", "C"),
        "tree": ("max_depth", ["criterion", "min_samples_leaf"], "Дерево решений", "Глубина"),
        "rf": ("n_estimators", ["max_features", "max_depth"], "Случайный лес", "Число деревьев"),
        "bag": ("n_estimators", ["max_features", "max_depth"], "Бэггинг", "Число деревьев"),
        "gb": ("n_estimators", ["max_depth", "learning_rate"], "Градиентный бустинг", "Число деревьев"),
    }
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.2))
    for ax, (m, (xk, groups, title, xl)) in zip(axes.ravel(), spec.items()):
        df = pd.DataFrame(grids[m]).copy()
        df[xk] = df[xk].apply(lambda v: 40 if v is None or (isinstance(v, float) and np.isnan(v)) else v)
        for key, g in df.groupby(groups, dropna=False):
            key = key if isinstance(key, tuple) else (key,)
            lab = ", ".join(f"{k}={_fmt(v)}" for k, v in zip(groups, key))
            g = g.sort_values(xk)
            ax.plot(g[xk], g["score_val"], marker="o", ms=3, label=lab)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel(xl + (" (40 — без ограничения)" if m == "tree" else ""))
        ax.set_ylabel(metric_label)
        if m in ("knn", "svm"):
            ax.set_xscale("log")
        ax.legend(fontsize=6.5)
    fig.suptitle(task_title, fontsize=11)
    fig.tight_layout()
    return _save(fig, name)


def learning_curves(histories, titles, task_title, name, acc_label):
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.6))
    for j, (k, h) in enumerate(histories.items()):
        ep = np.arange(1, len(h["history"]["train_loss"]) + 1)
        hh = h["history"]
        axes[0, j].plot(ep, hh["train_loss"], label="обучающая")
        axes[0, j].plot(ep, hh["val_loss"], label="валидационная")
        axes[0, j].set_title(titles[k], fontsize=10)
        axes[0, j].set_ylabel("Функция потерь")
        axes[1, j].plot(ep, hh["train_acc"], label="обучающая")
        axes[1, j].plot(ep, hh["val_acc"], label="валидационная")
        axes[1, j].axvline(h["best_epoch"], color="grey", ls=":", lw=1, label="выбранная эпоха")
        axes[1, j].set_ylabel(acc_label)
        axes[1, j].set_xlabel("Эпоха")
        for ax in axes[:, j]:
            ax.legend(fontsize=8)
            ax.grid(alpha=0.3)
    fig.suptitle(task_title, fontsize=11)
    fig.tight_layout()
    return _save(fig, name)


def confusion_grid(cms, titles, accs, row_labels, col_labels, task_title, name):
    keys = list(cms)
    cols = 3
    rows = (len(keys) + cols - 1) // cols
    wide = len(col_labels) > 4
    fig, axes = plt.subplots(rows, cols, figsize=(15 if wide else 12, (5.0 if wide else 3.9) * rows))
    for ax, k in zip(axes.ravel(), keys):
        cm = cms[k]
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=max(cm.max(), 1))
        ax.set_xticks(range(cm.shape[1]))
        ax.set_yticks(range(cm.shape[0]))
        ax.set_xticklabels(col_labels, fontsize=7 if wide else 8, rotation=45 if wide else 0,
                           ha="right" if wide else "center")
        ax.set_yticklabels(row_labels, fontsize=7 if wide else 8)
        thr = cm.max() * 0.6
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=8,
                        color="white" if cm[i, j] > thr else "black")
        ax.set_title(f"{titles[k]}\nAccuracy = {accs[k]:.3f}".replace(".", ","), fontsize=9)
        ax.set_xlabel("Предсказанный", fontsize=8)
        ax.set_ylabel("Истинный", fontsize=8)
    for ax in axes.ravel()[len(keys):]:
        ax.axis("off")
    fig.suptitle(task_title, fontsize=11)
    fig.tight_layout()
    return _save(fig, name)


def comparison(table, method_titles, task_titles, name):
    """table: {task: {method: accuracy}}."""
    methods = list(method_titles)
    fig, ax = plt.subplots(figsize=(13, 5))
    w = 0.8 / len(table)
    x = np.arange(len(methods))
    for i, (t, vals) in enumerate(table.items()):
        v = [vals[m] for m in methods]
        bars = ax.bar(x + (i - (len(table) - 1) / 2) * w, v, w, label=task_titles[t])
        for b, val in zip(bars, v):
            ax.text(b.get_x() + b.get_width() / 2, val + 0.005, f"{val:.2f}".replace(".", ","),
                    ha="center", va="bottom", fontsize=6.5, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels([textwrap.fill(method_titles[m], 12) for m in methods], fontsize=8)
    ax.set_ylabel("Accuracy на тестовой выборке")
    ax.set_ylim(0, 1.12)
    ax.legend(fontsize=8, ncol=2, loc="upper left")
    ax.grid(axis="y", alpha=0.3)
    return _save(fig, name)


def params_bar(counts, titles, name):
    """counts: {task: {cnn: число параметров}}."""
    fig, ax = plt.subplots(figsize=(8, 3.8))
    nets = list(titles)
    task_labels = {"binary": "бинарная", "multi_cat": "многоклассовая",
                   "multi_ohe": "многоклассовая (унарная)", "multilabel": "многометочная"}
    w = 0.8 / len(counts)
    x = np.arange(len(nets))
    for i, (t, c) in enumerate(counts.items()):
        ax.bar(x + (i - (len(counts) - 1) / 2) * w, [c[n] for n in nets], w, label=task_labels[t])
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([titles[n] for n in nets], fontsize=8)
    ax.set_ylabel("Число обучаемых параметров")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    return _save(fig, name)


def label_accuracy(values, labels, titles, name):
    """values: {method: [точность по каждой метке]}."""
    fig, ax = plt.subplots(figsize=(13, 4.4))
    keys = list(values)
    w = 0.8 / len(keys)
    x = np.arange(len(labels))
    for i, k in enumerate(keys):
        ax.bar(x + (i - (len(keys) - 1) / 2) * w, values[k], w, label=titles[k])
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0.5, 1.0)
    ax.set_ylabel("Доля верных значений метки")
    ax.legend(fontsize=7, ncol=3)
    ax.grid(axis="y", alpha=0.3)
    return _save(fig, name)
