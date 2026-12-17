"""
Одиночные (KNN, SVM, дерево решений) и ансамблевые (случайный лес, бэггинг, градиентный
бустинг) методы с перебором гиперпараметров по валидационной выборке.
KNN реализован на PyTorch и считается на видеокарте, градиентный бустинг — XGBoost с CUDA.
"""
import itertools
import time
import warnings

import numpy as np
import torch
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier
from sklearn.multioutput import MultiOutputClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from .config import DEVICE, SEED
from .metrics import selection_score

# предсказание XGBoost для массивов NumPy выполняется через DMatrix — это штатный режим
warnings.filterwarnings("ignore", message=".*Falling back to prediction using DMatrix.*")

METHODS = {
    "knn": "K ближайших соседей",
    "svm": "Машина опорных векторов",
    "tree": "Дерево решений",
    "rf": "Случайный лес",
    "bag": "Бэггинг",
    "gb": "Градиентный бустинг",
}

GRIDS = {
    "knn": {"n_neighbors": [1, 3, 5, 9, 15, 25, 41], "weights": ["uniform", "distance"],
            "p": [1, 2]},
    "svm": {"C": [0.3, 1, 3, 10], "gamma_mult": [0.5, 1.0, 2.0]},
    "tree": {"criterion": ["gini", "entropy"], "max_depth": [4, 6, 8, 12, None],
             "min_samples_leaf": [1, 10]},
    "rf": {"n_estimators": [200, 500], "max_features": ["sqrt", 0.2],
           "max_depth": [10, 20, None]},
    "bag": {"n_estimators": [50, 150], "max_features": [0.5, 1.0], "max_depth": [10, None]},
    "gb": {"n_estimators": [200, 500], "max_depth": [3, 6], "learning_rate": [0.05, 0.2]},
}

# Для бинарной задачи SVM подбирается на случайном подмножестве обучающей выборки
SVM_TUNE_LIMIT = 10000


class GpuKNN:
    """Метод k ближайших соседей: расстояния и выбор соседей на видеокарте (torch.cdist, topk)."""

    def __init__(self, n_neighbors=5, weights="uniform", p=2, class_weight=None, batch=2048):
        self.n_neighbors, self.weights, self.p = n_neighbors, weights, p
        self.class_weight, self.batch = class_weight, batch

    def fit(self, x, y):
        self.x_ = torch.as_tensor(x, device=DEVICE, dtype=torch.float32)
        y = np.asarray(y)
        self.multi_ = y.ndim == 2
        if self.multi_:
            self.y_ = torch.as_tensor(y, device=DEVICE, dtype=torch.float32)
        else:
            self.classes_ = np.unique(y)
            self.y_ = torch.nn.functional.one_hot(torch.as_tensor(y, device=DEVICE),
                                                  len(self.classes_)).float()
            cw = np.ones(len(self.classes_))
            if self.class_weight == "balanced":
                cnt = np.bincount(y)
                cw = len(y) / (len(cnt) * cnt)
            self.cw_ = torch.as_tensor(cw, device=DEVICE, dtype=torch.float32)
        return self

    def predict_proba(self, x):
        xt = torch.as_tensor(x, device=DEVICE, dtype=torch.float32)
        out = []
        for i in range(0, len(xt), self.batch):
            d = torch.cdist(xt[i:i + self.batch], self.x_, p=self.p)
            dist, idx = torch.topk(d, self.n_neighbors, largest=False)
            w = torch.ones_like(dist) if self.weights == "uniform" else 1.0 / (dist + 1e-8)
            votes = (w.unsqueeze(-1) * self.y_[idx]).sum(1) / w.sum(1, keepdim=True)
            if not self.multi_:
                votes = votes * self.cw_
                votes = votes / votes.sum(1, keepdim=True)
            out.append(votes)
        return torch.cat(out).cpu().numpy()

    def predict(self, x):
        return self.classes_[self.predict_proba(x).argmax(1)]


def make_model(method, params, kind, y):
    """Создаёт модель метода с гиперпараметрами params для задачи вида kind."""
    balanced = "balanced" if kind == "binary" else None
    multi = kind in ("multi_ohe", "multilabel")
    if method == "knn":
        return GpuKNN(class_weight=balanced, **params)
    if method == "svm":
        p = dict(params)
        gm = p.pop("gamma_mult")
        m = SVC(kernel="rbf", gamma=gm * p.pop("gamma_scale"), class_weight=balanced,
                random_state=SEED, cache_size=2000, **p)
        return MultiOutputClassifier(m, n_jobs=-1) if multi else m
    if method == "tree":
        return DecisionTreeClassifier(class_weight=balanced, random_state=SEED, **params)
    if method == "rf":
        return RandomForestClassifier(class_weight=balanced, n_jobs=-1, random_state=SEED,
                                      **params)
    if method == "bag":
        p = dict(params)
        tree = DecisionTreeClassifier(class_weight=balanced, max_depth=p.pop("max_depth"),
                                      random_state=SEED)
        m = BaggingClassifier(tree, max_samples=0.5, n_jobs=-1, random_state=SEED, **p)
        return MultiOutputClassifier(m) if multi else m
    if method == "gb":
        extra = {}
        if kind == "binary":
            extra["scale_pos_weight"] = float((y == 0).sum() / (y == 1).sum())
        return XGBClassifier(tree_method="hist", device=DEVICE.type, random_state=SEED,
                             subsample=0.8, colsample_bytree=0.8, **extra, **params)
    raise ValueError(method)


def column_scores(model, x):
    """Матрица оценок (N, K) для многовыходных задач: вероятность «1» по каждой метке."""
    if isinstance(model, GpuKNN):
        return model.predict_proba(x)
    if isinstance(model, MultiOutputClassifier):
        cols = []
        for est in model.estimators_:
            if hasattr(est, "predict_proba") and not isinstance(est, SVC):
                cols.append(est.predict_proba(x)[:, 1])
            else:
                cols.append(1.0 / (1.0 + np.exp(-est.decision_function(x))))
        return np.column_stack(cols)
    pr = model.predict_proba(x)
    if isinstance(pr, list):
        return np.column_stack([p[:, 1] for p in pr])
    return pr


def predict(model, x, kind):
    """Предсказание в формате меток задачи (целое число, унарный вектор или набор битов)."""
    if kind in ("binary", "multi_cat"):
        return np.asarray(model.predict(x)).astype(np.int64)
    s = column_scores(model, x)
    if kind == "multi_ohe":
        return np.eye(s.shape[1], dtype=np.int64)[s.argmax(1)]
    return (s >= 0.5).astype(np.int64)


def _fit(model, x, y, method):
    if method == "gb" and y.ndim == 1 and len(np.unique(y)) > 2:
        model.set_params(objective="multi:softprob")
    model.fit(x, y)
    return model


def tune_and_fit(method, kind, x_tr, y_tr, x_va, y_va, x_full, y_full, x_te, log=print):
    """Перебор сетки по валидации, затем обучение лучшей модели на всей обучающей выборке."""
    grid = GRIDS[method]
    keys = list(grid)
    rows = []
    xs, ys = x_tr, y_tr
    if method == "svm" and kind == "binary" and len(x_tr) > SVM_TUNE_LIMIT:
        rng = np.random.default_rng(SEED)
        sub = rng.choice(len(x_tr), SVM_TUNE_LIMIT, replace=False)
        xs, ys = x_tr[sub], y_tr[sub]
    gamma_scale = 1.0 / (x_tr.shape[1] * x_tr.var())
    for combo in itertools.product(*grid.values()):
        params = dict(zip(keys, combo))
        full = dict(params, gamma_scale=gamma_scale) if method == "svm" else params
        t0 = time.time()
        model = _fit(make_model(method, full, kind, ys), xs, ys, method)
        score = selection_score(kind, y_va, predict(model, x_va, kind))
        rows.append({**params, "score_val": score, "time_s": time.time() - t0})
        log(f"    {method} {params}: {score:.4f} ({time.time() - t0:.1f} с)")
    best = max(rows, key=lambda r: r["score_val"])
    best_params = {k: best[k] for k in keys}
    full = dict(best_params, gamma_scale=1.0 / (x_full.shape[1] * x_full.var())) \
        if method == "svm" else best_params
    t0 = time.time()
    model = _fit(make_model(method, full, kind, y_full), x_full, y_full, method)
    fit_time = time.time() - t0
    t0 = time.time()
    pred = predict(model, x_te, kind)
    pred_time = time.time() - t0
    return {"grid": rows, "best_params": best_params, "best_val": best["score_val"],
            "pred": pred, "fit_time": fit_time, "pred_time": pred_time, "model": model}
