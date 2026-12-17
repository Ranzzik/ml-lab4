"""Загрузка CIFAR-100 и формирование четырёх задач варианта 7."""
import hashlib
import os
import pickle
import tarfile
import urllib.request

import numpy as np
from sklearn.model_selection import train_test_split

from .config import (BINARY_SUPERCLASS, DATA_DIR, MULTI_CLASSES, MULTILABEL_CLASSES, SEED,
                     VAL_SIZE)

CIFAR_DIR = os.path.join(DATA_DIR, "cifar-100-python")
URL = "https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz"
MD5 = "eb9058c3a382ffc7106e4002c42a8d85"


def download():
    """Скачивает архив CIFAR-100 (python-версия) с проверкой контрольной суммы MD5."""
    if os.path.isdir(CIFAR_DIR):
        return
    os.makedirs(DATA_DIR, exist_ok=True)
    archive = os.path.join(DATA_DIR, "cifar-100-python.tar.gz")
    if not os.path.exists(archive):
        urllib.request.urlretrieve(URL, archive)
    with open(archive, "rb") as f:
        if hashlib.md5(f.read()).hexdigest() != MD5:
            raise RuntimeError("Контрольная сумма архива CIFAR-100 не совпадает")
    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(DATA_DIR, filter="data")


def _unpickle(name):
    with open(os.path.join(CIFAR_DIR, name), "rb") as f:
        return pickle.load(f, encoding="latin1")


def load_cifar100():
    """Возвращает изображения (N, 32, 32, 3) uint8, точные и обобщённые метки, имена классов."""
    download()
    meta = _unpickle("meta")
    out = {"fine_names": meta["fine_label_names"], "coarse_names": meta["coarse_label_names"]}
    for part in ("train", "test"):
        d = _unpickle(part)
        out[part] = {
            "x": d["data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1),
            "fine": np.array(d["fine_labels"]),
            "coarse": np.array(d["coarse_labels"]),
        }
    return out


def fine_to_coarse(ds):
    """Соответствие «точный класс → суперкласс», восстановленное по обучающей выборке."""
    m = {}
    for f, c in zip(ds["train"]["fine"], ds["train"]["coarse"]):
        m[int(f)] = int(c)
    return m


def build_tasks(ds):
    """
    Формирует задачи варианта 7. Для каждой: x_train, y_train, x_test, y_test, имена меток.
      binary     — все 100 классов; 1 — суперкласс household furniture, 0 — остальные;
      multi_cat  — классы table, wardrobe, bed; метка — целое число 0, 1, 2;
      multi_ohe  — те же изображения; метка — унарный вектор длины 3;
      multilabel — все изображения трёх суперклассов, к которым относятся cockroach, mushroom,
                   otter (15 точных классов); метка — 6 бит: 3 суперкласса + 3 точных класса.
    """
    fn, cn = ds["fine_names"], ds["coarse_names"]
    f2c = fine_to_coarse(ds)
    tasks = {}

    # 1. Бинарная
    sc = cn.index(BINARY_SUPERCLASS)
    tasks["binary"] = {
        "labels": ["остальные", "household furniture"],
        "split": {p: (ds[p]["x"], (ds[p]["coarse"] == sc).astype(np.int64),
                      ds[p]["fine"]) for p in ("train", "test")},
    }

    # 2–3. Многоклассовая
    ids = [fn.index(c) for c in MULTI_CLASSES]
    split_cat, split_ohe = {}, {}
    for p in ("train", "test"):
        mask = np.isin(ds[p]["fine"], ids)
        y = np.array([ids.index(f) for f in ds[p]["fine"][mask]], dtype=np.int64)
        split_cat[p] = (ds[p]["x"][mask], y, ds[p]["fine"][mask])
        split_ohe[p] = (ds[p]["x"][mask], np.eye(len(ids), dtype=np.int64)[y], ds[p]["fine"][mask])
    tasks["multi_cat"] = {"labels": MULTI_CLASSES, "split": split_cat}
    tasks["multi_ohe"] = {"labels": MULTI_CLASSES, "split": split_ohe}

    # 4. Многометочная
    ml_fine = [fn.index(c) for c in MULTILABEL_CLASSES]
    ml_coarse = [f2c[i] for i in ml_fine]
    split_ml = {}
    for p in ("train", "test"):
        mask = np.isin(ds[p]["coarse"], ml_coarse)
        coarse, fine = ds[p]["coarse"][mask], ds[p]["fine"][mask]
        y = np.zeros((mask.sum(), 6), dtype=np.int64)
        for j, (c, f) in enumerate(zip(ml_coarse, ml_fine)):
            y[:, j] = coarse == c
            y[:, 3 + j] = fine == f
        split_ml[p] = (ds[p]["x"][mask], y, fine)
    tasks["multilabel"] = {
        "labels": [cn[c].replace("_", " ") for c in ml_coarse] + MULTILABEL_CLASSES,
        "split": split_ml,
        # допустимые комбинации меток: только суперкласс (другой класс суперкласса)
        # или суперкласс вместе с точным классом варианта
        "combos": [(j,) for j in range(3)] + [(j, 3 + j) for j in range(3)],
        "coarse_ids": ml_coarse,
        "fine_ids": ml_fine,
    }

    # Валидационная выборка: стратифицированно по точному классу
    for t in tasks.values():
        x, y, fine = t["split"]["train"]
        idx_tr, idx_va = train_test_split(np.arange(len(x)), test_size=VAL_SIZE,
                                          random_state=SEED, stratify=fine)
        t["idx_tr"], t["idx_va"] = idx_tr, idx_va
    return tasks


def combo_index(y, combos):
    """Номер комбинации меток (строка многометочного вектора); len(combos) — недопустимая."""
    out = np.full(len(y), len(combos), dtype=np.int64)
    for k, cmb in enumerate(combos):
        target = np.zeros(y.shape[1], dtype=np.int64)
        target[list(cmb)] = 1
        out[(y == target).all(axis=1)] = k
    return out
