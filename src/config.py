"""Общие настройки ЛР4 (вариант 7): пути, seed, устройство вычислений, состав задач."""
import os
import random

import numpy as np
import torch

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE, "data")
OUT_DIR = os.path.join(BASE, "output")
os.makedirs(OUT_DIR, exist_ok=True)

SEED = 42
VAL_SIZE = 0.2          # доля обучающих изображений, отводимая под валидацию
PCA_VARIANCE = 0.95     # доля объяснённой дисперсии для признаков классических методов

# Вычисления на видеокарте NVIDIA (CUDA), если она доступна
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

VARIANT = 7
BINARY_SUPERCLASS = "household_furniture"
MULTI_CLASSES = ["table", "wardrobe", "bed"]
MULTILABEL_CLASSES = ["cockroach", "mushroom", "otter"]

TASKS = {
    "binary": "Бинарная классификация",
    "multi_cat": "Многоклассовая классификация (категориальные метки)",
    "multi_ohe": "Многоклассовая классификация (унарное кодирование)",
    "multilabel": "Многометочная классификация",
}


def seed_everything(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
