"""Предобработка изображений: нормировка пикселей и метод главных компонент на GPU."""
import numpy as np
import torch

from .config import DEVICE, PCA_VARIANCE


def to_unit(x):
    """uint8 (N, 32, 32, 3) → float32 (N, 3072) в диапазоне [0; 1]."""
    return x.reshape(len(x), -1).astype(np.float32) / 255.0


class GpuPCA:
    """
    Метод главных компонент: собственные векторы ковариационной матрицы пикселей обучающей
    выборки (3072 × 3072) вычисляются на видеокарте функцией torch.linalg.eigh.
    """

    def __init__(self, variance=PCA_VARIANCE):
        self.variance = variance

    def fit(self, x):
        xt = torch.as_tensor(x, device=DEVICE, dtype=torch.float64)
        self.mean_ = xt.mean(0)
        xc = xt - self.mean_
        cov = xc.T @ xc / (len(xc) - 1)
        vals, vecs = torch.linalg.eigh(cov)
        vals, vecs = vals.flip(0), vecs.flip(1)
        ratio = vals / vals.sum()
        cum = torch.cumsum(ratio, 0)
        self.n_components_ = int((cum < self.variance).sum().item()) + 1
        self.components_ = vecs[:, :self.n_components_].float()
        self.mean_ = self.mean_.float()
        self.explained_ratio_ = ratio.cpu().numpy()
        return self

    def transform(self, x):
        xt = torch.as_tensor(x, device=DEVICE, dtype=torch.float32)
        return ((xt - self.mean_) @ self.components_).cpu().numpy()

    def inverse_transform(self, z):
        zt = torch.as_tensor(z, device=DEVICE, dtype=torch.float32)
        return (zt @ self.components_.T + self.mean_).cpu().numpy()
