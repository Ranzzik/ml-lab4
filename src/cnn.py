"""
Свёрточные нейронные сети (PyTorch, обучение на видеокарте через CUDA):
  cnn1 — одиночный свёрточный слой;
  cnn2 — несколько свёрточных слоёв (уменьшение размера карт шагом свёртки, без подвыборки);
  cnn3 — свёрточные блоки с пакетной нормализацией, подвыборкой (max pooling) и dropout.
"""
import copy
import time

import numpy as np
import torch
from torch import nn

from .config import DEVICE, SEED, seed_everything
from .metrics import selection_score

CNN_NAMES = {
    "cnn1": "СНС-1: одиночный свёрточный слой",
    "cnn2": "СНС-2: несколько свёрточных слоёв",
    "cnn3": "СНС-3: свёртка, подвыборка, нормализация",
}
EPOCHS = {"binary": 30, "multi_cat": 80, "multi_ohe": 80, "multilabel": 60}
BATCH = 128
LR = 1e-3
WEIGHT_DECAY = 5e-4


def out_dim(kind):
    return {"binary": 1, "multi_cat": 3, "multi_ohe": 3, "multilabel": 6}[kind]


def build(name, n_out):
    if name == "cnn1":
        return nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(),
            nn.Flatten(), nn.Dropout(0.5),
            nn.Linear(32 * 32 * 32, 128), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(128, n_out))
    if name == "cnn2":
        return nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.ReLU(),
            nn.Flatten(), nn.Dropout(0.5),
            nn.Linear(128 * 8 * 8, 128), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(128, n_out))
    if name == "cnn3":
        def block(cin, cout, drop):
            return [nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(),
                    nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(),
                    nn.MaxPool2d(2), nn.Dropout(drop)]
        return nn.Sequential(
            *block(3, 32, 0.2), *block(32, 64, 0.3), *block(64, 128, 0.4),
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256, bias=False), nn.BatchNorm1d(256), nn.ReLU(),
            nn.Dropout(0.5), nn.Linear(256, n_out))
    raise ValueError(name)


def n_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def layer_table(model):
    """Слои сети: тип, форма выхода для входа 3 × 32 × 32, число параметров."""
    rows, x = [], torch.zeros(2, 3, 32, 32, device=DEVICE)
    model.eval()
    with torch.no_grad():
        for layer in model:
            x = layer(x)
            rows.append({"layer": layer.__class__.__name__, "shape": list(x.shape[1:]),
                         "params": sum(p.numel() for p in layer.parameters())})
    return rows


def to_tensor(x, mean, std):
    t = torch.as_tensor(x, device=DEVICE).permute(0, 3, 1, 2).float() / 255.0
    return (t - mean) / std


def augment(x):
    """Случайный сдвиг (кадрирование с отступом 4 пикселя) и горизонтальное отражение на GPU."""
    b = len(x)
    pad = nn.functional.pad(x, (4, 4, 4, 4), mode="reflect")
    iy = torch.randint(0, 9, (b,), device=x.device)
    ix = torch.randint(0, 9, (b,), device=x.device)
    base = torch.arange(32, device=x.device)
    rows = (iy[:, None] + base)[:, None, :, None]
    cols = (ix[:, None] + base)[:, None, None, :]
    bi = torch.arange(b, device=x.device)[:, None, None, None]
    ci = torch.arange(3, device=x.device)[None, :, None, None]
    out = pad[bi, ci, rows, cols]
    flip = torch.rand(b, device=x.device) < 0.5
    return torch.where(flip[:, None, None, None], out.flip(3), out)


def make_loss(kind, y_tr):
    if kind == "binary":
        pw = torch.tensor([(y_tr == 0).sum() / (y_tr == 1).sum()], device=DEVICE, dtype=torch.float32)
        return nn.BCEWithLogitsLoss(pos_weight=pw)
    if kind == "multilabel":
        return nn.BCEWithLogitsLoss()
    return nn.CrossEntropyLoss()  # целые метки (multi_cat) или унарные векторы (multi_ohe)


def target_tensor(kind, y):
    if kind == "multi_cat":
        return torch.as_tensor(y, device=DEVICE, dtype=torch.long)
    t = torch.as_tensor(y, device=DEVICE, dtype=torch.float32)
    return t[:, None] if kind == "binary" else t


def decode(kind, logits):
    """Логиты → метки задачи (numpy)."""
    if kind == "binary":
        return (logits[:, 0] > 0).long().cpu().numpy()
    if kind == "multi_cat":
        return logits.argmax(1).cpu().numpy()
    if kind == "multi_ohe":
        return nn.functional.one_hot(logits.argmax(1), logits.shape[1]).cpu().numpy()
    return (logits > 0).long().cpu().numpy()


def main_accuracy(kind, y, p):
    y, p = np.asarray(y), np.asarray(p)
    if kind == "multi_ohe":
        return float((y.argmax(1) == p.argmax(1)).mean())
    if kind == "multilabel":
        return float((y == p).all(1).mean())
    return float((y == p).mean())


@torch.no_grad()
def evaluate(model, x, kind, loss_fn=None, y=None, batch=1024):
    model.eval()
    logits = torch.cat([model(x[i:i + batch]) for i in range(0, len(x), batch)])
    loss = loss_fn(logits, target_tensor(kind, y)).item() if loss_fn is not None else None
    return decode(kind, logits), loss


def train(name, kind, x_tr, y_tr, x_va, y_va, log=print):
    """Обучение сети с выбором эпохи по валидационной выборке. Возвращает модель и историю."""
    seed_everything(SEED)
    model = build(name, out_dim(kind)).to(DEVICE)
    loss_fn = make_loss(kind, y_tr)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    epochs = EPOCHS[kind]
    steps = (len(x_tr) + BATCH - 1) // BATCH
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR * 3, epochs=epochs, steps_per_epoch=steps)
    yt = target_tensor(kind, y_tr)
    g = torch.Generator(device=DEVICE).manual_seed(SEED)
    hist = {k: [] for k in ("train_loss", "train_acc", "val_loss", "val_acc", "val_sel")}
    best, best_state, best_epoch = -1.0, None, 0
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(x_tr), device=DEVICE, generator=g)
        tot_loss, correct, seen = 0.0, 0.0, 0
        for i in range(0, len(x_tr), BATCH):
            idx = perm[i:i + BATCH]
            xb, yb = augment(x_tr[idx]), yt[idx]
            logits = model(xb)
            loss = loss_fn(logits, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot_loss += loss.item() * len(idx)
            correct += main_accuracy(kind, y_tr[idx.cpu().numpy()], decode(kind, logits.detach())) * len(idx)
            seen += len(idx)
        pv, lv = evaluate(model, x_va, kind, loss_fn, y_va)
        sel = selection_score(kind, y_va, pv)
        hist["train_loss"].append(tot_loss / seen)
        hist["train_acc"].append(correct / seen)
        hist["val_loss"].append(lv)
        hist["val_acc"].append(main_accuracy(kind, y_va, pv))
        hist["val_sel"].append(sel)
        if sel > best:
            best, best_epoch = sel, ep + 1
            best_state = copy.deepcopy(model.state_dict())
        if (ep + 1) % 10 == 0 or ep == 0:
            log(f"    {name} эпоха {ep + 1}/{epochs}: loss {hist['train_loss'][-1]:.4f} / "
                f"{lv:.4f}, acc {hist['train_acc'][-1]:.4f} / {hist['val_acc'][-1]:.4f}")
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    fit_time = time.time() - t0
    model.load_state_dict(best_state)
    return model, {"history": hist, "best_epoch": best_epoch, "best_val": best,
                   "fit_time": fit_time, "epochs": epochs}
