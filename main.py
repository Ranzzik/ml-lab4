"""
ЛР4. Классификация. Свёрточные нейронные сети. Компьютерное зрение. Вариант 7.
Датасет CIFAR-100. Задачи: бинарная (household furniture против остальных), многоклассовая
с категориальными и унарными метками (table, wardrobe, bed), многометочная (суперкласс и
точный класс для cockroach, mushroom, otter).

Запуск (из каталога lab4):  python main.py
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

from src import plots
from src.classic import GRIDS, METHODS, tune_and_fit
from src.cnn import CNN_NAMES, evaluate, layer_table, n_params, to_tensor, train
from src.config import DEVICE, OUT_DIR, PCA_VARIANCE, SEED, TASKS, seed_everything
from src.data import build_tasks, combo_index, load_cifar100
from src.features import GpuPCA, to_unit
from src.metrics import confusion, full_metrics

LOG = open(os.path.join(OUT_DIR, "run_log.txt"), "w", encoding="utf-8")


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.write(s + "\n")
    LOG.flush()


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    return o


ALL_TITLES = {**METHODS, **{k: v.split(":")[0] for k, v in CNN_NAMES.items()}}


def main():
    t_start = time.time()
    seed_everything(SEED)
    log(f"Python {sys.version.split()[0]}, PyTorch {torch.__version__}, устройство: {DEVICE}")
    if DEVICE.type == "cuda":
        p = torch.cuda.get_device_properties(0)
        log(f"GPU: {p.name}, {p.total_memory / 2**30:.1f} ГБ, CUDA {torch.version.cuda}, "
            f"мультипроцессоров {p.multi_processor_count}")
    R = {"device": str(DEVICE), "gpu": torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else None,
         "torch": torch.__version__, "cuda": torch.version.cuda, "tasks": {}, "figs": {}}

    ds = load_cifar100()
    tasks = build_tasks(ds)
    R["dataset"] = {"train": len(ds["train"]["x"]), "test": len(ds["test"]["x"])}

    # ------------------------------------------------------------ примеры изображений
    rng = np.random.default_rng(SEED)
    fn = ds["fine_names"]
    b = tasks["binary"]["split"]["train"]
    pos = np.where(b[1] == 1)[0]
    neg = np.where(b[1] == 0)[0]
    rows = []
    for c in ["bed", "chair", "couch", "table", "wardrobe"]:
        ids = pos[b[2][pos] == fn.index(c)]
        rows.append((f"1: {c}", b[0][rng.choice(ids, 8, replace=False)]))
    rows.append(("0: остальные", b[0][rng.choice(neg, 8, replace=False)]))
    rows.append(("0: остальные", b[0][rng.choice(neg, 8, replace=False)]))
    R["figs"]["ex_binary"] = plots.examples(rows, "fig01_examples_binary.png")
    m = tasks["multi_cat"]["split"]["train"]
    rows = [(f"{i}: {c}", m[0][rng.choice(np.where(m[1] == i)[0], 10, replace=False)])
            for i, c in enumerate(tasks["multi_cat"]["labels"])]
    R["figs"]["ex_multi"] = plots.examples(rows, "fig02_examples_multi.png")
    ml = tasks["multilabel"]
    x, y, fine = ml["split"]["train"]
    labs = ml["labels"]
    rows = []
    for k, cmb in enumerate(ml["combos"]):
        ci = combo_index(y, ml["combos"])
        name = " + ".join(labs[j] for j in cmb) if len(cmb) > 1 else f"{labs[cmb[0]]} (другие)"
        rows.append((name, x[rng.choice(np.where(ci == k)[0], 8, replace=False)]))
    R["figs"]["ex_multilabel"] = plots.examples(rows, "fig03_examples_multilabel.png")

    # ------------------------------------------------------------ сведения о задачах
    for k, t in tasks.items():
        ytr, yte = t["split"]["train"][1], t["split"]["test"][1]
        info = {"title": TASKS[k], "labels": t["labels"], "n_train": len(ytr), "n_test": len(yte),
                "n_fit": len(t["idx_tr"]), "n_val": len(t["idx_va"])}
        if ytr.ndim == 1:
            info["train_counts"] = np.bincount(ytr).tolist()
            info["test_counts"] = np.bincount(yte).tolist()
        else:
            info["train_counts"] = ytr.sum(0).tolist()
            info["test_counts"] = yte.sum(0).tolist()
        if k == "multilabel":
            info["combos"] = [[labs[j] for j in c] for c in t["combos"]]
            info["combo_train"] = np.bincount(combo_index(ytr, t["combos"]), minlength=7).tolist()
            info["combo_test"] = np.bincount(combo_index(yte, t["combos"]), minlength=7).tolist()
            info["fine_classes"] = sorted({fn[i] for i in t["split"]["train"][2]})
        R["tasks"][k] = info
        log(f"{TASKS[k]}: train {len(ytr)} (fit {len(t['idx_tr'])}, val {len(t['idx_va'])}), "
            f"test {len(yte)}, counts {info['train_counts']}")

    # ------------------------------------------------------------ признаки для классических методов
    feats, ratios, ncomp = {}, {}, {}
    for group, ks in {"binary": ["binary"], "multi": ["multi_cat", "multi_ohe"],
                      "multilabel": ["multilabel"]}.items():
        t = tasks[ks[0]]
        xtr, xte = to_unit(t["split"]["train"][0]), to_unit(t["split"]["test"][0])
        t0 = time.time()
        pca = GpuPCA(PCA_VARIANCE).fit(xtr)
        ztr, zte = pca.transform(xtr), pca.transform(xte)
        log(f"PCA ({group}): {pca.n_components_} компонент, {time.time() - t0:.1f} с на {DEVICE}")
        ratios[group], ncomp[group] = pca.explained_ratio_, pca.n_components_
        for k in ks:
            feats[k] = (ztr, zte)
        if group == "multi":
            rec = pca.inverse_transform(zte[:8])
            R["pca_example"] = {"orig": xte[:8].tolist(), "rec": rec.tolist()}
    R["pca_components"] = ncomp
    R["figs"]["pca"] = plots.pca_curve(ratios, ncomp, "fig04_pca_variance.png")
    # оригинал и восстановление по главным компонентам
    orig = (np.array(R["pca_example"]["orig"]).reshape(-1, 32, 32, 3) * 255).clip(0, 255).astype(np.uint8)
    rec = (np.array(R["pca_example"]["rec"]).reshape(-1, 32, 32, 3) * 255).clip(0, 255).astype(np.uint8)
    R["figs"]["pca_rec"] = plots.examples([("исходные", orig), (f"{ncomp['multi']} компонент", rec)],
                                          "fig05_pca_reconstruction.png")
    del R["pca_example"]

    # ------------------------------------------------------------ классические методы
    preds, results, cms = {}, {}, {}
    for k, t in tasks.items():
        log(f"\n=== {TASKS[k]}: классические методы ===")
        ztr, zte = feats[k]
        y_full, y_te = t["split"]["train"][1], t["split"]["test"][1]
        itr, iva = t["idx_tr"], t["idx_va"]
        results[k], preds[k], cms[k] = {}, {}, {}
        grids = {}
        for mth in METHODS:
            t0 = time.time()
            res = tune_and_fit(mth, k, ztr[itr], y_full[itr], ztr[iva], y_full[iva], ztr, y_full,
                               zte, log=log)
            met = full_metrics(k, y_te, res["pred"])
            cm = confusion(k, y_te, res["pred"], len(t["labels"]), t.get("combos"))
            results[k][mth] = {"best_params": res["best_params"], "best_val": res["best_val"],
                               "fit_time": res["fit_time"], "pred_time": res["pred_time"],
                               "total_time": time.time() - t0, "test": met, "cm": cm}
            preds[k][mth], cms[k][mth], grids[mth] = res["pred"], cm, res["grid"]
            pd.DataFrame(res["grid"]).to_csv(os.path.join(OUT_DIR, f"grid_{k}_{mth}.csv"),
                                             index=False, encoding="utf-8-sig")
            log(f"  {METHODS[mth]}: лучшие {res['best_params']}, val {res['best_val']:.4f}, "
                f"test accuracy {met['accuracy']:.4f}, обучение {res['fit_time']:.1f} с")
        metric_label = "Сбалансированная accuracy (val)" if k == "binary" else \
            "Доля точных совпадений (val)" if k == "multilabel" else "Accuracy (val)"
        R["figs"][f"tuning_{k}"] = plots.tuning(grids, TASKS[k], f"fig_tuning_{k}.png", metric_label)

    # ------------------------------------------------------------ свёрточные сети
    R["cnn"] = {}
    for k, t in tasks.items():
        log(f"\n=== {TASKS[k]}: свёрточные сети ===")
        x_full, y_full = t["split"]["train"][0], t["split"]["train"][1]
        x_te, y_te = t["split"]["test"][0], t["split"]["test"][1]
        itr, iva = t["idx_tr"], t["idx_va"]
        xt = torch.as_tensor(x_full[itr], device=DEVICE).permute(0, 3, 1, 2).float() / 255.0
        mean = xt.mean((0, 2, 3), keepdim=True)
        std = xt.std((0, 2, 3), keepdim=True)
        X_tr, X_va, X_te = (to_tensor(a, mean, std) for a in (x_full[itr], x_full[iva], x_te))
        hist = {}
        for name in CNN_NAMES:
            model, info = train(name, k, X_tr, y_full[itr], X_va, y_full[iva], log=log)
            t0 = time.time()
            pred, _ = evaluate(model, X_te, k)
            if DEVICE.type == "cuda":
                torch.cuda.synchronize()
            met = full_metrics(k, y_te, pred)
            cm = confusion(k, y_te, pred, len(t["labels"]), t.get("combos"))
            results[k][name] = {"best_params": {"epoch": info["best_epoch"]}, "best_val": info["best_val"],
                                "fit_time": info["fit_time"], "pred_time": time.time() - t0,
                                "test": met, "cm": cm, "n_params": n_params(model)}
            preds[k][name], cms[k][name] = pred, cm
            hist[name] = info
            R["cnn"].setdefault(name, {})[k] = {"layers": layer_table(model), "n_params": n_params(model),
                                                "best_epoch": info["best_epoch"], "epochs": info["epochs"],
                                                "history": info["history"]}
            log(f"  {CNN_NAMES[name]}: параметров {n_params(model)}, эпоха {info['best_epoch']}, "
                f"test accuracy {met['accuracy']:.4f}, обучение {info['fit_time']:.1f} с")
            del model
            torch.cuda.empty_cache()
        acc_label = "Доля точных совпадений" if k == "multilabel" else "Accuracy"
        R["figs"][f"learning_{k}"] = plots.learning_curves(hist, CNN_NAMES, TASKS[k],
                                                           f"fig_learning_{k}.png", acc_label)

    # ------------------------------------------------------------ матрицы ошибок
    for k, t in tasks.items():
        if k == "multilabel":
            labs = t["labels"]
            rl = [" + ".join(labs[j] for j in c) if len(c) > 1 else labs[c[0]] for c in t["combos"]]
            cl = rl + ["недопустимая"]
        else:
            rl = cl = t["labels"]
        accs = {m: results[k][m]["test"]["accuracy"] for m in cms[k]}
        R["figs"][f"cm_{k}"] = plots.confusion_grid(cms[k], ALL_TITLES, accs, rl, cl, TASKS[k],
                                                    f"fig_cm_{k}.png")
    R["figs"]["label_acc"] = plots.label_accuracy(
        {m: results["multilabel"][m]["test"]["label_accuracy"] for m in results["multilabel"]},
        tasks["multilabel"]["labels"], ALL_TITLES, "fig_multilabel_labels.png")

    # ------------------------------------------------------------ сравнение
    table = {k: {m: results[k][m]["test"]["accuracy"] for m in results[k]} for k in results}
    R["figs"]["comparison"] = plots.comparison(table, ALL_TITLES, TASKS, "fig_comparison.png")
    R["figs"]["params"] = plots.params_bar(
        {k: {n: results[k][n]["n_params"] for n in CNN_NAMES} for k in tasks},
        {k: v.split(":")[0] for k, v in CNN_NAMES.items()}, "fig_params.png")

    rows = []
    for k in results:
        for m, r in results[k].items():
            row = {"Задача": TASKS[k], "Метод": ALL_TITLES[m], "Гиперпараметры": json.dumps(jsonable(r["best_params"]), ensure_ascii=False),
                   "Критерий на валидации": r["best_val"], "Время обучения, с": r["fit_time"]}
            row.update({kk: vv for kk, vv in r["test"].items() if not isinstance(vv, list)})
            rows.append(row)
    pd.DataFrame(rows).to_excel(os.path.join(OUT_DIR, "results_Comparison.xlsx"), index=False)
    for k, t in tasks.items():
        y_te = t["split"]["test"][1]
        df = pd.DataFrame({"fine_label": [fn[i] for i in t["split"]["test"][2]]})
        if y_te.ndim == 1:
            df["true"] = y_te
            for m, p in preds[k].items():
                df[m] = p
        else:
            df["true"] = ["".join(map(str, r)) for r in y_te]
            for m, p in preds[k].items():
                df[m] = ["".join(map(str, r)) for r in p]
        df.to_csv(os.path.join(OUT_DIR, f"predictions_{k}.csv"), index=False, encoding="utf-8-sig")

    R["results"] = results
    R["grids"] = GRIDS
    R["total_time"] = time.time() - t_start
    with open(os.path.join(OUT_DIR, "results.json"), "w", encoding="utf-8") as f:
        json.dump(jsonable(R), f, ensure_ascii=False, indent=1)
    log(f"\nГотово за {R['total_time'] / 60:.1f} мин")


if __name__ == "__main__":
    main()
