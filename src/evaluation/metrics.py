"""Metric nhị phân + tối ưu ngưỡng τ* + bootstrap CI. Quy ước: tumor = 1 (dương), notumor = 0."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, matthews_corrcoef, roc_auc_score


def _safe(fn, *a, **k):
    try:
        return float(fn(*a, **k))
    except ValueError:
        return float("nan")


def threshold_metrics(y, p, tau: float) -> dict:
    y = np.asarray(y).astype(int)
    pred = (np.asarray(p) >= tau).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    sens = tp / max(tp + fn, 1)
    spec = tn / max(tn + fp, 1)
    prec = tp / max(tp + fp, 1)
    npv = tn / max(tn + fn, 1)
    f1 = 2 * prec * sens / max(prec + sens, 1e-12)
    f2 = 5 * prec * sens / max(4 * prec + sens, 1e-12)
    return {"threshold": float(tau), "sensitivity": sens, "specificity": spec, "precision": prec, "npv": npv,
            "f1": f1, "f2": f2, "balanced_accuracy": (sens + spec) / 2, "accuracy": (tp + tn) / len(y),
            "mcc": _safe(matthews_corrcoef, y, pred), "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}}


def ranking_metrics(y, p) -> dict:
    y, p = np.asarray(y).astype(int), np.asarray(p, dtype=float)
    return {"roc_auc": _safe(roc_auc_score, y, p),
            "pr_auc_tumor": _safe(average_precision_score, y, p),
            "pr_auc_notumor": _safe(average_precision_score, 1 - y, 1 - p)}


def tune_threshold(y, p, min_sensitivity: float = 0.95, objective: str = "specificity") -> dict:
    """Quét mọi ngưỡng; trong vùng Sensitivity >= min_sensitivity chọn ngưỡng tối đa `objective`
    (specificity hoặc f2; hòa thì ưu tiên specificity rồi ngưỡng cao hơn). Không có ngưỡng thỏa -> tối đa F2."""
    y, p = np.asarray(y).astype(int), np.asarray(p, dtype=float)
    cands = np.unique(np.concatenate([p, [0.5]]))
    P, N = max(y.sum(), 1), max((1 - y).sum(), 1)
    pred = p[None, :] >= cands[:, None]
    tp = (pred & (y == 1)).sum(1); fp = (pred & (y == 0)).sum(1)
    sens = tp / P; spec = 1 - fp / N
    prec = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1), 1.0)
    f2 = 5 * prec * sens / np.maximum(4 * prec + sens, 1e-12)
    feas = sens >= min_sensitivity
    score = spec if objective == "specificity" else f2
    if feas.any():
        key = np.lexsort((cands, spec, np.where(feas, score, -np.inf)))
        i, status = key[-1], "constraint_met"
    else:
        i, status = int(np.lexsort((cands, f2))[-1]), "fallback_max_f2"
    return {"tau": float(cands[i]), "status": status, "objective": objective, "min_sensitivity": min_sensitivity,
            "val_sensitivity": float(sens[i]), "val_specificity": float(spec[i]), "val_f2": float(f2[i])}


def full_report(y, p, tau: float) -> dict:
    return {**ranking_metrics(y, p), "at_tau_star": threshold_metrics(y, p, tau), "at_0.5": threshold_metrics(y, p, 0.5)}


def bootstrap_ci(y, p, tau: float, n_boot: int = 1000, seed: int = 0) -> dict:
    y, p = np.asarray(y).astype(int), np.asarray(p, dtype=float)
    rng = np.random.default_rng(seed)
    keys = ["roc_auc", "pr_auc_notumor", "sensitivity", "specificity", "f2", "balanced_accuracy"]
    vals = {k: [] for k in keys}
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        r = ranking_metrics(y[idx], p[idx]); t = threshold_metrics(y[idx], p[idx], tau)
        for k in keys:
            vals[k].append(r.get(k, t.get(k)))
    return {k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] if v else [np.nan, np.nan]
            for k, v in vals.items()}
