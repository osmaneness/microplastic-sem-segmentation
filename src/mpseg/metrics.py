"""Değerlendirme ölçütleri (rapor §9.3).

Örnek etiketleri tamsayı görüntüdür; bir örnek birden çok kopuk parçadan oluşabilir
(altta kalan lif). Eşleştirme piksel kümeleri üzerinden yapıldığı için bu durum
doğal olarak desteklenir.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

# ------------------------------------------------------------------- semantik


def dice(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.astype(bool), b.astype(bool)
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else float(2.0 * (a & b).sum() / s)


def iou(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.astype(bool), b.astype(bool)
    u = (a | b).sum()
    return 1.0 if u == 0 else float((a & b).sum() / u)


# ------------------------------------------------------------------- instance


def overlap_table(gt: np.ndarray, pred: np.ndarray):
    """(kesişim matrisi [G,P], gt alanları, pred alanları). Arka plan hariç."""
    gi, g = np.unique(gt, return_inverse=True)
    pi, q = np.unique(pred, return_inverse=True)
    joint = np.bincount(g.ravel() * len(pi) + q.ravel(), minlength=len(gi) * len(pi))
    joint = joint.reshape(len(gi), len(pi)).astype(np.float64)
    ga, pa = joint.sum(1), joint.sum(0)
    gk, pk = gi != 0, pi != 0
    return joint[np.ix_(gk, pk)], ga[gk], pa[pk]


def instance_stats(
    gt: np.ndarray,
    pred: np.ndarray,
    thresholds: tuple[float, ...] = (0.5, 0.75),
) -> dict:
    """Tek görüntü için TP/FP/FN, sayım ve hata türleri.

    over_split : en az iki tahmin parçasına bölünmüş GT nesnesi sayısı
                 (parçanın >=%50'si GT içinde ve GT'nin >=%10'unu kaplıyor)
    merged     : en az iki GT nesnesinin çoğunu (>=%50) yutan tahmin sayısı
    """
    inter, ga, pa = overlap_table(gt, pred)
    n_gt, n_pred = len(ga), len(pa)
    out: dict = {"n_gt": n_gt, "n_pred": n_pred, "count_err": n_pred - n_gt}
    if n_gt and n_pred:
        union = ga[:, None] + pa[None, :] - inter
        m = inter / union
        r, c = linear_sum_assignment(-m)
        matched = m[r, c]
        in_pred = inter / pa[None, :]
        in_gt = inter / ga[:, None]
        out["over_split"] = int((((in_pred >= 0.5) & (in_gt >= 0.1)).sum(1) >= 2).sum())
        out["merged"] = int(((in_gt >= 0.5).sum(0) >= 2).sum())
        out["mean_matched_iou"] = float(matched[matched >= 0.5].mean()) if (matched >= 0.5).any() else 0.0
    else:
        matched = np.zeros(0)
        out.update(over_split=0, merged=0, mean_matched_iou=0.0)
    for t in thresholds:
        tp = int((matched >= t).sum())
        k = f"{int(round(t * 100))}"
        out[f"tp{k}"], out[f"fp{k}"], out[f"fn{k}"] = tp, n_pred - tp, n_gt - tp
    return out


def prf(tp: float, fp: float, fn: float) -> tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def summarize(df: pd.DataFrame) -> dict:
    """Görüntü başına satırlardan toplu ölçütler (mikro ortalama F1, sayım MAE/bias)."""
    out: dict = {"n_images": len(df)}
    for k in ("50", "75"):
        if f"tp{k}" in df:
            p, r, f = prf(df[f"tp{k}"].sum(), df[f"fp{k}"].sum(), df[f"fn{k}"].sum())
            out[f"precision{k}"], out[f"recall{k}"], out[f"f1_{k}"] = p, r, f
    out["count_mae"] = float(df["count_err"].abs().mean())
    out["count_bias"] = float(df["count_err"].mean())
    for k in ("over_split", "merged"):
        if k in df:
            out[k] = int(df[k].sum())
    return out


# ------------------------------------------------------------------ bootstrap


def cluster_bootstrap(
    df: pd.DataFrame,
    stat: Callable[[pd.DataFrame], float],
    group_col: str = "group",
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Mikrograf (grup) düzeyinde yeniden örneklemeyle %95 GA: (nokta, alt, üst).

    Aynı mikrograftan gelen kırpımlar bağımsız değildir; bu yüzden görüntü değil
    grup yeniden örneklenir.
    """
    rng = np.random.default_rng(seed)
    df = df.reset_index(drop=True)
    groups = df[group_col].to_numpy()
    idx_by_group = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    vals = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, len(idx_by_group), len(idx_by_group))
        vals[b] = stat(df.iloc[np.concatenate([idx_by_group[i] for i in pick])])
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return float(stat(df)), float(lo), float(hi)


def paired_bootstrap_diff(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    stat: Callable[[pd.DataFrame], float],
    key: str = "name",
    group_col: str = "group",
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """stat(A) - stat(B) farkı için eşleştirilmiş grup bootstrap GA.

    Aynı yeniden örnekleme iki yönteme birlikte uygulanır; aralık 0'ı içermiyorsa
    fark bu veri üzerinde tutarlıdır.
    """
    a = df_a.set_index(key).sort_index()
    b = df_b.set_index(key).sort_index()
    if not a.index.equals(b.index):
        raise ValueError("iki yöntem aynı görüntü kümesi üzerinde değil")
    rng = np.random.default_rng(seed)
    groups = a[group_col].to_numpy()
    idx_by_group = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    vals = np.empty(n_boot)
    for i in range(n_boot):
        pick = rng.integers(0, len(idx_by_group), len(idx_by_group))
        rows = np.concatenate([idx_by_group[j] for j in pick])
        vals[i] = stat(a.iloc[rows]) - stat(b.iloc[rows])
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return float(stat(a) - stat(b)), float(lo), float(hi)


def f1_50(df: pd.DataFrame) -> float:
    return prf(df["tp50"].sum(), df["fp50"].sum(), df["fn50"].sum())[2]


def f1_75(df: pd.DataFrame) -> float:
    return prf(df["tp75"].sum(), df["fp75"].sum(), df["fn75"].sum())[2]


def count_mae(df: pd.DataFrame) -> float:
    return float(df["count_err"].abs().mean())
