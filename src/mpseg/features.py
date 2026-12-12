"""Bağlı bileşen başına geometri ve iskelet göstergeleri (rapor §8.1, 3. aşama).

Bütün ölçümler görüntünün tamamında tek geçişte hesaplanır; bileşen başına döngü
yalnızca regionprops içindedir. Çıktı, etiket numarasıyla indekslenmiş bir DataFrame'dir.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.measure import label, regionprops_table
from skimage.morphology import h_maxima, skeletonize

_NB8 = np.ones((3, 3), dtype=np.uint8)


@dataclass
class Skeleton:
    """İskelet ve üzerindeki özel noktalar."""

    skel: np.ndarray  # bool, iskelet pikselleri
    endpoints: np.ndarray  # bool, tam 1 komşusu olan iskelet pikselleri
    junctions: np.ndarray  # int, dallanma kümelerinin etiketleri (0 = yok)
    n_junctions: int


def skeleton_points(mask: np.ndarray) -> Skeleton:
    skel = skeletonize(mask.astype(bool))
    nb = ndi.convolve(skel.astype(np.uint8), _NB8, mode="constant") - 1
    endpoints = skel & (nb == 1)
    # Bir kavşak çoğu zaman birkaç komşu pikselden oluşur; kümeyi tek dallanma say.
    junctions, n_j = ndi.label(skel & (nb >= 3), structure=_NB8)
    return Skeleton(skel, endpoints, junctions, n_j)


def distance_peaks(mask: np.ndarray, h: float = 2.0) -> tuple[np.ndarray, np.ndarray]:
    """Mesafe dönüşümü ve h-maxima tepe etiketleri.

    h, iki tepenin ayrı sayılması için aralarındaki boğumun en az kaç piksel
    "derin" olması gerektiğini belirler; büyük h daha az marker üretir.
    """
    dist = ndi.distance_transform_edt(mask)
    peaks = h_maxima(dist, h) > 0
    markers, _ = ndi.label(peaks & mask.astype(bool), structure=_NB8)
    return dist, markers


def _count_per_label(labels: np.ndarray, points: np.ndarray, n: int) -> np.ndarray:
    return np.bincount(labels[points], minlength=n + 1)[: n + 1]


def component_features(
    labels: np.ndarray,
    *,
    h: float | None = None,
    skeleton: Skeleton | None = None,
) -> pd.DataFrame:
    """Her bileşen için şekil + iskelet + tepe göstergeleri.

    Sütunlar
    --------
    area, perimeter, solidity, eccentricity, major, minor : regionprops
    skel_len      : iskelet piksel sayısı
    n_end, n_junc : iskelet uç ve dallanma noktası sayısı
    mean_width    : area / skel_len
    max_width     : 2 * en büyük iç mesafe
    elongation    : skel_len / mean_width  (= skel_len^2 / area)
    seg_elong     : dal başına uzanım = skel_len / ((n_junc + 1) * mean_width).
                    Lif ağlarında kavşaklar arası dallar genişliğe göre uzundur;
                    dallı budaklı fragmanlarda iskelet uzun ama dallar kısadır.
    n_peaks       : h-maxima tepe sayısı (yalnızca h verilirse)
    """
    n = int(labels.max())
    if n == 0:
        return pd.DataFrame(
            columns=[
                "area", "perimeter", "solidity", "eccentricity", "major", "minor",
                "skel_len", "n_end", "n_junc", "mean_width", "max_width",
                "elongation", "seg_elong", "n_peaks",
            ]
        ).rename_axis("label")

    mask = labels > 0
    sk = skeleton if skeleton is not None else skeleton_points(mask)
    if h is not None:
        dist, markers = distance_peaks(mask, h)
    else:
        dist, markers = ndi.distance_transform_edt(mask), None

    props = regionprops_table(
        labels,
        properties=(
            "label", "area", "perimeter", "solidity", "eccentricity",
            "axis_major_length", "axis_minor_length",
        ),
    )
    df = pd.DataFrame(props).set_index("label")
    df = df.rename(columns={"axis_major_length": "major", "axis_minor_length": "minor"})
    idx = df.index.to_numpy()

    skel_len = _count_per_label(labels, sk.skel, n)
    n_end = _count_per_label(labels, sk.endpoints, n)

    # Her kavşak kümesini ve her tepeyi tek bir temsilci pikselle bileşene bağla.
    def _objects_per_label(obj_labels: np.ndarray) -> np.ndarray:
        k = int(obj_labels.max())
        if k == 0:
            return np.zeros(n + 1, dtype=np.int64)
        flat = obj_labels.ravel()
        pos = np.flatnonzero(flat)
        _, first = np.unique(flat[pos], return_index=True)
        owner = labels.ravel()[pos[first]]
        return np.bincount(owner, minlength=n + 1)[: n + 1]

    n_junc = _objects_per_label(sk.junctions)
    n_peaks = _objects_per_label(markers) if markers is not None else np.ones(n + 1, dtype=np.int64)
    max_dist = np.zeros(n + 1)
    max_dist[1:] = ndi.maximum(dist[mask], labels=labels[mask], index=np.arange(1, n + 1))

    df["skel_len"] = np.maximum(skel_len[idx], 1)
    df["n_end"] = n_end[idx]
    df["n_junc"] = n_junc[idx]
    df["mean_width"] = df["area"] / df["skel_len"]
    df["max_width"] = 2.0 * max_dist[idx]
    df["elongation"] = df["skel_len"] / df["mean_width"]
    df["seg_elong"] = df["skel_len"] / ((df["n_junc"] + 1) * df["mean_width"])
    df["n_peaks"] = np.maximum(n_peaks[idx], 1)
    return df


def label_mask(mask: np.ndarray, min_area: int = 0) -> np.ndarray:
    """8-bağlantılı bileşen etiketleme; min_area altındaki bileşenler atılır."""
    lab = label(mask.astype(bool), connectivity=2)
    if min_area > 0 and lab.max() > 0:
        areas = np.bincount(lab.ravel())
        small = np.flatnonzero(areas < min_area)
        small = small[small > 0]
        if small.size:
            lab[np.isin(lab, small)] = 0
            lab = label(lab > 0, connectivity=2)
    return lab
