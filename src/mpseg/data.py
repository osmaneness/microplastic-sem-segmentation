"""Microplastics_SEM v3 arşivlerini zip'ten doğrudan okuyan yükleyiciler.

Arşivler açılmaz: dosya yolları uzun olduğu için Windows'ta sorun çıkarır ve
gerek de yoktur. Kullanılan alt kümeler:

  İz A (örnek maskeli) : dataset2  [fibre_1crop]_Exp3   101 kırpım, 512x512
        görüntü           image/<ad>.png
        örnek etiketi     label_color_map/<ad>.png   (her lif ayrı renk)
        sayım             counts_fibre_1crop.txt
  İz B (yalnız sayım)  : dataset1  [datasets_subset]_Exp2/{bead,fibre_1,fragment_1,fragment_2}
        görüntü + ikili maske + counts_<alt küme>.txt
  Semantik eğitim      : dataset1  [datasets_full]_Exp1_Exp4   237 mikrograf

Grup kimliği özgün mikrograftır: "89-2" kırpımı "polyester_89" mikrografından gelir
ve ikisi aynı grupta tutulur.
"""

from __future__ import annotations

import io
import os
import re
import zipfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from skimage.io import imread
from skimage.transform import resize

FULL = "dataset1/[datasets_full]_Exp1_Exp4"
SUBSET = "dataset1/[datasets_subset]_Exp2"
CROPS = "dataset2/[fibre_1crop]_Exp3"
COUNT_SUBSETS = ("bead", "fibre_1", "fragment_1", "fragment_2")
ALL_SUBSETS = ("bead", "fibre_1", "fibre_2", "fragment_1", "fragment_2")

# Mendeley Data API'sinin yayımladığı özetler (sürüm 3).
SHA256 = {
    "dataset1.zip": "3c41414e3783473a158085b0f1f8c5956ebc9b372128c53e76827fc0c3a2737c",
    "dataset2.zip": "4a59eb0fc9483b89d5b963a8f55e0c825d77493f3d17c0bb2b85ea90f08980fa",
    "dataset3.zip": "26757117a14ca3706fa222adc7d43477d76dabfbff07bcafc1eb25c11c33b779",
}


def _is_junk(name: str) -> bool:
    base = name.rsplit("/", 1)[-1]
    return "__MACOSX" in name or base.startswith("._") or base == ".DS_Store"


@lru_cache(maxsize=8)
def _zip_for(path: str, pid: int) -> zipfile.ZipFile:
    return zipfile.ZipFile(path)


def _zip(path: str) -> zipfile.ZipFile:
    # Süreç başına ayrı dosya tanıtıcısı. Linux'ta (Colab) işçi süreçler fork ile
    # doğar; ana süreçte açılmış ZipFile'ı paylaşırlarsa dosya konumu ortak olur ve
    # eşzamanlı okumalar bozuk veri döndürür (zlib "invalid block type").
    return _zip_for(path, os.getpid())


@dataclass(frozen=True)
class Archive:
    """data/raw klasöründeki arşivlere erişim."""

    raw_dir: Path

    def zip(self, n: int) -> zipfile.ZipFile:
        return _zip(str(Path(self.raw_dir) / f"dataset{n}.zip"))

    def names(self, n: int, prefix: str, suffix: str = ".png") -> list[str]:
        return sorted(
            x
            for x in self.zip(n).namelist()
            if x.startswith(prefix) and x.endswith(suffix) and not _is_junk(x)
        )

    def read(self, n: int, name: str) -> np.ndarray:
        return imread(io.BytesIO(self.zip(n).read(name)))

    def text(self, n: int, name: str) -> str:
        return self.zip(n).read(name).decode("utf-8", "replace")


def to_gray(a: np.ndarray) -> np.ndarray:
    """Arşivde aynı klasörde hem gri hem RGBA dosyalar var; hepsini uint8 griye indir."""
    if a.ndim == 3:
        a = a[..., 0]
    return a.astype(np.uint8)


def to_mask(a: np.ndarray) -> np.ndarray:
    """İkili etiket: bazı dosyalar bool, bazıları 0-255 (kenar yumuşatmalı), bazıları RGBA."""
    if a.ndim == 3:
        a = a[..., 0]
    if a.dtype == bool:
        return a
    return a > 127


def color_to_instances(rgb: np.ndarray, min_pixels: int = 30) -> np.ndarray:
    """Renk kodlu etiketi örnek kimliklerine çevirir (0 = arka plan).

    min_pixels altındaki renkler kenar yumuşatma artığıdır ve atılır.
    """
    c = rgb[..., :3].astype(np.int64)
    key = (c[..., 0] << 16) | (c[..., 1] << 8) | c[..., 2]
    u, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    lut = np.zeros(len(u), dtype=np.int32)
    k = 0
    for i, (val, n) in enumerate(zip(u, cnt)):
        if val != 0 and n >= min_pixels:
            k += 1
            lut[i] = k
    return lut[inv].reshape(key.shape)


def parse_counts(text: str) -> dict[str, int]:
    out = {}
    for ln in text.splitlines():
        parts = ln.split()
        if len(parts) >= 2 and parts[-1].lstrip("-").isdigit():
            out[Path(parts[0]).stem] = int(parts[-1])
    return out


def crop_group(name: str) -> str:
    """'89-2' -> 'polyester_89'."""
    return "polyester_" + name.split("-")[0]


# ------------------------------------------------------------------------- tablolar


def index_micrographs(ar: Archive) -> pd.DataFrame:
    """237 mikrografın sınıfı ve grup kimliği (name, subset, group)."""
    rows = []
    for s in ALL_SUBSETS:
        for n in ar.names(1, f"{SUBSET}/{s}/image/"):
            stem = Path(n).stem
            rows.append({"name": stem, "subset": s, "group": stem})
    return pd.DataFrame(rows)


def index_crops(ar: Archive) -> pd.DataFrame:
    counts = parse_counts(ar.text(2, f"{CROPS}/counts_fibre_1crop.txt"))
    rows = []
    for n in ar.names(2, f"{CROPS}/image/"):
        stem = Path(n).stem
        rows.append(
            {"name": stem, "subset": "fibre_1crop", "group": crop_group(stem),
             "count_txt": counts.get(stem)}
        )
    return pd.DataFrame(rows)


def index_count_track(ar: Archive) -> pd.DataFrame:
    rows = []
    for s in COUNT_SUBSETS:
        counts = parse_counts(ar.text(1, f"{SUBSET}/{s}/counts_{s}.txt"))
        for n in ar.names(1, f"{SUBSET}/{s}/image/"):
            stem = Path(n).stem
            if stem in counts:
                rows.append({"name": stem, "subset": s, "group": stem, "count_txt": counts[stem]})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------- örnekler


def load_crop(ar: Archive, name: str) -> tuple[np.ndarray, np.ndarray]:
    """(gri görüntü, örnek etiketleri) — iz A."""
    img = to_gray(ar.read(2, f"{CROPS}/image/{name}.png"))
    inst = color_to_instances(ar.read(2, f"{CROPS}/label_color_map/{name}.png"))
    return img, inst


def load_micrograph(
    ar: Archive, subset: str, name: str, max_side: int | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """(gri görüntü, ikili maske). max_side verilirse uzun kenar buna indirilir.

    fragment_1 görüntüleri 1800x2560, diğerleri ~900x1280'dir; ortak ölçek için
    max_side=1280 kullanılır.
    """
    img = to_gray(ar.read(1, f"{SUBSET}/{subset}/image/{name}.png"))
    msk = to_mask(ar.read(1, f"{SUBSET}/{subset}/label/{name}.png"))
    if msk.shape != img.shape:
        msk = resize(msk, img.shape, order=0, anti_aliasing=False) > 0.5
    if max_side and max(img.shape) > max_side:
        f = max_side / max(img.shape)
        shape = (round(img.shape[0] * f), round(img.shape[1] * f))
        img = (resize(img, shape, order=1, anti_aliasing=True) * 255).astype(np.uint8)
        msk = resize(msk.astype(float), shape, order=1, anti_aliasing=True) > 0.5
    return img, msk


# ------------------------------------------------------------------------- bölmeler


def authors_split(ar: Archive) -> dict[str, str]:
    """Yazarların Mask R-CNN bölmesi: kırpım adı -> train/val/test."""
    out = {}
    for n in ar.zip(2).namelist():
        m = re.search(r"label_VIA/(train|val|test)/([^/]+)\.jpg$", n)
        if m and not _is_junk(n):
            out[m.group(2)] = m.group(1)
    return out


def make_folds(units: pd.DataFrame, k: int = 5, seed: int = 0) -> pd.DataFrame:
    """Grup düzeyinde, alt kümeye göre dengeli k-kat ataması.

    units: her satır bir özgün mikrograf (name, subset, group). 'group', örtüşen
    alanlar birleştirildikten sonraki süper gruptur; aynı gruptaki her şey aynı
    kata düşer. Gruplar büyükten küçüğe, o alt kümede en boş kata yerleştirilir.
    """
    rng = np.random.default_rng(seed)
    fold_of: dict[str, int] = {}
    for _subset, part in units.groupby("subset", sort=True):
        sizes = part.groupby("group").size()
        groups = list(sizes.index)
        rng.shuffle(groups)
        groups.sort(key=lambda g: -sizes[g])
        load = np.zeros(k, dtype=int)
        for g in groups:
            f = int(np.argmin(load))
            fold_of[g] = f
            load[f] += sizes[g]
    out = units.copy()
    out["fold"] = out["group"].map(fold_of)
    return out


def load_folds(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def attach_folds(df: pd.DataFrame, folds: pd.DataFrame, parent_col: str = "group") -> pd.DataFrame:
    """Örnek tablosuna (kırpım ya da mikrograf) süper grup ve kat bilgisini ekler.

    df[parent_col] özgün mikrograf adıdır; çıktıdaki 'group' süper gruptur.
    """
    m = folds.set_index("name")
    out = df.copy()
    parent = out[parent_col]
    out["group"] = parent.map(m["group"])
    out["fold"] = parent.map(m["fold"])
    if out["fold"].isna().any():
        raise KeyError(f"kat bilgisi olmayan örnekler: {out[out['fold'].isna()]['name'].tolist()[:5]}")
    out["fold"] = out["fold"].astype(int)
    return out
