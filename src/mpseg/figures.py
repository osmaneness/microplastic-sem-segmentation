"""Nitel karşılaştırma şekilleri: görüntü, yer-gerçekliği ve varyant çıktıları yan yana.

Çalıştırma (önce `python -m mpseg.evaluate`):
    python -m mpseg.figures --mask gt
    python -m mpseg.figures --mask unet --run runs/unet

Her kırpım için, o kırpımın test katında seçilmiş parametreler kullanılır. Örnekler
B4'ün B1'e göre en çok kazandığı, en çok kaybettiği ve ortanca durumlardan seçilir;
böylece başarısız örnekler de görünür (rapor §10.1).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import data as D  # noqa: E402
from .postprocess import Params, run_variant  # noqa: E402

_FIELDS = set(Params.__dataclass_fields__)


def palette(n: int = 256, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.vstack([[0, 0, 0], rng.uniform(0.3, 1.0, (n - 1, 3))])


def colorize(lab: np.ndarray, pal: np.ndarray) -> np.ndarray:
    return pal[np.where(lab > 0, (lab - 1) % (len(pal) - 1) + 1, 0)]


def params_for(chosen: pd.DataFrame, variant: str, fold: int) -> Params:
    row = chosen[(chosen["variant"] == variant) & (chosen["fold"] == fold)].iloc[0]
    return Params(**{k: type(getattr(Params(), k))(row[k]) for k in _FIELDS})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=Path("data/raw"))
    ap.add_argument("--mask", choices=["gt", "unet"], default="gt")
    ap.add_argument("--run", type=Path, default=Path("runs/unet"))
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--results", type=Path, default=None)
    ap.add_argument("--n", type=int, default=2, help="her gruptan (kazanç / ortanca / kayıp) örnek sayısı")
    a = ap.parse_args()
    res = a.results or Path("results") / a.mask
    per = pd.read_csv(res / "per_image.csv")
    chosen = pd.read_csv(res / "chosen_params.csv")
    ar = D.Archive(a.raw)
    pred = np.load(a.run / "pred_crops.npz") if a.mask == "unet" else None

    A = per[per["track"] == "A"]
    piv = A.pivot(index="name", columns="variant", values="tp50")
    gain = (piv["B4"] - piv["B1"]).sort_values()
    mid = len(gain) // 2
    names = list(gain.index[-a.n:][::-1]) + list(gain.index[mid : mid + a.n]) + list(gain.index[: a.n])
    fold_of = A.drop_duplicates("name").set_index("name")["fold"]

    variants = ["B1", "B2", "B3", "B4"]
    pal = palette()
    fig, axes = plt.subplots(len(names), 2 + len(variants), figsize=(3.2 * (2 + len(variants)), 3.2 * len(names)))
    for r, name in enumerate(names):
        img, inst = D.load_crop(ar, name)
        fold = int(fold_of[name])
        thr = a.thr
        if "thr" in chosen.columns:  # kat dışı seçilmiş eşik (evaluate ön adımı)
            thr = float(chosen[chosen["fold"] == fold]["thr"].iloc[0])
        mask = inst > 0 if pred is None else pred[name] / 255.0 > thr
        axes[r, 0].imshow(img, cmap="gray")
        axes[r, 0].set_title(f"{name}", fontsize=10)
        axes[r, 1].imshow(colorize(inst, pal))
        axes[r, 1].set_title(f"yer-gerçekliği  n={int(inst.max())}", fontsize=10)
        for c, v in enumerate(variants, start=2):
            lab, _ = run_variant(v, mask, params_for(chosen, v, int(fold_of[name])), img)
            row = A[(A["name"] == name) & (A["variant"] == v)].iloc[0]
            axes[r, c].imshow(colorize(lab, pal))
            axes[r, c].set_title(f"{v}  n={int(lab.max())}  TP={int(row['tp50'])}", fontsize=10)
    for ax in axes.ravel():
        ax.axis("off")
    fig.tight_layout()
    out = res / "ornekler.png"
    fig.savefig(out, dpi=110)
    print(out)


if __name__ == "__main__":
    main()
