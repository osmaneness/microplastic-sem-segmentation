"""B0–B4 karşılaştırması: kat içi parametre seçimi, kat dışı değerlendirme.

Çalıştırma:
    python -m mpseg.evaluate --mask gt                 # kusursuz maske (son işlemin üst sınırı)
    python -m mpseg.evaluate --mask unet --run runs/unet

İki iz:
    A  lif kırpımları   : örnek-F1, sayım, bölünme/birleşme hataları (örnek maskesi var)
    B  boncuk/fragman/lif mikrografları : yalnızca sayım hatası (örnek maskesi yok)

Sızıntı önlemi: her varyantın parametreleri, test katı dışındaki katlarda seçilir.
Hedef iki izde ortaktır ve bütün varyantlara aynı uygulanır:

    J = (1 - F1@0.5 [iz A]) + ortalama |sayım hatası| / ortalama gerçek sayım [iz A + iz B]

Her (varyant, parametre, görüntü) üçlüsü bir kez hesaplanır; kat başına seçim bu
tablo üzerinden yapılır.

U-Net maskesinde ek bir ön adım vardır: olasılık eşiği ve en küçük alan (`min_area`)
her kat için diğer katlarda, B1 ile ve aynı J hedefiyle seçilir; sonra bütün varyantlar
o katta aynı maske ayarını kullanır. Kırpımlar mikrografın 2 katı ölçekte olduğundan
seçim iz başına yapılır. `--no-mask-tuning` bu adımı kapatır.
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from . import data as D
from . import metrics as M
from .postprocess import Params, run_variant

# Varyant başına aranan parametreler. Izgaralar bilinçli olarak küçük tutuldu:
# az sayıda bağımsız grup var, geniş arama doğrulama katlarına aşırı uyar.
GRIDS: dict[str, dict[str, list]] = {
    "B0": {"otsu_bright": [True, False], "otsu_sigma": [0.0, 1.0, 2.0]},
    "B1": {},
    "B2": {"h": [1.0, 2.0, 3.0, 5.0, 8.0]},
    "B3": {"max_turn": [30.0, 45.0, 60.0], "junction_scale": [1.0, 1.5], "max_gap": [0.0, 12.0]},
    "B4": {"max_turn": [30.0, 45.0, 60.0], "junction_scale": [1.0, 1.5], "max_gap": [0.0, 12.0],
           "elong_thr": [3.0, 5.0], "h": [2.0, 5.0]},
}


MASK_GRID = {"thr": [0.3, 0.5, 0.7, 0.9], "min_area": [30, 100, 300, 1000, 3000, 6000]}


def configs(variant: str, base: Params) -> list[Params]:
    grid = GRIDS[variant]
    keys = list(grid)
    return [base.updated(**dict(zip(keys, vals))) for vals in itertools.product(*grid.values())]


# ------------------------------------------------------------------ işçi süreç

_STATE: dict = {}


def _init(raw: str, mask: str, run: str | None, thr: float) -> None:
    _STATE["ar"] = D.Archive(Path(raw))
    _STATE["mask"], _STATE["thr"] = mask, thr
    if mask == "unet":
        _STATE["pc"] = np.load(Path(run) / "pred_crops.npz")
        _STATE["pm"] = np.load(Path(run) / "pred_micro.npz")


def _load(track: str, subset: str, name: str, thr: float | None = None):
    """(görüntü, son işleme girecek maske, yer-gerçekliği: örnek etiketi ya da None)."""
    ar = _STATE["ar"]
    thr = _STATE["thr"] if thr is None else thr
    if track == "A":
        img, inst = D.load_crop(ar, name)
        mask = inst > 0 if _STATE["mask"] == "gt" else _STATE["pc"][name] / 255.0 > thr
        return img, mask, inst
    img, gt = D.load_micrograph(ar, subset, name, 1280)
    mask = gt if _STATE["mask"] == "gt" else _STATE["pm"][f"{subset}/{name}"] / 255.0 > thr
    return img, mask, None


def _work(job) -> list[dict]:
    track, subset, name, count_txt, cfgs, thr, min_area = job
    img, mask, inst = _load(track, subset, name, thr)
    rows = []
    for variant, ci, p in cfgs:
        if min_area is not None:
            p = p.updated(min_area=int(min_area))
        t0 = time.perf_counter()
        lab, log = run_variant(variant, mask, p, img)
        dt = time.perf_counter() - t0
        if inst is not None:
            r = M.instance_stats(inst, lab)
        else:
            n = int(lab.max())
            r = {"n_gt": count_txt, "n_pred": n, "count_err": n - count_txt}
        r.update(track=track, subset=subset, name=name, variant=variant, cfg=ci, sec=dt)
        r["decisions"] = json.dumps(log.get("decisions", {}))
        rows.append(r)
    return rows


def _work_mask(job) -> list[dict]:
    """Ön adım: B1'i bütün (eşik, min_area) çiftleriyle çalıştır."""
    track, subset, name, count_txt = job
    rows = []
    for thr in MASK_GRID["thr"]:
        img, mask, inst = _load(track, subset, name, thr)
        for ma in MASK_GRID["min_area"]:
            lab, _ = run_variant("B1", mask, Params(min_area=ma), img)
            if inst is not None:
                r = M.instance_stats(inst, lab)
            else:
                n = int(lab.max())
                r = {"n_gt": count_txt, "n_pred": n, "count_err": n - count_txt}
            r.update(track=track, subset=subset, name=name, thr=thr, min_area=ma)
            rows.append(r)
    return rows


# ------------------------------------------------------------------- seçim


def objective(df: pd.DataFrame) -> float:
    a = df[df["track"] == "A"]
    f1 = M.f1_50(a) if len(a) else 1.0
    rel = df["count_err"].abs().mean() / max(df["n_gt"].mean(), 1e-9)
    return (1.0 - f1) + rel


def select(table: pd.DataFrame, items: pd.DataFrame, n_folds: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Her kat ve varyant için, diğer katlarda en iyi yapılandırmayı seç; test katındaki
    satırlarını döndür. Dönüş: (kat dışı satırlar, seçilen yapılandırmalar)."""
    t = table.merge(items[["track", "subset", "name", "group", "fold"]], on=["track", "subset", "name"])
    picked, chosen = [], []
    for variant, tv in t.groupby("variant"):
        for k in range(n_folds):
            train = tv[tv["fold"] != k]
            scores = train.groupby("cfg").apply(objective, include_groups=False)
            best = int(scores.idxmin())
            chosen.append({"variant": variant, "fold": k, "cfg": best, "train_objective": float(scores.min())})
            picked.append(tv[(tv["fold"] == k) & (tv["cfg"] == best)])
    return pd.concat(picked, ignore_index=True), pd.DataFrame(chosen)


def select_mask(table: pd.DataFrame, items: pd.DataFrame, n_folds: int) -> pd.DataFrame:
    """İz ve kat başına, diğer katlarda J'yi en küçük yapan (eşik, min_area)."""
    t = table.merge(items[["track", "subset", "name", "fold"]], on=["track", "subset", "name"])
    out = []
    for track, tt in t.groupby("track"):
        for k in range(n_folds):
            scores = tt[tt["fold"] != k].groupby(["thr", "min_area"]).apply(objective, include_groups=False)
            thr, ma = scores.idxmin()
            out.append({"track": track, "fold": k, "thr": float(thr), "min_area": int(ma),
                        "train_objective": float(scores.min())})
    return pd.DataFrame(out)


# ------------------------------------------------------------------- özet


def _ci(x: tuple[float, float, float], nd: int = 3) -> str:
    return f"{x[0]:.{nd}f} [{x[1]:.{nd}f}, {x[2]:.{nd}f}]"


def report(oof: pd.DataFrame, n_boot: int, seed: int) -> str:
    L: list[str] = []
    a = oof[oof["track"] == "A"]
    variants = sorted(oof["variant"].unique())
    if len(a):
        L += ["### İz A — lif kırpımları (örnek maskeli, kat dışı)", "",
              f"{a['name'].nunique()} kırpım, {a['group'].nunique()} bağımsız süper grup. "
              "Köşeli parantez: grup düzeyinde bootstrap %95 güven aralığı.", "",
              "| Varyant | F1@0,50 | F1@0,75 | Kesinlik | Duyarlılık | Sayım MAE | Sayım yanlılığı | Fazla bölünen GT | Birleşmiş tahmin |",
              "|---|---|---|---:|---:|---|---:|---:|---:|"]
        for v in variants:
            d = a[a["variant"] == v]
            s = M.summarize(d)
            L.append(
                f"| {v} | {_ci(M.cluster_bootstrap(d, M.f1_50, n_boot=n_boot, seed=seed))} "
                f"| {_ci(M.cluster_bootstrap(d, M.f1_75, n_boot=n_boot, seed=seed))} "
                f"| {s['precision50']:.3f} | {s['recall50']:.3f} "
                f"| {_ci(M.cluster_bootstrap(d, M.count_mae, n_boot=n_boot, seed=seed), 2)} "
                f"| {s['count_bias']:+.2f} | {s['over_split']} | {s['merged']} |"
            )
        if "B4" in variants:
            L += ["", "Eşleştirilmiş farklar (B4 − karşılaştırılan; aralık 0'ı içermiyorsa fark tutarlı):", "",
                  "| Karşılaştırma | ΔF1@0,50 | ΔSayım MAE |", "|---|---|---|"]
            b4 = a[a["variant"] == "B4"]
            for v in (x for x in variants if x != "B4"):
                o = a[a["variant"] == v]
                L.append(
                    f"| B4 − {v} | {_ci(M.paired_bootstrap_diff(b4, o, M.f1_50, n_boot=n_boot, seed=seed))} "
                    f"| {_ci(M.paired_bootstrap_diff(b4, o, M.count_mae, n_boot=n_boot, seed=seed), 2)} |"
                )
        L.append("")
    b = oof[oof["track"] == "B"]
    if len(b):
        subsets = sorted(b["subset"].unique())
        L += ["### İz B — mikrograf sayımı (örnek maskesi yok, kat dışı)", "",
              "Hücre: sayım MAE (yanlılık). Yer-gerçekliği yazarların sayım dosyalarıdır.", "",
              "| Varyant | " + " | ".join(f"{s} (n={b[b['subset'] == s]['name'].nunique()})" for s in subsets) + " | tümü |",
              "|---|" + "---:|" * (len(subsets) + 1)]
        for v in variants:
            d = b[b["variant"] == v]
            cells = []
            for s in subsets:
                e = d[d["subset"] == s]["count_err"]
                cells.append(f"{e.abs().mean():.2f} ({e.mean():+.2f})")
            cells.append(_ci(M.cluster_bootstrap(d, M.count_mae, n_boot=n_boot, seed=seed), 2))
            L.append(f"| {v} | " + " | ".join(cells) + " |")
        L.append("")
    L += ["### Süre", "", "| Varyant | ms / görüntü (iz A, 512×512) | ms / görüntü (iz B) |", "|---|---:|---:|"]
    for v in variants:
        d = oof[oof["variant"] == v]
        ta = d[d["track"] == "A"]["sec"].mean() * 1000
        tb = d[d["track"] == "B"]["sec"].mean() * 1000
        L.append(f"| {v} | {ta:.1f} | {tb:.1f} |")
    b4 = oof[oof["variant"] == "B4"]
    if len(b4):
        tot: dict[str, dict[str, int]] = {}
        for sub, dec in zip(b4["subset"], b4["decisions"]):
            for kk, n in json.loads(dec).items():
                tot.setdefault(sub, {}).setdefault(kk, 0)
                tot[sub][kk] += n
        kinds = ["keep_small", "keep", "keep_fibre", "untangle", "watershed"]
        L += ["", "### B4 karar dağılımı (bileşen sayısı)", "",
              "| Alt küme | küçük: dokunma | kompakt: dokunma | lif: dokunma | lif: kesişim çöz | kompakt: watershed denendi |",
              "|---|---:|---:|---:|---:|---:|"]
        for sub in sorted(tot):
            L.append(f"| {sub} | " + " | ".join(str(tot[sub].get(k, 0)) for k in kinds) + " |")
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=Path("data/raw"))
    ap.add_argument("--folds", type=Path, default=Path("splits/folds.csv"))
    ap.add_argument("--mask", choices=["gt", "unet"], default="gt")
    ap.add_argument("--run", type=Path, default=Path("runs/unet"))
    ap.add_argument("--thr", type=float, default=0.5, help="U-Net olasılık eşiği")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--variants", nargs="+", default=["B0", "B1", "B2", "B3", "B4"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None, help="hızlı deneme: iz başına görüntü sayısı")
    ap.add_argument("--no-mask-tuning", action="store_true", help="eşik/min_area ön seçimini kapat")
    a = ap.parse_args()
    out = a.out or Path("results") / a.mask
    out.mkdir(parents=True, exist_ok=True)

    ar = D.Archive(a.raw)
    folds = D.load_folds(a.folds)
    n_folds = int(folds["fold"].max()) + 1
    ia = D.attach_folds(D.index_crops(ar).rename(columns={"group": "parent"}), folds, "parent")
    ia["track"] = "A"
    ib = D.attach_folds(D.index_count_track(ar).rename(columns={"group": "parent"}), folds, "parent")
    ib["track"] = "B"
    if a.limit:
        ia, ib = ia.groupby("fold").head(a.limit // n_folds + 1), ib.groupby(["subset", "fold"]).head(1)
    items = pd.concat([ia, ib], ignore_index=True)

    base = Params()
    cfgs = [(v, i, p) for v in a.variants for i, p in enumerate(configs(v, base))]
    cfg_table = pd.DataFrame([{"variant": v, "cfg": i, **p.to_dict()} for v, i, p in cfgs])
    cfg_table.to_csv(out / "configs.csv", index=False)
    init = (str(a.raw), a.mask, str(a.run), a.thr)
    mask_sel = None
    if a.mask == "unet" and not a.no_mask_tuning:
        with ProcessPoolExecutor(a.workers, initializer=_init, initargs=init) as ex:
            pre = [r for res in ex.map(_work_mask, [(r.track, r.subset, r.name, r.count_txt) for r in items.itertuples()],
                                       chunksize=4) for r in res]
        pre = pd.DataFrame(pre)
        pre.to_csv(out / "mask_grid.csv", index=False)
        mask_sel = select_mask(pre, items, n_folds)
        mask_sel.to_csv(out / "mask_params.csv", index=False)
        print(mask_sel.to_string(index=False), flush=True)
        ms = mask_sel.set_index(["track", "fold"])
        jobs = [(r.track, r.subset, r.name, r.count_txt, cfgs, ms.loc[(r.track, r.fold), "thr"],
                 ms.loc[(r.track, r.fold), "min_area"]) for r in items.itertuples()]
    else:
        jobs = [(r.track, r.subset, r.name, r.count_txt, cfgs, None, None) for r in items.itertuples()]
    print(f"{len(items)} görüntü × {len(cfgs)} yapılandırma, {a.workers} süreç", flush=True)

    t0 = time.time()
    rows: list[dict] = []
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=init) as ex:
        for i, res in enumerate(ex.map(_work, jobs, chunksize=1)):
            rows.extend(res)
            if (i + 1) % 25 == 0:
                print(f"  {i + 1}/{len(jobs)} ({time.time() - t0:.0f} sn)", flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(out / "all_configs.csv", index=False)

    oof, chosen = select(table, items, n_folds)
    chosen = chosen.merge(cfg_table, on=["variant", "cfg"])
    if mask_sel is not None:
        # Şekiller iz A'yı kullanır: min_area ve eşik sütunları iz A'nın kat değerleridir.
        ma = mask_sel[mask_sel["track"] == "A"].set_index("fold")
        chosen["min_area"] = chosen["fold"].map(ma["min_area"])
        chosen["thr"] = chosen["fold"].map(ma["thr"])
    chosen.to_csv(out / "chosen_params.csv", index=False)
    oof.to_csv(out / "per_image.csv", index=False)
    title = {"gt": "Kusursuz (yer-gerçekliği) maske", "unet": "U-Net maskesi"}[a.mask]
    md = f"## {title}\n\n"
    if mask_sel is not None:
        md += ("### Maske ayarı (kat dışı, B1 ile seçildi; bütün varyantlara aynı uygulanır)\n\n"
               "| İz | Kat | Olasılık eşiği | min_area (piksel) |\n|---|---:|---:|---:|\n"
               + "".join(f"| {r.track} | {r.fold} | {r.thr:.1f} | {r.min_area} |\n" for r in mask_sel.itertuples()) + "\n")
    md += report(oof, a.boot, a.seed)
    (out / "summary.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
