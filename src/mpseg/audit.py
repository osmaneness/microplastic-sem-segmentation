"""Veri denetimi (rapor §6.3): deneyden önce arşivleri doğrular ve bölmeleri üretir.

Çalıştırma:
    python -m mpseg.audit --raw data/raw

Çıktılar:
    splits/folds.csv           mikrograf -> süper grup -> kat
    reports/veri_denetimi.md   bulguların özeti
    reports/denetim_kirpimlar.csv
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from skimage.measure import label
from skimage.transform import resize

from . import data as D


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _small(a: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    a = resize(a.astype(float), shape, anti_aliasing=True)
    a = a - a.mean()
    return a / (a.std() + 1e-9)


def max_ncc(stack: np.ndarray) -> np.ndarray:
    """Her görüntü çifti için, tüm (dairesel) kaymalar üzerinden en büyük normalize
    çapraz korelasyon. Aynı alanın kaymış iki görüntüsü yüksek değer verir."""
    F = np.fft.rfft2(stack)
    n = stack.shape[1] * stack.shape[2]
    out = np.zeros((len(stack), len(stack)))
    for i in range(len(stack)):
        c = np.fft.irfft2(F[i][None] * np.conj(F), s=stack.shape[1:]) / n
        out[i] = c.reshape(len(stack), -1).max(1)
    np.fill_diagonal(out, 0.0)
    return out


def _merge(names: list[str], pairs) -> dict[str, str]:
    """Birleşim-bul: bağlı adları ortak bir süper gruba toplar."""
    parent = {n: n for n in names}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in pairs:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    return {n: find(n) for n in names}


def run(raw: Path, out_root: Path, k: int, seed: int, crop_thr: float, dup_thr: float) -> dict:
    ar = D.Archive(raw)
    info: dict = {}

    # 1) Arşiv bütünlüğü
    info["sha"] = {}
    for name, ref in D.SHA256.items():
        p = raw / name
        got = sha256(p)
        info["sha"][name] = (p.stat().st_size, got, got == ref)

    # 2) Envanter ve eşleşme
    micro = D.index_micrographs(ar)
    crops = D.index_crops(ar)
    full_img = {Path(n).stem for n in ar.names(1, f"{D.FULL}/image/")}
    full_lab = {Path(n).stem for n in ar.names(1, f"{D.FULL}/label/")}
    info["full_pairs"] = (len(full_img), len(full_lab), len(full_img & full_lab))
    info["subset_counts"] = micro["subset"].value_counts().sort_index().to_dict()
    info["full_equals_subsets"] = full_img == set(micro["name"])

    # 3) Kırpımlar: örnek etiketi, sayım dosyası, bağlı bileşen karşılaştırması
    rows, stack = [], []
    for name in crops["name"]:
        img, inst = D.load_crop(ar, name)
        stack.append(_small(img, (128, 128)))
        n_inst = int(inst.max())
        n_cc = int(label(inst > 0, connectivity=2).max())
        multi = sum(int(label(inst == i, connectivity=2).max() > 1) for i in range(1, n_inst + 1))
        rows.append({"name": name, "n_inst": n_inst, "n_cc": n_cc, "n_multipart": multi,
                     "fg_frac": float((inst > 0).mean())})
    crops = crops.merge(pd.DataFrame(rows), on="name")
    info["crops"] = crops

    # 4) Yazarların bölmesinde aynı mikrograf birden çok bölümde mi?
    asplit = D.authors_split(ar)
    by_parent: dict[str, set] = {}
    for nm, sp in asplit.items():
        by_parent.setdefault(D.crop_group(nm), set()).add(sp)
    info["authors_leak"] = (len(by_parent), sum(len(v) > 1 for v in by_parent.values()))

    # 5) Örtüşen alanlar. Lif mikrografları bir tarama mozaiğinin komşu kareleridir.
    M = max_ncc(np.stack(stack))
    g = crops["group"].to_numpy()
    ii, jj = np.where(np.triu(M, 1) > crop_thr)
    pairs = [(g[a], g[b]) for a, b in zip(ii, jj) if g[a] != g[b]]
    fibre_parents = sorted(set(g))
    super_of = _merge(fibre_parents, pairs)
    info["crop_overlap_pairs"] = len(pairs)

    # Diğer alt kümeler: yalnızca neredeyse birebir kopyalar birleştirilir; düz arka
    # planlı görüntülerde orta düzey korelasyon örtüşme anlamına gelmez.
    dup_pairs = []
    for s in D.ALL_SUBSETS:
        part = micro[micro["subset"] == s]
        st = np.stack([
            _small(D.to_gray(ar.read(1, f"{D.SUBSET}/{s}/image/{n}.png")), (96, 128))
            for n in part["name"]
        ])
        Ms = max_ncc(st)
        nm = part["name"].to_numpy()
        for a, b in zip(*np.where(np.triu(Ms, 1) > dup_thr)):
            dup_pairs.append((nm[a], nm[b], float(Ms[a, b])))
    info["dup_pairs"] = dup_pairs
    super_other = _merge(list(micro["name"]), [(a, b) for a, b, _ in dup_pairs])

    # 6) Birim tablosu: 237 mikrograf + yalnızca kırpımı bulunan ebeveynler
    units = micro.copy()
    extra = [p for p in fibre_parents if p not in set(micro["name"])]
    units = pd.concat(
        [units, pd.DataFrame({"name": extra, "subset": "fibre_1", "group": extra})],
        ignore_index=True,
    )
    units["in_semantic_set"] = units["name"].isin(full_img)
    units["group"] = [super_of.get(n, super_other.get(n, n)) for n in units["name"]]
    folds = D.make_folds(units, k=k, seed=seed)
    info["folds"] = folds
    info["crop_only_parents"] = extra

    (out_root / "splits").mkdir(parents=True, exist_ok=True)
    (out_root / "reports").mkdir(parents=True, exist_ok=True)
    folds.to_csv(out_root / "splits" / "folds.csv", index=False)
    crops_f = D.attach_folds(crops.rename(columns={"group": "parent"}), folds, "parent")
    crops_f.to_csv(out_root / "reports" / "denetim_kirpimlar.csv", index=False)
    info["crops_f"] = crops_f
    (out_root / "reports" / "veri_denetimi.md").write_text(
        render(info, k, crop_thr, dup_thr), encoding="utf-8"
    )
    return info


def render(info: dict, k: int, crop_thr: float, dup_thr: float) -> str:
    c = info["crops"]
    cf = info["crops_f"]
    f = info["folds"]
    L = ["# Veri denetimi — Microplastics_SEM v3", ""]
    L += ["## 1. Arşiv bütünlüğü", "", "| Arşiv | Boyut (bayt) | SHA256 | Mendeley ile aynı |", "|---|---:|---|---|"]
    for n, (size, h, ok) in info["sha"].items():
        L.append(f"| {n} | {size} | `{h[:16]}…` | {'evet' if ok else 'HAYIR'} |")
    a, b, both = info["full_pairs"]
    L += ["", "## 2. Envanter", "",
          f"- Semantik küme: {a} görüntü, {b} etiket, {both} eşleşen çift.",
          f"- Alt kümeler: {info['subset_counts']} (toplam {sum(info['subset_counts'].values())}).",
          f"- Tam küme = alt kümelerin birleşimi: {'evet' if info['full_equals_subsets'] else 'hayır'}.",
          "- Görüntü biçimi tutarsız: aynı klasörde gri ve RGBA PNG, etiketlerde bool ve 0–255 "
          "karışık; boyutlar 900×1280, 898×1280, 899×1279 ve 1800×2560 (fragment_1)."]
    n_ok = int((c["n_inst"] == c["count_txt"]).sum())
    cc_ok = int((c["n_cc"] == c["count_txt"]).sum())
    cc_err = c["n_cc"] - c["n_inst"]
    L += ["", "## 3. Örnek (instance) etiketleri", "",
          f"- Örnek maskesi **yalnızca** `fibre_1crop` alt kümesinde var: {len(c)} kırpım (512×512), "
          f"{c['group'].nunique()} mikrograftan. Boncuk ve fragman için örnek maskesi yok; "
          "yalnızca görüntü başına sayım dosyası var (`fibre_2` için o da yok).",
          f"- Toplam {int(c['n_inst'].sum())} lif örneği; görüntü başına ortanca {int(c['n_inst'].median())}, "
          f"en çok {int(c['n_inst'].max())}.",
          f"- Renk etiketinden çıkan örnek sayısı sayım dosyasıyla {n_ok}/{len(c)} kırpımda aynı.",
          f"- {int(c['n_multipart'].sum())} örnek ({c['n_multipart'].sum() / c['n_inst'].sum():.0%}) birden çok "
          "kopuk parçadan oluşuyor: altta kalan lif kesişimde bölünüyor ama tek lif sayılıyor.",
          f"- Yer-gerçekliği maskesinde düz bağlı bileşen sayımı yalnızca {cc_ok}/{len(c)} kırpımda doğru; "
          f"MAE {cc_err.abs().mean():.2f}, yanlılık {cc_err.mean():+.2f}. "
          "**Baskın hata kesişen liflerin tek nesneye birleşmesidir**; kusursuz bir semantik maske "
          "bile sayımı çözmez."]
    n_par, n_leak = info["authors_leak"]
    sizes = cf.groupby("group").size().sort_values(ascending=False)
    L += ["", "## 4. Sızıntı riskleri", "",
          f"- Yazarların train/val/test bölmesinde {n_par} mikrograftan {n_leak} tanesinin kırpımları "
          "birden çok bölüme dağılmış. Bu bölme kullanılmayacak.",
          f"- Lif mikrografları bir tarama mozaiğinin örtüşen kareleri: farklı mikrograflardan gelen "
          f"{info['crop_overlap_pairs']} kırpım çifti kaymaya dayanıklı çapraz korelasyonda {crop_thr} "
          "eşiğini aşıyor. Yalnızca mikrograf adına göre gruplamak yetmez.",
          f"- Örtüşen mikrograflar birleştirilince {c['group'].nunique()} mikrograf "
          f"**{cf['group'].nunique()} süper gruba** iniyor (en büyüğü {int(sizes.iloc[0])} kırpım). "
          "Eşik düşürülürse gruplar daha da birleşir; zayıf örtüşmeler kalmış olabilir.",
          f"- Diğer alt kümelerde neredeyse birebir kopya çiftleri (korelasyon > {dup_thr}): "
          + (", ".join(f"{a} ≈ {b}" for a, b, _ in info["dup_pairs"]) or "yok") + ".",
          f"- Kırpımı olup 237'lik semantik kümede bulunmayan ebeveynler: {', '.join(info['crop_only_parents'])}."]
    L += ["", f"## 5. {k} katlı grup bölmesi", "", "| Kat | " + " | ".join(D.ALL_SUBSETS) + " | lif kırpımı |",
          "|---|" + "---:|" * (len(D.ALL_SUBSETS) + 1)]
    for fold in range(k):
        part = f[f["fold"] == fold]
        cells = [str(int((part["subset"] == s).sum())) for s in D.ALL_SUBSETS]
        L.append(f"| {fold} | " + " | ".join(cells) + f" | {int((cf['fold'] == fold).sum())} |")
    L += ["", "## 6. Rapordaki plana etkisi", "",
          "- Örnek-F1 yalnızca lif kırpımlarında ölçülebilir (iz A). Boncuk ve fragmanda yalnızca "
          "sayım hatası ölçülebilir (iz B).",
          "- Watershed kesişen lifleri ayıramaz; lifler için iskelet grafı üzerinden kesişim çözme "
          "işlemi eklendi. Rapordaki “kontrollü ayırma” fragman/boncuk kümeleri için geçerli kalıyor.",
          "- Bağımsız grup sayısı az olduğu için güven aralıkları süper grup düzeyinde yeniden "
          "örneklemeyle hesaplanır ve geniş çıkması beklenir.", ""]
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=Path("data/raw"))
    ap.add_argument("--out", type=Path, default=Path("."))
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--crop-thr", type=float, default=0.6, help="örtüşme sayılacak en düşük korelasyon")
    ap.add_argument("--dup-thr", type=float, default=0.95, help="birebir kopya eşiği")
    a = ap.parse_args()
    info = run(a.raw, a.out, a.folds, a.seed, a.crop_thr, a.dup_thr)
    print((a.out / "reports" / "veri_denetimi.md").read_text(encoding="utf-8"))
    bad = [n for n, (_, _, ok) in info["sha"].items() if not ok]
    if bad:
        raise SystemExit(f"SHA256 uyuşmuyor: {bad}")


if __name__ == "__main__":
    main()
