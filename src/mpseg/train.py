"""Grup katlı U-Net eğitimi ve kat dışı (out-of-fold) tahmin üretimi.

Çalıştırma (önce `python -m mpseg.audit`):
    python -m mpseg.train --run runs/unet

Her k katı için: test = kat k, doğrulama = kat (k+1) mod K, eğitim = kalanlar.
Model yalnızca eğitim katlarını görür; erken durdurma doğrulama katına bakar.
Eğitim sonunda her görüntünün tahmini, o görüntüyü hiç görmemiş modelden alınır:

    <run>/pred_crops.npz   lif kırpımları (iz A): ad -> olasılık*255 (uint8)
    <run>/pred_micro.npz   mikrograflar (iz B): "<alt küme>/<ad>" -> olasılık*255
    <run>/semantic.csv                   test katı Dice / IoU
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from . import data as D
from .metrics import dice, iou
from .unet import UNet, predict_prob

MAX_SIDE = 1280  # fragment_1 (1800x2560) bu ölçeğe indirilir


def load_all(ar: D.Archive, folds: pd.DataFrame) -> list[dict]:
    items = []
    for r in folds[folds["in_semantic_set"]].itertuples():
        img, msk = D.load_micrograph(ar, r.subset, r.name, MAX_SIDE)
        fg = np.argwhere(msk)[:: max(1, int(msk.sum()) // 2000)]  # seyreltilmiş ön plan konumları
        items.append({"name": r.name, "subset": r.subset, "fold": int(r.fold), "img": img, "msk": msk, "fg": fg,
                      "zoomed": False})
    return items


def load_crops(ar: D.Archive, crops: pd.DataFrame) -> list[dict]:
    """Lif kırpımları eğitim öğesi olarak (--with-crops). Kat, kırpımın süper grubunun
    katıdır; test ve doğrulama katındaki kırpımlar eğitime girmez."""
    items = []
    for r in crops.itertuples():
        img, inst = D.load_crop(ar, r.name)
        msk = inst > 0
        fg = np.argwhere(msk)[:: max(1, int(msk.sum()) // 2000)]
        items.append({"name": r.name, "subset": "fibre_1crop", "fold": int(r.fold), "img": img, "msk": msk,
                      "fg": fg, "zoomed": True})
    return items


def sample_batch(items: list[dict], rng: np.random.Generator, bs: int, size: int, device: str = "cpu"):
    """Rastgele yamalar + artırma. Kırpımlar mikrografın 2 katı ölçekte olduğu için
    yamaların yarısı 2x büyütülerek örneklenir (ölçek artırması)."""
    xs, ys = [], []
    for _ in range(bs):
        it = items[rng.integers(len(items))]
        # Kırpımlar zaten 2x ölçekte: yeniden büyütülmez.
        s = size // 2 if (rng.random() < 0.5 and not it["zoomed"]) else size
        h, w = it["img"].shape
        if rng.random() < 0.5 and it["fg"].size:
            # Yamaların yarısı bir ön plan pikseli etrafından: seyrek nesneli
            # görüntülerde (tek boncuk) boş yamaların baskın olmasını önler.
            cy, cx = it["fg"][rng.integers(len(it["fg"]))]
            y0 = int(np.clip(cy - rng.integers(s), 0, h - s))
            x0 = int(np.clip(cx - rng.integers(s), 0, w - s))
        else:
            y0, x0 = rng.integers(0, h - s + 1), rng.integers(0, w - s + 1)
        x = it["img"][y0 : y0 + s, x0 : x0 + s]
        y = it["msk"][y0 : y0 + s, x0 : x0 + s]
        k = int(rng.integers(4))
        x, y = np.rot90(x, k), np.rot90(y, k)
        if rng.random() < 0.5:
            x, y = x[:, ::-1], y[:, ::-1]
        xs.append((np.ascontiguousarray(x), s))
        ys.append(np.ascontiguousarray(y))
    # Büyütme ve fotometrik artırma hedef cihazda yapılır (işlemci darboğaz olmasın).
    X = torch.zeros(bs, 1, size, size, device=device)
    Y = torch.zeros(bs, 1, size, size, device=device)
    for i, ((x, s), y) in enumerate(zip(xs, ys)):
        tx = torch.from_numpy(x).to(device).float().div(255.0)[None, None]
        ty = torch.from_numpy(y).to(device).float()[None, None]
        if s != size:
            tx = F.interpolate(tx, size=(size, size), mode="bilinear", align_corners=False)
            ty = F.interpolate(ty, size=(size, size), mode="nearest")
        # parlaklık / kontrast / gama / gürültü
        g = float(np.exp(rng.uniform(-0.35, 0.35)))
        a, b = float(rng.uniform(0.75, 1.3)), float(rng.uniform(-0.1, 0.1))
        tx = (tx.clamp(0, 1) ** g * a + b + torch.randn_like(tx) * float(rng.uniform(0, 0.03))).clamp(0, 1)
        X[i], Y[i] = tx[0], ty[0]
    return X, Y


def loss_fn(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, target)
    p = torch.sigmoid(logits)
    # Dice yığın düzeyinde: boş yamalar tek başına büyük kayıp üretmez.
    d = 1 - (2 * (p * target).sum() + 1) / (p.sum() + target.sum() + 1)
    return bce + d


def evaluate(model: UNet, items: list[dict], device: str) -> float:
    model.eval()
    return float(np.mean([dice(predict_prob(model, it["img"], device).numpy() > 0.5, it["msk"]) for it in items]))


def train_fold(items: list[dict], k: int, n_folds: int, out: Path, a, extra: list[dict] = ()) -> UNet:
    torch.manual_seed(a.seed + k)
    rng = np.random.default_rng(a.seed + k)
    val_fold = (k + 1) % n_folds
    tr = [it for it in [*items, *extra] if it["fold"] not in (k, val_fold)]
    va = [it for it in [*items, *extra] if it["fold"] == val_fold]
    model = UNet(a.base).to(a.device)
    if (out / "log.csv").exists() and (out / "model.pt").exists():
        # Bu kat daha önce bitmiş: yeniden eğitme, yalnızca tahmin üret.
        print(f"kat {k}: kayıtlı model kullanılıyor", flush=True)
        model.load_state_dict(torch.load(out / "model.pt", map_location=a.device))
        return model.eval()
    opt =torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * a.iters)
    scaler = torch.amp.GradScaler(enabled=a.device.startswith("cuda"))
    out.mkdir(parents=True, exist_ok=True)
    best, bad, log, start = -1.0, 0, [], 0
    ckpt = out / "ckpt.pt"
    if ckpt.exists():
        # Yarıda kesilmiş eğitim: son tamamlanan epoch'tan devam et.
        st = torch.load(ckpt, map_location=a.device, weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        scaler.load_state_dict(st["scaler"])
        rng.bit_generator.state = st["rng"]
        torch.set_rng_state(st["torch_rng"].cpu())
        best, bad, log, start = st["best"], st["bad"], st["log"], st["epoch"] + 1
        print(f"kat {k}: epoch {start}'ten devam ediliyor", flush=True)
    for ep in range(start, a.epochs):
        model.train()
        t0, tot = time.time(), 0.0
        for _ in range(a.iters):
            X, Y = sample_batch(tr, rng, a.batch, a.patch, a.device)
            with torch.autocast(device_type=a.device.split(":")[0], enabled=a.device.startswith("cuda")):
                loss = loss_fn(model(X).float(), Y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item()
        vd = evaluate(model, va, a.device)
        log.append({"epoch": ep, "loss": tot / a.iters, "val_dice": vd, "sec": time.time() - t0})
        print(f"kat {k} epoch {ep:3d} kayıp {tot / a.iters:.4f} doğrulama Dice {vd:.4f} ({time.time() - t0:.0f} sn)", flush=True)
        if vd > best:
            best, bad = vd, 0
            torch.save(model.state_dict(), out / "model.pt")
        else:
            bad += 1
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "rng": rng.bit_generator.state,
                    "torch_rng": torch.get_rng_state(), "best": best, "bad": bad, "log": log,
                    "epoch": ep}, ckpt)
        if bad >= a.patience:
            break
    pd.DataFrame(log).to_csv(out / "log.csv", index=False)
    ckpt.unlink(missing_ok=True)
    model.load_state_dict(torch.load(out / "model.pt", map_location=a.device))
    return model.eval()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=Path("data/raw"))
    ap.add_argument("--folds", type=Path, default=Path("splits/folds.csv"))
    ap.add_argument("--run", type=Path, default=Path("runs/unet"))
    ap.add_argument("--base", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--iters", type=int, default=100, help="epoch başına adım")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--patch", type=int, default=384)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--only-fold", type=int, default=None)
    ap.add_argument("--with-crops", action="store_true",
                    help="lif kırpımlarını da eğitime kat (test/doğrulama katındakiler hariç)")
    a = ap.parse_args()

    ar = D.Archive(a.raw)
    folds = D.load_folds(a.folds)
    n_folds = int(folds["fold"].max()) + 1
    items = load_all(ar, folds)
    crops = D.attach_folds(D.index_crops(ar).rename(columns={"group": "parent"}), folds, "parent")
    extra = load_crops(ar, crops) if a.with_crops else []
    torch.backends.cudnn.benchmark = True
    a.run.mkdir(parents=True, exist_ok=True)
    (a.run / "config.json").write_text(json.dumps({k: str(v) for k, v in vars(a).items()}, indent=2))
    print(f"{len(items)} mikrograf, {len(crops)} kırpım (eğitimde: {len(extra)}), {n_folds} kat, cihaz {a.device}", flush=True)

    rows, pred_micro, pred_crops = [], {}, {}
    for k in range(n_folds):
        if a.only_fold is not None and k != a.only_fold:
            continue
        model = train_fold(items, k, n_folds, a.run / f"fold{k}", a, extra)
        for it in (i for i in items if i["fold"] == k):
            prob = predict_prob(model, it["img"], a.device).numpy()
            pred_micro[f"{it['subset']}/{it['name']}"] = (prob * 255).round().astype(np.uint8)
            rows.append({"name": it["name"], "subset": it["subset"], "fold": k,
                         "dice": dice(prob > 0.5, it["msk"]), "iou": iou(prob > 0.5, it["msk"])})
        for r in crops[crops["fold"] == k].itertuples():
            img, inst = D.load_crop(ar, r.name)
            prob = predict_prob(model, img, a.device).numpy()
            pred_crops[r.name] = (prob * 255).round().astype(np.uint8)
            rows.append({"name": r.name, "subset": "fibre_1crop", "fold": k,
                         "dice": dice(prob > 0.5, inst > 0), "iou": iou(prob > 0.5, inst > 0)})
        df = pd.DataFrame(rows)
        df.to_csv(a.run / "semantic.csv", index=False)
        # Tek dosya: Windows'ta uzun yol sorununa karşı tahminler klasöre değil arşive yazılır.
        np.savez_compressed(a.run / "pred_micro.npz", **pred_micro)
        np.savez_compressed(a.run / "pred_crops.npz", **pred_crops)
        print(df[df["fold"] == k].groupby("subset")[["dice", "iou"]].mean().round(4), flush=True)
    print(pd.DataFrame(rows).groupby("subset")[["dice", "iou"]].agg(["mean", "std"]).round(4))


if __name__ == "__main__":
    main()
