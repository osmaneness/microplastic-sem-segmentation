"""Semantik maskeden örnek (instance) etiketleri çıkaran son işlem varyantları.

    B0  Otsu eşikleme + bağlı bileşen                (görüntüden, ağ yok)
    B1  maske + bağlı bileşen                        (referans)
    B2  B1 + her bileşene sabit marker-controlled watershed
    B3  B1 + her bileşene sabit iskelet işlemleri    (kesişim çözme + uç köprüleme)
    B4  B1 + bileşen başına koşullu seçim            (önerilen)

B1-B4 aynı maskeyi alır; yalnızca son işlem değişir (rapor §9.1).

Üç temel işlem:
  * watershed_split  : temas eden kompakt parçacıkları mesafe tepelerinden ayırır.
  * untangle         : kesişen lifleri iskelet grafı üzerinden ayırır. Kavşakta
                       karşılıklı en "düz" devam eden dallar aynı life bağlanır;
                       altta kalan lifin iki parçası aynı etiketi alır.
  * bridge_endpoints : arka planla kopmuş lif uçlarını, yön uyumu varsa birleştirir.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.draw import disk, line
from skimage.filters import gaussian, threshold_otsu
from skimage.measure import regionprops
from skimage.morphology import h_maxima, skeletonize
from skimage.segmentation import watershed

from .features import _NB8, component_features, label_mask

VARIANTS = ("B0", "B1", "B2", "B3", "B4")


@dataclass(frozen=True)
class Params:
    # ortak
    min_area: int = 30  # bundan küçük bileşenler gürültü sayılır (tüm varyantlarda aynı)
    # B0
    otsu_bright: bool = True  # parçacık arka plandan parlak mı
    otsu_sigma: float = 1.0
    # watershed
    h: float = 3.0  # h-maxima derinliği (piksel)
    # kesişim çözme
    junction_scale: float = 1.2  # kavşak bölgesi yarıçapı = ölçek * yerel yarı genişlik
    max_turn: float = 40.0  # iki dalın aynı lif sayılması için en büyük sapma (derece)
    dir_len: int = 20  # yön kestirimi için dal boyunca gidilen piksel
    spur_len: int = 10  # bundan kısa, eşleşmemiş dallar iskelet çapağı sayılır
    # uç köprüleme
    max_gap: float = 12.0  # köprülenecek en büyük boşluk (piksel); 0 = kapalı
    max_angle: float = 30.0  # uç yönü ile bağlantı doğrusu arası en büyük açı
    # koşullu karar (B4)
    small_area: int = 120  # bundan küçük bileşenlere dokunma
    elong_thr: float = 4.0  # dal başına uzanım (seg_elong); üstü "lif benzeri"
    solidity_thr: float = 0.95  # kompakt bileşen bunun altındaysa watershed denenir
    part_solidity: float = 0.85  # bölme ancak her parça bu kadar dışbükeyse kabul edilir

    def updated(self, **kw) -> "Params":
        return replace(self, **kw)

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------- B0


def otsu_mask(image: np.ndarray, p: Params) -> np.ndarray:
    img = image.astype(np.float32)
    if p.otsu_sigma > 0:
        img = gaussian(img, p.otsu_sigma, preserve_range=True)
    if np.ptp(img) == 0:
        return np.zeros(img.shape, dtype=bool)
    t = threshold_otsu(img)
    return img > t if p.otsu_bright else img < t


# --------------------------------------------------------------------------- B2


def watershed_split(mask: np.ndarray, h: float) -> np.ndarray:
    """Maskedeki her bileşeni mesafe dönüşümü tepelerinden böler."""
    mask = mask.astype(bool)
    if not mask.any():
        return np.zeros(mask.shape, dtype=np.int32)
    dist = ndi.distance_transform_edt(mask)
    markers, n = ndi.label((h_maxima(dist, h) > 0) & mask, structure=_NB8)
    out = watershed(-dist, markers, mask=mask).astype(np.int32)
    # Yarı genişliği h'den küçük bileşenlerde h-maxima tepe üretmez; bunlar
    # kaybolmasın diye tek parça olarak korunur.
    rest, k = ndi.label(mask & (out == 0), structure=_NB8)
    if k:
        out[rest > 0] = rest[rest > 0] + n
    return out


# ------------------------------------------------------------------ iskelet grafı


def _order_path(coords: np.ndarray) -> np.ndarray:
    """Tek piksel kalınlığında bir dalın piksellerini uçtan uca sıralar."""
    if len(coords) <= 2:
        return coords
    pts = {(int(y), int(x)): i for i, (y, x) in enumerate(coords)}

    def neighbours(pt):
        y, x = pt
        return [
            (y + dy, x + dx)
            for dy in (-1, 0, 1)
            for dx in (-1, 0, 1)
            if (dy or dx) and (y + dy, x + dx) in pts
        ]

    start = next((pt for pt in pts if len(neighbours(pt)) <= 1), next(iter(pts)))
    order, seen, cur = [start], {start}, start
    while True:
        nxt = [q for q in neighbours(cur) if q not in seen]
        if not nxt:
            break
        # 4-komşuyu çapraza tercih et: merdiven basamaklarında geri dönmeyi önler
        nxt.sort(key=lambda q: abs(q[0] - cur[0]) + abs(q[1] - cur[1]))
        cur = nxt[0]
        order.append(cur)
        seen.add(cur)
    return np.array(order, dtype=np.int64)


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.hypot(*v)
    return v / n if n > 0 else np.zeros(2)


class _UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, a: int) -> int:
        while self.parent[a] != a:
            self.parent[a] = self.parent[self.parent[a]]
            a = self.parent[a]
        return a

    def union(self, a: int, b: int) -> None:
        self.parent[self.find(a)] = self.find(b)


def untangle(comp: np.ndarray, p: Params) -> np.ndarray:
    """Tek bir bağlı bileşeni (kesişen lif ağı) liflere ayırır.

    Dönüş: bileşenle aynı boyutta yerel etiketler (1..K). Kavşak yoksa veya
    ayrıştırma tek lif veriyorsa tüm bileşen 1 olarak döner.
    """
    comp = comp.astype(bool)
    out = comp.astype(np.int32)
    skel = skeletonize(comp)
    nb = ndi.convolve(skel.astype(np.uint8), _NB8, mode="constant") - 1
    jy, jx = np.nonzero(skel & (nb >= 3))
    if jy.size == 0:
        return out

    # 1) Kavşak bölgeleri: kalın liflerde bir X kesişimi iskelette kısa bir köprüyle
    #    bağlı iki kavşak verir. Yerel genişlikte disk basmak bunları tek bölge yapar
    #    ve kavşak yakınındaki bozuk iskelet yönlerini de dışarıda bırakır.
    dist = ndi.distance_transform_edt(comp)
    zone = np.zeros(comp.shape, dtype=bool)
    for y, x in zip(jy, jx):
        rr, cc = disk((y, x), max(2.0, p.junction_scale * dist[y, x]) + 0.5, shape=comp.shape)
        zone[rr, cc] = True
    zlab, _ = ndi.label(zone, structure=_NB8)
    zdil = ndi.grey_dilation(zlab, size=3)

    # 2) Dallar: iskeletin kavşak bölgesi dışında kalan parçaları.
    blab, n_br = ndi.label(skel & ~zone, structure=_NB8)
    if n_br < 2:
        return out
    paths, ends = [], []  # ends: (dal, bölge, uç pikseli, dışa doğru yön)
    for b, sl in enumerate(ndi.find_objects(blab)):
        ys, xs = np.nonzero(blab[sl] == b + 1)
        path = _order_path(np.column_stack([ys + sl[0].start, xs + sl[1].start]))
        paths.append(path)
        k = min(p.dir_len, len(path) - 1)
        for end, inner in ((0, k), (len(path) - 1, len(path) - 1 - k)):
            z = int(zdil[tuple(path[end])])
            if z:
                ends.append((b, z, path[end], _unit((path[inner] - path[end]).astype(float))))
            if len(path) == 1:
                break

    # 3) Her bölgede dal uçlarını en düz devam edecek şekilde açgözlü eşleştir.
    cand = []
    for i in range(len(ends)):
        for j in range(i + 1, len(ends)):
            bi, zi, pi, di = ends[i]
            bj, zj, pj, dj = ends[j]
            if zi != zj or bi == bj:
                continue
            turn = np.degrees(np.arccos(np.clip(-float(di @ dj), -1.0, 1.0)))
            if turn <= p.max_turn:
                cand.append((turn, i, j))
    cand.sort()
    uf, used, links = _UnionFind(n_br), set(), []
    for _turn, i, j in cand:
        if i in used or j in used:
            continue
        used.update((i, j))
        uf.union(ends[i][0], ends[j][0])
        links.append((ends[i][0], ends[i][2], ends[j][2]))

    # 4) Tohumlar: her zincir bir lif. Eşleşmemiş kısa dallar çapaktır, tohum olmaz.
    paired = {ends[i][0] for i in used}
    chain_len: dict[int, int] = {}
    for b in range(n_br):
        chain_len[uf.find(b)] = chain_len.get(uf.find(b), 0) + len(paths[b])
    keep = {r for r, n in chain_len.items() if n >= p.spur_len}
    keep |= {uf.find(b) for b in paired}
    if len(keep) < 2:
        return out
    ids = {r: k + 1 for k, r in enumerate(sorted(keep))}
    seed = np.zeros(comp.shape, dtype=np.int32)
    for b in range(n_br):
        r = uf.find(b)
        if r in ids:
            seed[paths[b][:, 0], paths[b][:, 1]] = ids[r]
    # Kavşak içinden geçen lifler: iki ucu doğruyla bağla (en düz olan üstte kalır).
    for b, a, c in links:
        rr, cc = line(int(a[0]), int(a[1]), int(c[0]), int(c[1]))
        free = seed[rr, cc] == 0
        seed[rr[free], cc[free]] = ids[uf.find(b)]

    # 5) Her maske pikseli en yakın tohumun etiketini alır.
    iy, ix = ndi.distance_transform_edt(seed == 0, return_distances=False, return_indices=True)
    out = seed[iy, ix]
    out[~comp] = 0
    return out


def _endpoint_dirs(skel: np.ndarray, endpoints: np.ndarray, steps: int):
    """Her iskelet ucu için (konum, dışa doğru yön, geri gidilen piksel)."""
    res = []
    h, w = skel.shape
    for y, x in zip(*np.nonzero(endpoints)):
        prev, cur = None, (int(y), int(x))
        for _ in range(steps):
            cy, cx = cur
            nxt = [
                (cy + dy, cx + dx)
                for dy in (-1, 0, 1)
                for dx in (-1, 0, 1)
                if (dy or dx)
                and 0 <= cy + dy < h
                and 0 <= cx + dx < w
                and skel[cy + dy, cx + dx]
                and (cy + dy, cx + dx) != prev
            ]
            if len(nxt) != 1:  # kavşak ya da dal sonu
                break
            prev, cur = cur, nxt[0]
        d = _unit(np.array([y - cur[0], x - cur[1]], dtype=float))
        if d.any():
            res.append((np.array([y, x]), d, cur))
    return res


def bridge_endpoints(
    labels: np.ndarray, p: Params, eligible: set[int] | None = None
) -> tuple[np.ndarray, int]:
    """Farklı bileşenlere ait, birbirine bakan yakın lif uçlarını birleştirir.

    eligible verilirse yalnızca bu etiketlerdeki uçlar aday olur (B4 için).
    Dönüş: (yeni etiketler, yapılan köprü sayısı).
    """
    if p.max_gap <= 0 or labels.max() < 2:
        return labels, 0
    mask = labels > 0
    skel = skeletonize(mask)
    nb = ndi.convolve(skel.astype(np.uint8), _NB8, mode="constant") - 1
    eps = _endpoint_dirs(skel, skel & (nb == 1), max(4, p.dir_len // 2))
    if eligible is not None:
        eps = [e for e in eps if int(labels[tuple(e[0])]) in eligible]
    # Görüntü kenarındaki uçlar gerçek lif ucu değildir.
    hh, ww = labels.shape
    eps = [e for e in eps if 2 <= e[0][0] < hh - 2 and 2 <= e[0][1] < ww - 2]
    if len(eps) < 2:
        return labels, 0

    pts = np.array([e[0] for e in eps], dtype=float)
    cos_ok = np.cos(np.radians(p.max_angle))
    cand = []
    for i, j in cKDTree(pts).query_pairs(p.max_gap):
        li, lj = int(labels[tuple(eps[i][0])]), int(labels[tuple(eps[j][0])])
        if li == lj:
            continue
        v = _unit(pts[j] - pts[i])
        if eps[i][1] @ v >= cos_ok and eps[j][1] @ -v >= cos_ok:
            cand.append((float(np.hypot(*(pts[j] - pts[i]))), i, j))
    if not cand:
        return labels, 0

    dist = ndi.distance_transform_edt(mask)
    out = labels.copy()
    n = int(labels.max())
    uf, used, n_bridges = _UnionFind(n + 1), set(), 0
    for _d, i, j in sorted(cand):
        if i in used or j in used:
            continue
        used.update((i, j))
        li, lj = int(labels[tuple(eps[i][0])]), int(labels[tuple(eps[j][0])])
        r = max(1.0, min(dist[eps[i][2]], dist[eps[j][2]]))
        rr, cc = line(*eps[i][0], *eps[j][0])
        for y, x in zip(rr, cc):
            dy, dx = disk((y, x), r, shape=labels.shape)
            free = out[dy, dx] == 0
            out[dy[free], dx[free]] = li
        uf.union(li, lj)
        n_bridges += 1
    lut = np.array([uf.find(k) for k in range(n + 1)])
    return _relabel(lut[out]), n_bridges


def _relabel(labels: np.ndarray) -> np.ndarray:
    """Etiketleri 1..K olarak sıkıştırır (çok parçalı örnekler korunur)."""
    present = np.bincount(labels.ravel()) > 0
    present[0] = False
    lut = np.cumsum(present) * present
    return lut[labels].astype(np.int32)


def _apply_per_component(labels: np.ndarray, ids, fn) -> np.ndarray:
    """Seçili bileşenlere fn uygular; bölünen parçalara yeni etiketler verir."""
    out = labels.copy()
    nxt = int(labels.max()) + 1
    for r in regionprops(labels):
        if r.label not in ids:
            continue
        sl = tuple(slice(max(s.start - 1, 0), s.stop + 1) for s in r.slice)
        comp = labels[sl] == r.label
        local = fn(comp)
        k = int(local.max())
        if k <= 1:
            continue
        view = out[sl]
        for i in range(2, k + 1):
            view[local == i] = nxt
            nxt += 1
    return out


# --------------------------------------------------------------------------- B3


def skeleton_fixed(mask: np.ndarray, p: Params) -> tuple[np.ndarray, dict]:
    """Koşulsuz iskelet işlemleri: kavşağı olan her bileşen çözülür, her uç köprülenebilir."""
    lab = label_mask(mask, p.min_area)
    n0 = int(lab.max())
    lab = _apply_per_component(lab, set(range(1, n0 + 1)), lambda c: untangle(c, p))
    lab, nb = bridge_endpoints(lab, p)
    return _relabel(lab), {"n_components": n0, "n_bridges": nb}


# --------------------------------------------------------------------------- B4


def decide(feats, p: Params) -> dict[int, str]:
    """Bileşen başına karar: keep_small / keep_fibre / untangle / watershed / keep.

    Kurallar (rapor §8.2):
      küçük ve kararsız            -> dokunma
      lif benzeri, kavşak yok      -> dokunma (ayırmayı atla), köprülemeye aday
      lif benzeri, kavşak var      -> iskelet grafıyla kesişim çöz
      kompakt ve girintili         -> marker-controlled watershed dene
      diğer                        -> dokunma
    """
    out = {}
    for lab, f in feats.iterrows():
        if f["area"] < p.small_area:
            out[int(lab)] = "keep_small"
        elif f["seg_elong"] >= p.elong_thr:
            out[int(lab)] = "untangle" if f["n_junc"] >= 1 else "keep_fibre"
        elif f["solidity"] < p.solidity_thr:
            out[int(lab)] = "watershed"
        else:
            out[int(lab)] = "keep"
    return out


def guarded_watershed(comp: np.ndarray, p: Params) -> np.ndarray:
    """Watershed'i yalnızca sonuç anlamlıysa kabul eder.

    Temas eden iki kompakt parçacık bölününce her parça dışbükeye yakın olur.
    Dallı budaklı tek bir fragman bölününce parçalar yine girintili kalır; bu
    durumda bölme reddedilir ve bileşen olduğu gibi bırakılır.
    """
    parts = watershed_split(comp, p.h)
    if parts.max() <= 1:
        return comp.astype(np.int32)
    for r in regionprops(parts):
        if r.area < p.min_area or r.solidity < p.part_solidity:
            return comp.astype(np.int32)
    return parts


def conditional(mask: np.ndarray, p: Params) -> tuple[np.ndarray, dict]:
    lab = label_mask(mask, p.min_area)
    n0 = int(lab.max())
    if n0 == 0:
        return lab, {"n_components": 0, "decisions": {}, "n_bridges": 0}
    decisions = decide(component_features(lab), p)
    by = lambda kind: {k for k, v in decisions.items() if v == kind}  # noqa: E731

    fibre_px = np.isin(lab, list(by("untangle") | by("keep_fibre")))
    lab = _apply_per_component(lab, by("untangle"), lambda c: untangle(c, p))
    before = int(lab.max())
    lab = _apply_per_component(lab, by("watershed"), lambda c: guarded_watershed(c, p))
    n_split_parts = int(lab.max()) - before
    # Köprüleme yalnızca lif sayılan bileşenlerin uçları arasında denenir.
    eligible = set(np.unique(lab[fibre_px]).tolist()) - {0}
    lab, nb = bridge_endpoints(lab, p, eligible=eligible)

    counts: dict[str, int] = {}
    for v in decisions.values():
        counts[v] = counts.get(v, 0) + 1
    return _relabel(lab), {
        "n_components": n0, "decisions": counts, "n_bridges": nb,
        "watershed_added_parts": n_split_parts,
    }


# ------------------------------------------------------------------------ arayüz


def run_variant(
    name: str, mask: np.ndarray | None, p: Params, image: np.ndarray | None = None
) -> tuple[np.ndarray, dict]:
    """Bir varyantı çalıştırır; (örnek etiketleri, kayıt) döner."""
    if name == "B0":
        if image is None:
            raise ValueError("B0 için görüntü gerekir")
        return label_mask(otsu_mask(image, p), p.min_area), {}
    if mask is None:
        raise ValueError(f"{name} için maske gerekir")
    if name == "B1":
        return label_mask(mask, p.min_area), {}
    if name == "B2":
        clean = label_mask(mask, p.min_area) > 0
        return _relabel(watershed_split(clean, p.h)), {}
    if name == "B3":
        return skeleton_fixed(mask, p)
    if name == "B4":
        return conditional(mask, p)
    raise ValueError(f"bilinmeyen varyant: {name}")
