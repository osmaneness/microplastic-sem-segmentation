"""Son işlem varyantlarının sentetik şekiller üzerindeki davranışı."""

import numpy as np
import pytest
from scipy import ndimage as ndi
from skimage.draw import disk, line

from mpseg.features import component_features, label_mask
from mpseg.metrics import instance_stats
from mpseg.postprocess import Params, bridge_endpoints, run_variant, untangle

P = Params()


def thick_line(shape, p0, p1, r=3):
    m = np.zeros(shape, dtype=bool)
    rr, cc = line(*p0, *p1)
    m[rr, cc] = True
    return ndi.binary_dilation(m, structure=np.hypot(*np.ogrid[-r : r + 1, -r : r + 1]) <= r)


def crossing(shape=(200, 200)):
    """X biçiminde kesişen iki lif; üstteki tam, alttaki iki parça (GT böyle etiketli)."""
    a = thick_line(shape, (20, 30), (180, 170))
    b = thick_line(shape, (30, 180), (170, 20))
    gt = np.zeros(shape, dtype=np.int32)
    gt[b] = 2
    gt[a] = 1
    return a | b, gt


def test_empty_mask_gives_no_instances():
    m = np.zeros((64, 64), dtype=bool)
    for v in ("B1", "B2", "B3", "B4"):
        lab, _ = run_variant(v, m, P)
        assert lab.max() == 0


def test_connected_components_merge_crossing_fibres():
    mask, gt = crossing()
    lab, _ = run_variant("B1", mask, P)
    assert lab.max() == 1
    assert instance_stats(gt, lab)["merged"] == 1


@pytest.mark.parametrize("variant", ["B3", "B4"])
def test_skeleton_variants_separate_crossing_fibres(variant):
    mask, gt = crossing()
    lab, _ = run_variant(variant, mask, P)
    s = instance_stats(gt, lab)
    assert s["n_pred"] == 2
    assert s["tp50"] == 2 and s["merged"] == 0


def test_untangle_keeps_underlying_fibre_as_one_label():
    mask, _ = crossing()
    lab = untangle(mask, P)
    assert lab.max() == 2
    # Liflerden biri kavşakta kesilir ama iki parçası aynı etiketi taşır.
    parts = [ndi.label(lab == i, structure=np.ones((3, 3)))[1] for i in (1, 2)]
    assert sorted(parts) == [1, 2]


def test_single_fibre_is_left_alone_by_conditional():
    mask = thick_line((200, 200), (20, 20), (180, 150))
    lab, log = run_variant("B4", mask, P)
    assert lab.max() == 1
    assert log["decisions"] == {"keep_fibre": 1}


def test_fixed_watershed_oversplits_a_fibre_but_conditional_does_not():
    # Genişliği dalgalanan lif: mesafe dönüşümünde birden çok tepe oluşur.
    mask = np.zeros((120, 400), dtype=bool)
    for x in range(20, 380):
        r = 5 + 3 * np.sin(x / 12.0)
        mask[int(60 - r) : int(60 + r) + 1, x] = True
    b2, _ = run_variant("B2", mask, P.updated(h=1.0))
    b4, _ = run_variant("B4", mask, P.updated(h=1.0))
    assert b2.max() > 1
    assert b4.max() == 1


def test_conditional_splits_touching_beads():
    mask = np.zeros((160, 220), dtype=bool)
    for c in ((80, 70), (80, 140)):
        mask[disk(c, 38, shape=mask.shape)] = True
    assert label_mask(mask).max() == 1
    lab, log = run_variant("B4", mask, P)
    assert lab.max() == 2
    assert log["decisions"] == {"watershed": 1}


def test_conditional_does_not_shatter_a_ragged_fragment():
    rng = np.random.default_rng(3)
    mask = np.zeros((240, 240), dtype=bool)
    y, x = 120, 120
    for _ in range(900):  # rastgele yürüyüşle dallı budaklı tek parça
        y = int(np.clip(y + rng.integers(-3, 4), 30, 210))
        x = int(np.clip(x + rng.integers(-3, 4), 30, 210))
        mask[disk((y, x), rng.integers(2, 6), shape=mask.shape)] = True
    assert label_mask(mask).max() == 1
    fixed, _ = run_variant("B2", mask, P.updated(h=1.0))
    cond, _ = run_variant("B4", mask, P.updated(h=1.0))
    assert cond.max() <= 2 < fixed.max()


def test_bridging_joins_a_broken_fibre_only_when_aligned():
    shape = (120, 300)
    left = thick_line(shape, (60, 20), (60, 140))
    right = thick_line(shape, (60, 150), (60, 280))  # aynı doğrultuda, küçük boşluk
    lab, n = bridge_endpoints(label_mask(left | right), P.updated(max_gap=20.0))
    assert n == 1 and lab.max() == 1

    side = thick_line(shape, (20, 150), (20, 280))  # yakın değil, hizalı değil
    lab, n = bridge_endpoints(label_mask(left | side), P.updated(max_gap=20.0))
    assert n == 0 and lab.max() == 2


def test_bridging_disabled_with_zero_gap():
    shape = (120, 300)
    m = thick_line(shape, (60, 20), (60, 140)) | thick_line(shape, (60, 150), (60, 280))
    lab, n = bridge_endpoints(label_mask(m), P.updated(max_gap=0.0))
    assert n == 0 and lab.max() == 2


def test_min_area_removes_specks_in_every_variant():
    mask = thick_line((200, 200), (20, 20), (180, 150))
    mask[5:8, 190:193] = True  # 9 piksellik gürültü
    for v in ("B1", "B2", "B3", "B4"):
        # h lifin yarı genişliğinden büyük: marker çıkmasa da nesne kaybolmamalı
        lab, _ = run_variant(v, mask, P.updated(h=50.0))
        assert lab.max() == 1, v
        assert (lab > 0).sum() == mask.sum() - 9, v


def test_features_tell_fibre_from_blob():
    mask = np.zeros((200, 400), dtype=bool)
    mask |= thick_line(mask.shape, (30, 20), (30, 380))
    mask[disk((130, 200), 40, shape=mask.shape)] = True
    f = component_features(label_mask(mask)).sort_values("seg_elong")
    blob, fibre = f.iloc[0], f.iloc[1]
    assert fibre["seg_elong"] > 10 > blob["seg_elong"]
    assert blob["solidity"] > 0.95
    assert fibre["n_junc"] == 0 and fibre["n_end"] == 2


def test_b0_needs_an_image():
    with pytest.raises(ValueError):
        run_variant("B0", None, P)
    img = np.full((64, 64), 20, dtype=np.uint8)
    img[20:40, 20:40] = 200
    lab, _ = run_variant("B0", None, P.updated(otsu_sigma=0.0), image=img)
    assert lab.max() == 1 and (lab > 0).sum() == 400
