"""Ölçütler, etiket okuma ve kat bölmesi."""

import numpy as np
import pandas as pd
import pytest

from mpseg import data as D
from mpseg import metrics as M


def two_squares():
    gt = np.zeros((40, 80), dtype=np.int32)
    gt[10:30, 5:25] = 1
    gt[10:30, 50:70] = 2
    return gt


def test_perfect_prediction():
    gt = two_squares()
    s = M.instance_stats(gt, gt * 7)  # etiket numaraları önemli değil
    assert (s["tp50"], s["fp50"], s["fn50"]) == (2, 0, 0)
    assert s["count_err"] == 0 and s["over_split"] == 0 and s["merged"] == 0
    assert M.prf(2, 0, 0) == (1.0, 1.0, 1.0)


def test_merged_prediction_is_counted_as_merge():
    gt = two_squares()
    pred = np.zeros_like(gt)
    pred[10:30, 5:70] = 1  # iki nesneyi tek parça yutuyor
    s = M.instance_stats(gt, pred)
    assert s["merged"] == 1 and s["count_err"] == -1
    assert s["tp50"] == 0 and s["fn50"] == 2


def test_split_prediction_is_counted_as_over_split():
    gt = np.zeros((40, 80), dtype=np.int32)
    gt[10:30, 5:65] = 1
    pred = np.zeros_like(gt)
    pred[10:30, 5:35] = 1
    pred[10:30, 35:65] = 2
    s = M.instance_stats(gt, pred)
    assert s["over_split"] == 1 and s["count_err"] == 1
    assert s["tp50"] == 1 and s["fp50"] == 1  # IoU tam 0.5 olan parçalardan biri eşleşir


def test_multipart_instance_matches_as_one_object():
    gt = np.zeros((40, 80), dtype=np.int32)
    gt[10:30, 5:25] = 1
    gt[10:30, 50:70] = 1  # aynı lifin iki kopuk parçası
    s = M.instance_stats(gt, gt)
    assert s["n_gt"] == 1 and s["tp75"] == 1


def test_empty_cases():
    z = np.zeros((10, 10), dtype=np.int32)
    s = M.instance_stats(z, z)
    assert s["n_gt"] == s["n_pred"] == s["tp50"] == 0
    assert M.dice(z, z) == 1.0 and M.iou(z, z) == 1.0
    assert M.prf(0, 0, 0) == (0.0, 0.0, 0.0)


def test_dice_and_iou():
    a = np.zeros((10, 10), bool)
    b = np.zeros((10, 10), bool)
    a[:, :6] = True
    b[:, 4:] = True
    assert M.iou(a, b) == pytest.approx(20 / 100)
    assert M.dice(a, b) == pytest.approx(40 / 120)


def frame(tp, fp, fn, err):
    n = len(tp)
    return pd.DataFrame({
        "name": [f"i{k}" for k in range(n)], "group": [f"g{k // 2}" for k in range(n)],
        "tp50": tp, "fp50": fp, "fn50": fn, "tp75": tp, "fp75": fp, "fn75": fn, "count_err": err,
    })


def test_bootstrap_interval_contains_point_estimate():
    df = frame([5, 4, 6, 2, 7, 3, 5, 5], [1, 0, 2, 3, 0, 1, 1, 0], [0, 2, 1, 3, 0, 2, 1, 1], [1, -2, 1, 0, 0, -1, 0, -1])
    point, lo, hi = M.cluster_bootstrap(df, M.f1_50, n_boot=300, seed=1)
    assert lo <= point <= hi
    assert point == pytest.approx(M.summarize(df)["f1_50"])
    assert M.cluster_bootstrap(df, M.f1_50, n_boot=300, seed=1) == (point, lo, hi)  # tekrarlanabilir


def test_paired_difference():
    a = frame([5, 4, 6, 2], [1, 0, 2, 3], [0, 2, 1, 3], [1, -2, 1, 0])
    assert M.paired_bootstrap_diff(a, a, M.f1_50, n_boot=100) == (0.0, 0.0, 0.0)
    better = a.assign(tp50=a["tp50"] + a["fn50"], fn50=0)
    d, lo, hi = M.paired_bootstrap_diff(better, a, M.f1_50, n_boot=300)
    assert d > 0 and lo > 0
    with pytest.raises(ValueError):
        M.paired_bootstrap_diff(a, a.iloc[:2], M.f1_50)


def test_color_to_instances_ignores_antialias_specks():
    rgb = np.zeros((30, 30, 3), dtype=np.uint8)
    rgb[2:12, 2:12] = (31, 119, 180)
    rgb[15:25, 15:25] = (255, 127, 14)
    rgb[0, 0] = (9, 9, 9)  # tek piksellik artık
    inst = D.color_to_instances(rgb)
    assert inst.max() == 2 and inst[0, 0] == 0
    assert (inst == inst[5, 5]).sum() == 100


def test_masks_and_counts_parsing():
    assert D.to_mask(np.array([[0, 30, 240]], dtype=np.uint8)).tolist() == [[False, False, True]]
    assert D.to_mask(np.array([[True, False]])).tolist() == [[True, False]]
    assert D.to_gray(np.zeros((4, 4, 4), np.uint8)).shape == (4, 4)
    txt = "13-1.png\t\t11\npolyester_105.png\t3\t\n\nbozuk satır\n"
    assert D.parse_counts(txt) == {"13-1": 11, "polyester_105": 3}
    assert D.crop_group("89-2") == "polyester_89"


def test_folds_keep_groups_together_and_balanced():
    units = pd.DataFrame({
        "name": [f"m{i}" for i in range(40)],
        "subset": ["fibre"] * 20 + ["bead"] * 20,
        "group": [f"f{i // 4}" for i in range(20)] + [f"b{i}" for i in range(20)],
    })
    f = D.make_folds(units, k=5, seed=0)
    assert f.groupby("group")["fold"].nunique().max() == 1
    assert f.groupby(["subset", "fold"]).size().tolist() == [4] * 10
    assert D.make_folds(units, k=5, seed=0)["fold"].tolist() == f["fold"].tolist()
    crops = pd.DataFrame({"name": ["c1", "c2"], "parent": ["m0", "m39"]})
    out = D.attach_folds(crops, f, "parent")
    assert out["group"].tolist() == ["f0", "b19"]
    with pytest.raises(KeyError):
        D.attach_folds(pd.DataFrame({"name": ["x"], "parent": ["yok"]}), f, "parent")
