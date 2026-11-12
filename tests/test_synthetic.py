"""合成画像だけのテスト（実カード写真は使わない。どこでも動く）。"""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from mynumber_donor_mask import cli, detect, pipeline
from mynumber_donor_mask.config import ConfigError, load_config

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def tpl(cfg):
    return detect.Template(cfg)


def scene(tpl, angle=0.0, scale=1.0, size=(1500, 2000), shear=0.0, seed=1):
    """机の模様を模した背景に、テンプレート（欄の印刷）を貼る。"""
    rng = np.random.RandomState(seed)
    bg = np.clip(rng.normal(110, 25, (size[1], size[0])), 0, 255)
    bg = cv2.GaussianBlur(bg, (0, 0), 1.2).astype(np.uint8)
    img = cv2.cvtColor(bg, cv2.COLOR_GRAY2BGR)
    t = cv2.cvtColor(tpl.gray, cv2.COLOR_GRAY2BGR)
    w, h = t.shape[1] * scale, t.shape[0] * scale
    M = cv2.getRotationMatrix2D((t.shape[1] / 2, t.shape[0] / 2), angle, scale)
    M[:, 2] += [size[0] / 2 - t.shape[1] / 2, size[1] / 2 - t.shape[0] / 2]
    M[0, 1] += shear
    card = np.full_like(img, 235)
    mask = cv2.warpAffine(np.full(t.shape[:2], 255, np.uint8), M, size, flags=cv2.INTER_LINEAR)
    pad = cv2.dilate(mask, np.ones((61, 61), np.uint8))
    img[pad > 0] = 235
    warped = cv2.warpAffine(t, M, size, flags=cv2.INTER_AREA, borderMode=cv2.BORDER_TRANSPARENT, dst=img)
    quad = cv2.transform(np.float32([[[0, 0], [t.shape[1], 0], [t.shape[1], t.shape[0]], [0, t.shape[0]]]]), M)[0]
    return img, quad


@pytest.mark.parametrize("angle,scale", [(0, 1.0), (7, 0.9), (-15, 1.2), (180, 1.0), (90, 1.0)])
def test_ok_and_covered(tpl, cfg, angle, scale):
    img, quad = scene(tpl, angle, scale)
    res, out, _ = pipeline.process(img, tpl, cfg)
    assert res["status"] == "ok", res
    gt = np.zeros(img.shape[:2], np.uint8)
    cv2.fillPoly(gt, [np.round(quad).astype(np.int32)], 1)
    assert not (gt.astype(bool) & ~(out == 0).all(2)).any(), "塗り残し"


def test_no_field_goes_to_review(tpl, cfg):
    rng = np.random.RandomState(3)
    img = cv2.cvtColor(cv2.GaussianBlur(rng.randint(0, 255, (1500, 2000), np.uint8), (0, 0), 2), cv2.COLOR_GRAY2BGR)
    res, out, _ = pipeline.process(img, tpl, cfg)
    assert res["status"] == "review" and out is None


def test_cut_field_goes_to_review(tpl, cfg):
    img, quad = scene(tpl)
    cut = np.ascontiguousarray(img[:, : int(quad[:, 0].mean())])
    res, out, _ = pipeline.process(cut, tpl, cfg)
    assert res["status"] == "review" and out is None


def test_already_masked_is_not_ok(tpl, cfg):
    img, quad = scene(tpl)
    res, out, _ = pipeline.process(img, tpl, cfg)
    res2, out2, _ = pipeline.process(out, tpl, cfg)
    assert res2["status"] == "review" and out2 is None


def test_deterministic(tpl, cfg):
    img, _ = scene(tpl, 5, 1.0)
    a = pipeline.process(img, tpl, cfg)
    b = pipeline.process(img, tpl, cfg)
    assert a[0] == b[0] and np.array_equal(a[1], b[1])


def test_config_rejects_missing_and_extra(tmp_path):
    txt = (ROOT / "config.toml").read_text(encoding="utf-8")
    bad = tmp_path / "a.toml"
    bad.write_text(txt.replace("ratio = 0.75", ""), encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(bad)
    bad.write_text(txt.replace("[mask]", "[mask]\nextra = 1"), encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(bad)


def test_cli_run(tpl, tmp_path):
    inp, out = tmp_path / "in", tmp_path / "out"
    inp.mkdir()
    img, _ = scene(tpl)
    cv2.imwrite(str(inp / "a.jpg"), img)
    (inp / "bad.jpg").write_bytes(b"not an image")
    code = cli.main(["run", "--in", str(inp), "--out", str(out)])
    assert code == 3
    logs = [json.loads(p.read_text()) for p in (out / "logs").glob("*.json")]
    assert sorted(j["status"] for j in logs) == ["error", "ok"]
    assert len(list((out / "ok").glob("*__masked.png"))) == 1
    assert cli.main(["run", "--in", str(inp), "--out", str(inp / "x")]) == 2


def test_half_fallback_is_opt_in(cfg):
    assert cfg.verify.half_zncc_fallback == 0.0
    assert load_config(ROOT / "config.tolerant.toml").verify.half_zncc_fallback > 0


def test_tolerant_covers_when_ok(tpl):
    """tolerant でも ok になったものは欄を完全に覆う（右半分をぼかした場面）。"""
    img, quad = scene(tpl, 0, 1.0)
    x = quad[:, 0]
    x0, x1 = int(x.min() + 0.55 * (x.max() - x.min())), int(x.max())
    y0, y1 = int(quad[:, 1].min()), int(quad[:, 1].max())
    img[y0:y1, x0:x1] = cv2.GaussianBlur(img[y0:y1, x0:x1], (0, 0), 3)
    res, out, _ = pipeline.process(img, tpl, load_config(ROOT / "config.tolerant.toml"))
    if res["status"] == "ok":
        gt = np.zeros(img.shape[:2], np.uint8)
        cv2.fillPoly(gt, [np.round(quad).astype(np.int32)], 1)
        assert not (gt.astype(bool) & ~(out == 0).all(2)).any()
