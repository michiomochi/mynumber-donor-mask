from __future__ import annotations

import cv2
import numpy as np

from . import detect, verify
from .detect import Template, project


def _work(img, cfg):
    h, w = img.shape[:2]
    s = min(1.0, cfg.detect.work_long_edge / max(h, w))
    small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img
    return small, s


def paint(img, quad_orig, grow_px):
    mask = np.zeros(img.shape[:2], np.uint8)
    cv2.fillPoly(mask, [np.round(quad_orig).astype(np.int32)], 255)
    if grow_px > 0:
        mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow_px + 1, 2 * grow_px + 1)))
    out = img.copy()
    out[mask > 0] = 0
    return out, mask


def process(img, tpl: Template, cfg):
    """(判定 dict, 塗った画像 | None, 候補四角形（元画像座標）| None)。ok のときだけ塗った画像を返す。"""
    small, s = _work(img, cfg)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    m = detect.match(gray, tpl, cfg)
    if m is None:
        return {"status": "review", "reasons": ["M_NO_FIELD"], "metrics": {}}, None, None
    reasons, met = verify.gates(m, gray, small.shape, tpl, cfg)
    quad_work = project(m["H"], tpl.rect(cfg.mask.pad_x, cfg.mask.pad_y))
    quad = quad_work / s
    if reasons:
        return {"status": "review", "reasons": reasons, "metrics": met}, None, quad
    out, mask = paint(img, quad, cfg.mask.grow_px)
    # 塗った画像をもう一度検出にかける。欄がまだ見つかるなら塗り残し（または2枚目のカード）なので review
    small2, _ = _work(out, cfg)
    m2 = detect.match(cv2.cvtColor(small2, cv2.COLOR_BGR2GRAY), tpl, cfg)
    n2 = 0 if m2 is None else int(len(m2["src"]))
    met["residual_inliers"] = n2
    if n2 >= cfg.verify.residual_min_inliers:
        return {"status": "review", "reasons": ["V_RESIDUAL"], "metrics": met}, None, quad
    met["mask_area_ratio"] = round(float((mask > 0).mean()), 4)
    return {"status": "ok", "reasons": [], "metrics": met}, out, quad
