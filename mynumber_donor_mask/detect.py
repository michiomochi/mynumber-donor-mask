"""臓器提供意思表示欄の位置合わせ。

テンプレート（欄の印刷部分だけを切り出した画像。個人情報を含まない）を、SIFT 特徴 + RANSAC 平面射影で写真へ当てる。
学習モデル・OCR は使わない。回転・遠近・拡縮は特徴量と射影で吸収する。乱数を使わないので結果は毎回同じ。
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

TEMPLATE_PATH = Path(__file__).resolve().parent.parent / "templates" / "strip_v1.png"


class Template:
    def __init__(self, cfg, path: Path = TEMPLATE_PATH):
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(path)
        k = cfg.detect.template_width / img.shape[1]
        self.gray = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        self.h, self.w = self.gray.shape
        self._sift = cv2.SIFT_create(cfg.detect.sift_features)
        self.kp, self.desc = self._sift.detectAndCompute(self.gray, None)
        if self.desc is None or len(self.kp) < 100:
            raise ValueError("テンプレートの特徴点が少なすぎます")

    def rect(self, pad_x=0.0, pad_y=0.0) -> np.ndarray:
        x0, y0, x1, y1 = -pad_x * self.w, -pad_y * self.h, self.w * (1 + pad_x), self.h * (1 + pad_y)
        return np.float64([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])


def _fit(src, dst, px):
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, px, maxIters=5000, confidence=0.999)
    return H, (mask.ravel().astype(bool) if mask is not None else None)


def match(gray, tpl: Template, cfg):
    """作業解像度のグレー画像へテンプレートを当てる。{H(テンプレ→画像), src, dst, n_matches} か None。"""
    d = cfg.detect
    sift = cv2.SIFT_create(d.sift_features)
    kp, desc = sift.detectAndCompute(gray, None)
    if desc is None or len(kp) < 8:
        return None
    pairs = cv2.BFMatcher().knnMatch(tpl.desc, desc, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < d.ratio * p[1].distance]
    if len(good) < 8:
        return None
    src = np.float32([tpl.kp[m.queryIdx].pt for m in good])
    dst = np.float32([kp[m.trainIdx].pt for m in good])
    H, inl = _fit(src, dst, d.ransac_px)
    if H is None:
        return None
    return {"H": H, "src": src[inl], "dst": dst[inl], "n_matches": len(good)}


def project(H, pts) -> np.ndarray:
    p = cv2.perspectiveTransform(np.asarray(pts, np.float64).reshape(-1, 1, 2), H)
    return p.reshape(-1, 2)
