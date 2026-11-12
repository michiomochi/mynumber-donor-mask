"""検証ゲート。どれか1つでも落ちたら review（塗った画像を ok に出さない）。理由コードは全部集める。"""
from __future__ import annotations

import cv2
import numpy as np

from .detect import Template, _fit, project


def _norm(g):
    g = g.astype(np.float32)
    return g - cv2.GaussianBlur(g, (0, 0), 8)


def zncc(a, b) -> float:
    a, b = _norm(a), _norm(b)
    a -= a.mean()
    b -= b.mean()
    den = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / den) if den > 1e-9 else 0.0


def gates(m, gray, shape_work, tpl: Template, cfg) -> tuple[list, dict]:
    """(理由コード, 計測値)。m は detect.match の結果。"""
    d, v = cfg.detect, cfg.verify
    H, src = m["H"], m["src"]
    reasons, met = [], {"inliers": int(len(src)), "matches": int(m["n_matches"])}
    if len(src) < d.min_inliers:
        reasons.append("V_FEW_INLIERS")
    span_x = float(np.ptp(src[:, 0]) / tpl.w) if len(src) else 0.0
    span_y = float(np.ptp(src[:, 1]) / tpl.h) if len(src) else 0.0
    met["span_x"], met["span_y"] = round(span_x, 3), round(span_y, 3)
    if span_x < d.min_span_x or span_y < d.min_span_y:
        reasons.append("V_SPAN")
    q = project(H, tpl.rect())
    cross = [float(np.cross(np.append(q[(i + 1) % 4] - q[i], 0), np.append(q[(i + 2) % 4] - q[(i + 1) % 4], 0))[2]) for i in range(4)]
    convex = all(c > 0 for c in cross) or all(c < 0 for c in cross)
    sides = [float(np.linalg.norm(q[(i + 1) % 4] - q[i])) for i in range(4)]
    w_px, h_px = (sides[0] + sides[2]) / 2, (sides[1] + sides[3]) / 2
    asp = w_px / max(h_px, 1e-9)
    asp_t = tpl.w / tpl.h
    met["quad_w_px"], met["quad_h_px"], met["aspect_ratio_vs_template"] = round(w_px, 1), round(h_px, 1), round(asp / asp_t, 3)
    if not convex or w_px < d.min_width_px or abs(asp / asp_t - 1) > d.max_aspect_dev:
        reasons.append("V_GEOMETRY")
    hw, ww = shape_work[:2]
    mg = v.margin_px
    if q[:, 0].min() < mg or q[:, 1].min() < mg or q[:, 0].max() > ww - 1 - mg or q[:, 1].max() > hw - 1 - mg:
        reasons.append("V_OUT_OF_FRAME")
    # 位置合わせ後の見た目の一致
    warped = None
    try:
        warped = cv2.warpPerspective(gray, np.linalg.inv(H), (tpl.w, tpl.h), flags=cv2.INTER_AREA)
        z = zncc(warped, tpl.gray)
    except (np.linalg.LinAlgError, cv2.error):
        z = -1.0
        warped = np.zeros_like(tpl.gray)
    met["zncc"] = round(z, 3)
    if z < v.zncc_min:
        reasons.append("V_ZNCC")
    # 左右半分で別々に推定した枠が一致するか（偽の対応でできた平面射影を落とす）
    left, right = src[:, 0] < tpl.w / 2, src[:, 0] >= tpl.w / 2
    dst = m["dst"]
    ok_half, dev, estimable = True, None, True
    if left.sum() < v.half_min_inliers or right.sum() < v.half_min_inliers:
        ok_half, estimable = False, False
    else:
        qs = []
        for sel in (left, right):
            Hh, inl = _fit(src[sel], dst[sel], d.ransac_px)
            if Hh is None or inl.sum() < max(4, v.half_min_inliers // 2):
                ok_half, estimable = False, False
                break
            qs.append(project(Hh, tpl.rect()))
        if ok_half:
            diag = float(np.linalg.norm(q[0] - q[2]))
            dev = float(np.linalg.norm(qs[0] - qs[1], axis=1).max() / max(diag, 1e-9))
            ok_half = dev <= v.half_consistency
    if not estimable and v.half_zncc_fallback > 0:
        # 片側の対応点が足りず別推定できない場合の代替: 位置合わせ後の左右それぞれの見た目の一致を直接測る
        c = tpl.w // 2
        zl, zr = zncc(warped[:, :c], tpl.gray[:, :c]), zncc(warped[:, c:], tpl.gray[:, c:])
        met["zncc_left"], met["zncc_right"] = round(zl, 3), round(zr, 3)
        ok_half = min(zl, zr) >= v.half_zncc_fallback
    met["half_deviation"] = None if dev is None else round(dev, 4)
    if not ok_half:
        reasons.append("V_HALF")
    return reasons, met
