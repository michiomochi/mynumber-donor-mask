"""撮影条件の変動に対する自己評価（画像は出さず集計だけ出す）。

各入力を、回転・縮小・ぼかし・JPEG 劣化・暗さ・遠近・欄が切れる切り抜きに変換して run と同じ処理にかける。
変換後の欄の位置は、元画像で ok になった検出結果を同じ変換で動かして求める（検出器と独立の正解ではない点に注意）。
ok になったものについて、欄の枠が塗りで完全に覆われているか（塗り残し 0）を数える。
使い方: uv run python tools/eval_variations.py --in <画像のディレクトリ>
"""
import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mynumber_donor_mask import detect, imgio, pipeline, verify  # noqa: E402
from mynumber_donor_mask.config import load_config  # noqa: E402
from mynumber_donor_mask.detect import Template, project  # noqa: E402


def persp(w, h, f):
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = src + np.float32(f) * np.float32([w, h])
    return cv2.getPerspectiveTransform(src, dst)


def variations(img):
    h, w = img.shape[:2]
    I = np.eye(3)
    out = [("identity", I, None)]
    for k, name in ((1, "rot90"), (2, "rot180"), (3, "rot270")):
        M = {1: np.float64([[0, -1, h], [1, 0, 0], [0, 0, 1]]), 2: np.float64([[-1, 0, w], [0, -1, h], [0, 0, 1]]),
             3: np.float64([[0, 1, 0], [-1, 0, w], [0, 0, 1]])}[k]
        out.append((name, M, None))
    for L in (1600, 1000):
        s = L / max(h, w)
        out.append((f"scale{L}", np.diag([s, s, 1.0]), None))
    out.append(("blur", I, lambda im: cv2.GaussianBlur(im, (0, 0), 4)))
    out.append(("jpeg30", I, lambda im: cv2.imdecode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 30])[1], 1)))
    out.append(("dark", I, lambda im: np.clip(im.astype(np.float32) * 0.45, 0, 255).astype(np.uint8)))
    out.append(("bright", I, lambda im: np.clip(im.astype(np.float32) * 1.3 + 25, 0, 255).astype(np.uint8)))
    for i, f in enumerate(([[0.05, 0.02], [-0.04, 0.03], [-0.03, -0.04], [0.04, -0.02]],
                           [[-0.06, 0.0], [0.0, 0.05], [0.0, -0.05], [0.06, 0.0]],
                           [[0.0, 0.08], [0.0, -0.03], [0.0, 0.03], [0.0, -0.08]])):
        out.append((f"persp{i}", persp(w, h, f), None))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--config")
    a = ap.parse_args()
    cfg = load_config(a.config)
    tpl = Template(cfg)
    stat, miss = defaultdict(Counter), []
    for p in sorted(Path(a.inp).iterdir()):
        if p.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        img, _, _ = imgio.read_original(p)
        small, s = pipeline._work(img, cfg)
        g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        m = detect.match(g, tpl, cfg)
        reasons, _ = verify.gates(m, g, small.shape, tpl, cfg) if m else (["M"], {})
        if reasons:
            print(f"{p.name}: 元画像が ok にならないため変動評価の対象外 {reasons}")
            continue
        ref = project(m["H"], tpl.rect()) / s
        for name, M, f in variations(img):
            h, w = img.shape[:2]
            size = (h, w) if name in ("rot90", "rot270") else (int(round(w * M[0, 0])), int(round(h * M[1, 1]))) if name.startswith("scale") else (w, h)
            im2 = cv2.warpPerspective(img, M, size, flags=cv2.INTER_AREA if name.startswith("scale") else cv2.INTER_LINEAR)
            if f:
                im2 = f(im2)
            res, out, _ = pipeline.process(im2, tpl, cfg)
            stat[name][res["status"]] += 1
            if res["status"] == "ok":
                poly = np.round(project(M, ref)).astype(np.int32)
                gt = np.zeros(im2.shape[:2], np.uint8)
                cv2.fillPoly(gt, [poly], 1)
                painted = (out == 0).all(2)
                uncovered = int((gt.astype(bool) & ~painted).sum())
                if uncovered:
                    miss.append((p.name, name, uncovered))
        # 欄が切れる切り抜き: ok になってはならない
        x0 = int(ref[:, 0].mean())
        for nm, im2 in (("cut_right", img[:, :x0]), ("cut_bottom", img[:int(ref[:, 1].mean())])):
            res, out, _ = pipeline.process(np.ascontiguousarray(im2), tpl, cfg)
            stat[nm][res["status"]] += 1
            if res["status"] == "ok":
                miss.append((p.name, nm, -1))
    print("変換ごとの判定件数（画像は出さない）:")
    for k, c in stat.items():
        print(f"  {k:10s} {dict(c)}")
    print(f"塗り残し（ok なのに欄が覆われていない／切れた欄が ok）: {len(miss)} 件", miss[:10])
    return 1 if miss else 0


if __name__ == "__main__":
    sys.exit(main())
