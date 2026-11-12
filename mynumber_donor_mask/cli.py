"""使い方:
  uv run python -m mynumber_donor_mask run --in <dir> --out <dir> [--config <toml>]
  uv run python -m mynumber_donor_mask aggregate --logs <out dir>
終了コード: 0=全部 ok / 3=review あり / 2=使い方・入力の誤り。
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import cv2

from . import __version__, imgio, pipeline
from .config import ConfigError, load_config
from .detect import Template

EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def _run(a) -> int:
    inp, out = Path(a.inp).resolve(), Path(a.out).resolve()
    if not inp.is_dir():
        print(f"[error] 入力ディレクトリがありません: {inp}", file=sys.stderr)
        return 2
    if out == inp or inp in out.parents or out in inp.parents:
        print(f"[error] 出力先が入力ディレクトリと同じ、または入力の配下（上位）です: out={out}", file=sys.stderr)
        return 2
    try:
        cfg = load_config(a.config)
    except (ConfigError, OSError, ValueError) as e:
        print(f"[error] 設定: {e}", file=sys.stderr)
        return 2
    tpl = Template(cfg)
    for sub in ("ok", "review", "logs"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in inp.iterdir() if p.is_file() and p.suffix.lower() in EXTS)
    cnt = Counter()
    for p in files:
        log = {"version": __version__, "config_sha256": cfg.sha256, "file": p.name}
        job = None
        try:
            img, sha, fmt = imgio.read_original(p)
            job = sha[:16]
            log["input"] = {"sha256": sha, "format": fmt, "shape": list(img.shape[:2])}
            res, masked, quad = pipeline.process(img, tpl, cfg)
        except imgio.InputError as e:
            res, masked, quad, img = {"status": "error", "reasons": [str(e)], "metrics": {}}, None, None, None
        except Exception as e:  # 想定外は握りつぶさず error として残す（ok にしない）
            res, masked, quad, img = {"status": "error", "reasons": [f"E_UNEXPECTED:{type(e).__name__}"], "metrics": {}}, None, None, None
        job = job or p.stem
        log.update(res)
        if res["status"] == "ok":
            imgio.write_png(out / "ok" / f"{job}__masked.png", masked)
        elif img is not None:
            prev = img.copy()
            if quad is not None:
                cv2.polylines(prev, [quad.round().astype("int32")], True, (0, 0, 255), max(3, img.shape[1] // 300))
            k = 1600 / max(prev.shape[:2])
            prev = cv2.resize(prev, None, fx=min(1, k), fy=min(1, k), interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", prev, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if ok:
                (out / "review" / f"{job}__review.jpg").write_bytes(buf.tobytes())
        (out / "logs" / f"{job}.json").write_text(json.dumps(log, ensure_ascii=False, indent=1), encoding="utf-8")
        cnt[res["status"]] += 1
        print(f"{job} {res['status']} {','.join(res['reasons'])}")
    print(f"[summary] ok={cnt['ok']} review={cnt['review']} error={cnt['error']} logs: {out / 'logs'}")
    return 0 if cnt["review"] == 0 and cnt["error"] == 0 else 3


def _aggregate(a) -> int:
    logs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(a.logs).glob("logs/*.json"))] or \
           [json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(a.logs).glob("*.json"))]
    st = Counter(j["status"] for j in logs)
    rs = Counter(r for j in logs for r in set(j["reasons"]))
    n = len(logs)
    print(f"logs: {n} 件  status: {dict(st)}  ok 率: {st['ok'] / n:.4f}" if n else "logs: 0 件")
    for k, v in rs.most_common():
        print(f"  {k:20s} {v}")
    for key in ("inliers", "zncc"):
        xs = sorted(j["metrics"][key] for j in logs if key in j.get("metrics", {}))
        if xs:
            print(f"  {key}: min={xs[0]} median={xs[len(xs) // 2]} max={xs[-1]}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="mynumber_donor_mask")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--in", dest="inp", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--config")
    g = sub.add_parser("aggregate")
    g.add_argument("--logs", required=True)
    a = ap.parse_args(argv)
    return _run(a) if a.cmd == "run" else _aggregate(a)
