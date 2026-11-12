"""設定の読み込み。必須キーの欠落・余剰・型違いはエラー（黙って既定値を使わない）。"""
from __future__ import annotations

import hashlib
import tomllib
from pathlib import Path
from types import SimpleNamespace

REQUIRED = {
    "detect": {"work_long_edge": int, "template_width": int, "sift_features": int, "ratio": float, "ransac_px": float,
               "min_inliers": int, "min_span_x": float, "min_span_y": float, "min_width_px": float,
               "max_aspect_dev": float},
    "mask": {"pad_x": float, "pad_y": float, "grow_px": int},
    "verify": {"margin_px": int, "zncc_min": float, "half_consistency": float, "half_min_inliers": int,
               "residual_min_inliers": int, "half_zncc_fallback": float},
}
DEFAULT_PATH = Path(__file__).resolve().parent.parent / "config.toml"


class ConfigError(Exception):
    pass


def load_config(path=None):
    p = Path(path) if path else DEFAULT_PATH
    data = p.read_bytes()
    raw = tomllib.loads(data.decode("utf-8"))
    ns = {}
    for sec, keys in REQUIRED.items():
        got = raw.get(sec)
        if not isinstance(got, dict):
            raise ConfigError(f"[{sec}] がありません")
        if set(got) != set(keys):
            raise ConfigError(f"[{sec}] のキーが違います: 欠落={sorted(set(keys) - set(got))} 余剰={sorted(set(got) - set(keys))}")
        vals = {}
        for k, t in keys.items():
            v = got[k]
            if isinstance(v, bool) or not isinstance(v, (int, float)) or (t is int and not isinstance(v, int)):
                raise ConfigError(f"{sec}.{k} は {t.__name__} が必要です: {v!r}")
            vals[k] = t(v)
        ns[sec] = SimpleNamespace(**vals)
    if set(raw) - set(REQUIRED):
        raise ConfigError(f"未知のセクション: {sorted(set(raw) - set(REQUIRED))}")
    cfg = SimpleNamespace(**ns)
    cfg.sha256 = hashlib.sha256(data).hexdigest()
    return cfg
