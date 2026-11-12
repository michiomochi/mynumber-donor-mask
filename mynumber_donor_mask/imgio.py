"""入力の読み込みと出力の書き込み。入力は読み取り専用。"""
from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np

MAX_BYTES = 80 * 1024 * 1024
MAX_PIXELS = 120_000_000


class InputError(Exception):
    pass


def sniff(data: bytes) -> str | None:
    if data[:3] == b"\xff\xd8\xff":
        return "jpeg"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "png"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    return None


def read_original(path: Path):
    """(画像 BGR uint8, sha256, 形式)。EXIF の向きは cv2 が適用する。壊れた・巨大・非対応は InputError。"""
    size = path.stat().st_size
    if size > MAX_BYTES:
        raise InputError("E_TOO_LARGE")
    data = path.read_bytes()
    fmt = sniff(data)
    if fmt is None:
        raise InputError("E_UNSUPPORTED_FORMAT")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise InputError("E_DECODE")
    if img.shape[0] * img.shape[1] > MAX_PIXELS:
        raise InputError("E_TOO_MANY_PIXELS")
    return img, hashlib.sha256(data).hexdigest(), fmt


def write_png(path: Path, img) -> None:
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise OSError("png encode failed")
    path.write_bytes(buf.tobytes())
