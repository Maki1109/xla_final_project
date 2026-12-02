"""Đọc/ghi file: STL nhị phân, PLY, cấu hình YAML, JSON."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "config" / "default.yaml"

STL_DTYPE = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])


# ----------------------------------------------------------------------------
# STL
# ----------------------------------------------------------------------------
def triangle_normals(tris: np.ndarray) -> np.ndarray:
    """n = (v1 - v0) x (v2 - v0) / ||(v1 - v0) x (v2 - v0)||"""
    v0, v1, v2 = tris[:, 0], tris[:, 1], tris[:, 2]
    n = np.cross(v1 - v0, v2 - v0)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    return n


def write_stl_binary(path, tris: np.ndarray, header: bytes = b"face3d") -> int:
    """Ghi STL nhị phân: 80 byte header, uint32 số tam giác, mỗi tam giác 50 byte
    (pháp tuyến 3 float32, 3 đỉnh 9 float32, 1 uint16). Trả về dung lượng file (byte)."""
    tris = np.asarray(tris, dtype=np.float64)
    rec = np.zeros(len(tris), dtype=STL_DTYPE)
    rec["n"] = triangle_normals(tris)
    rec["v"] = tris
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(header[:80].ljust(80, b"\0"))
        f.write(np.uint32(len(tris)).tobytes())
        f.write(rec.tobytes())
    return os.path.getsize(path)


def read_stl(path) -> np.ndarray:
    """Đọc STL (nhị phân hoặc ASCII) -> mảng (N, 3, 3) float64."""
    data = Path(path).read_bytes()
    if len(data) >= 84:
        n = int(np.frombuffer(data[80:84], dtype="<u4")[0])
        if len(data) == 84 + 50 * n:
            rec = np.frombuffer(data[84:], dtype=STL_DTYPE, count=n)
            return rec["v"].astype(np.float64)
    # ASCII
    verts = [
        [float(x) for x in line.split()[1:4]]
        for line in data.decode("ascii", "ignore").splitlines()
        if line.strip().startswith("vertex")
    ]
    return np.asarray(verts, dtype=np.float64).reshape(-1, 3, 3)


# ----------------------------------------------------------------------------
# PLY (nhị phân little-endian, có màu tùy chọn)
# ----------------------------------------------------------------------------
def write_ply(path, points: np.ndarray, colors: np.ndarray | None = None) -> None:
    """colors: (N,3) uint8 theo thứ tự RGB."""
    points = np.asarray(points, dtype=np.float32)
    n = len(points)
    props = [("x", "<f4"), ("y", "<f4"), ("z", "<f4")]
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {n}",
              "property float x", "property float y", "property float z"]
    if colors is not None:
        props += [("red", "u1"), ("green", "u1"), ("blue", "u1")]
        header += ["property uchar red", "property uchar green", "property uchar blue"]
    header.append("end_header")
    rec = np.zeros(n, dtype=np.dtype(props))
    rec["x"], rec["y"], rec["z"] = points[:, 0], points[:, 1], points[:, 2]
    if colors is not None:
        colors = np.asarray(colors, dtype=np.uint8)
        rec["red"], rec["green"], rec["blue"] = colors[:, 0], colors[:, 1], colors[:, 2]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(("\n".join(header) + "\n").encode("ascii"))
        f.write(rec.tobytes())


_PLY_TYPES = {"float": "<f4", "float32": "<f4", "double": "<f8", "float64": "<f8",
              "uchar": "u1", "uint8": "u1", "char": "i1", "int8": "i1",
              "short": "<i2", "ushort": "<u2", "int": "<i4", "uint": "<u4",
              "int32": "<i4", "uint32": "<u4"}


def read_ply(path):
    """Đọc PLY đám mây điểm (chỉ element vertex). Trả về (points Nx3, colors Nx3 | None)."""
    with open(path, "rb") as f:
        fmt, n, props = None, 0, []
        in_vertex = False
        while True:
            line = f.readline().decode("ascii").strip()
            if line.startswith("format"):
                fmt = line.split()[1]
            elif line.startswith("element"):
                in_vertex = line.split()[1] == "vertex"
                if in_vertex:
                    n = int(line.split()[2])
            elif line.startswith("property") and in_vertex:
                _, t, name = line.split()
                props.append((name, _PLY_TYPES[t]))
            elif line == "end_header":
                break
        dt = np.dtype(props)
        if fmt == "ascii":
            arr = np.loadtxt(f, max_rows=n)
            rec = np.zeros(n, dtype=dt)
            for i, (name, _) in enumerate(props):
                rec[name] = arr[:, i]
        else:
            rec = np.frombuffer(f.read(dt.itemsize * n), dtype=dt, count=n)
    pts = np.stack([rec["x"], rec["y"], rec["z"]], axis=1).astype(np.float64)
    cols = None
    if "red" in rec.dtype.names:
        cols = np.stack([rec["red"], rec["green"], rec["blue"]], axis=1).astype(np.uint8)
    return pts, cols


# ----------------------------------------------------------------------------
# Cấu hình
# ----------------------------------------------------------------------------
def deep_update(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = v
    return out


def load_config(session_dir=None, extra: dict | None = None) -> dict:
    """config/default.yaml  <-  <session>/session.yaml  <-  extra (tham số dòng lệnh)."""
    with open(DEFAULT_CONFIG, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if session_dir is not None:
        p = Path(session_dir) / "session.yaml"
        if p.exists():
            with open(p, "r", encoding="utf-8") as f:
                cfg = deep_update(cfg, yaml.safe_load(f) or {})
    if extra:
        cfg = deep_update(cfg, extra)
    return cfg


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def save_json(path, obj) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=_json_default)


def _to_builtin(o):
    """Đổi numpy/Path sang kiểu Python thường, GIỮ kiểu khoá (khoá số vẫn là số)."""
    if isinstance(o, dict):
        return {k: _to_builtin(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_to_builtin(v) for v in o]
    if isinstance(o, (np.ndarray, np.generic, Path)):
        return _json_default(o)
    return o


def save_yaml(path, obj, header: str = "") -> None:
    """Ghi dict ra YAML (giữ thứ tự khoá, tiếng Việt không bị mã hoá)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    obj = _to_builtin(obj)                                         # numpy -> kiểu Python thường
    with open(path, "w", encoding="utf-8") as f:
        if header:
            f.write("".join(f"# {line}\n" for line in header.splitlines()))
        yaml.safe_dump(obj, f, allow_unicode=True, sort_keys=False, default_flow_style=None)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
