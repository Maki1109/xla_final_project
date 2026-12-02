"""Nhánh B (đối chứng) - Vision AI: ước lượng độ sâu đơn ảnh bằng MiDaS / Depth Anything.

Mô hình được tải qua mạng ở lần chạy đầu tiên (torch.hub hoặc HuggingFace):
    - "midas_small" : torch.hub intel-isl/MiDaS, MiDaS_small (nhẹ, CPU chạy được)
    - "dpt_hybrid"  : torch.hub intel-isl/MiDaS, DPT_Hybrid (cần `pip install timm`)
    - "depth_anything": transformers pipeline, depth-anything/Depth-Anything-V2-Small-hf
                        (cần `pip install transformers`)
Kết quả là độ sâu TƯƠNG ĐỐI (giá trị lớn = gần camera), chuẩn hoá về [0, 1].
"""
from __future__ import annotations

import cv2
import numpy as np

_MODELS = {}


class DepthAIUnavailable(RuntimeError):
    pass


def _load(model):
    if model in _MODELS:
        return _MODELS[model]
    try:
        import torch
    except ImportError as e:
        raise DepthAIUnavailable("Chưa cài PyTorch") from e
    try:
        if model in ("midas_small", "dpt_hybrid", "dpt_large"):
            name = {"midas_small": "MiDaS_small", "dpt_hybrid": "DPT_Hybrid", "dpt_large": "DPT_Large"}[model]
            net = torch.hub.load("intel-isl/MiDaS", name, trust_repo=True)
            tfs = torch.hub.load("intel-isl/MiDaS", "transforms", trust_repo=True)
            tf = tfs.small_transform if model == "midas_small" else tfs.dpt_transform
            net.eval()
            _MODELS[model] = ("midas", net, tf)
        elif model == "depth_anything":
            from transformers import pipeline
            pipe = pipeline("depth-estimation", model="depth-anything/Depth-Anything-V2-Small-hf")
            _MODELS[model] = ("hf", pipe, None)
        else:
            raise ValueError(model)
    except DepthAIUnavailable:
        raise
    except Exception as e:  # mất mạng, thiếu thư viện ...
        raise DepthAIUnavailable(f"Không tải được mô hình {model}: {e}") from e
    return _MODELS[model]


def estimate_depth(bgr, model="midas_small"):
    """Trả về độ sâu tương đối HxW float32 trong [0,1], 1 = gần nhất."""
    kind, net, tf = _load(model)
    import torch
    if kind == "midas":
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        with torch.no_grad():
            pred = net(tf(rgb))
            pred = torch.nn.functional.interpolate(pred.unsqueeze(1), size=rgb.shape[:2],
                                                   mode="bicubic", align_corners=False).squeeze()
        d = pred.cpu().numpy()                       # inverse depth: lớn = gần
    else:
        from PIL import Image
        out = net(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
        d = np.asarray(out["predicted_depth"].squeeze().cpu().numpy(), dtype=np.float32)
        d = cv2.resize(d, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_CUBIC)
    d = d.astype(np.float32)
    lo, hi = np.percentile(d, [1, 99])
    return np.clip((d - lo) / max(hi - lo, 1e-6), 0, 1)


def is_available(model="midas_small") -> tuple[bool, str]:
    try:
        _load(model)
        return True, "ok"
    except DepthAIUnavailable as e:
        return False, str(e)
