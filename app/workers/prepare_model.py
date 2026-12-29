# -*- coding: utf-8 -*-
"""按张量还原 FP8，避免将整个模型同时放进内存。"""
import json
import math
import os
from pathlib import Path
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model_compat import FP8, fp8_layout


def convert(source, target):
    import torch
    from safetensors import safe_open

    header, scales, auxiliary, start, _ = fp8_layout(source)
    output = {"__metadata__": {k: v for k, v in header.pop("__metadata__", {}).items()
                                if k not in ("quantization", "quantization_config", "_quantization_metadata")}}
    offset = 0
    for key, tensor in header.items():
        if key in auxiliary:
            continue
        lo, hi = tensor["data_offsets"]
        fp8 = tensor["dtype"] in FP8
        if fp8 and math.prod(tensor["shape"]) != hi - lo:
            raise ValueError(f"{key} 的 FP8 权重长度与形状不符")
        length = (hi - lo) * (2 if fp8 else 1)
        output[key] = dict(tensor, dtype="BF16" if fp8 else tensor["dtype"], data_offsets=[offset, offset + length])
        offset += length
    raw = json.dumps(output, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    raw += b" " * (-len(raw) % 8)
    partial = target + ".part"
    try:
        with safe_open(source, framework="pt", device="cpu") as reader, open(source, "rb") as src, open(partial, "xb") as out:
            out.write(struct.pack("<Q", len(raw)))
            out.write(raw)
            for key in output:
                if key == "__metadata__":
                    continue
                tensor = header[key]
                if tensor["dtype"] in FP8:
                    weight = reader.get_tensor(key)
                    if key in scales:
                        scale = reader.get_tensor(scales[key]).float().item()
                        if not math.isfinite(scale) or scale <= 0:
                            raise ValueError(f"{key} 的缩放值无效")
                        weight = weight.float().mul_(scale)
                    out.write(memoryview(weight.to(torch.bfloat16).contiguous().view(-1).view(torch.uint8).numpy()))
                else:
                    lo, hi = tensor["data_offsets"]
                    src.seek(start + lo)
                    remaining = hi - lo
                    while remaining:
                        chunk = src.read(min(8 * 1024 * 1024, remaining))
                        if not chunk:
                            raise ValueError(f"{key} 在转换过程中被截断")
                        out.write(chunk)
                        remaining -= len(chunk)
        os.replace(partial, target)
    finally:
        Path(partial).unlink(missing_ok=True)


def probe(precision, check_fp8):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("训练环境无法使用 CUDA。请检查 NVIDIA 驱动和训练环境里的 PyTorch。")
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    for idx in range(torch.cuda.device_count()):
        with torch.cuda.device(idx):
            weight = torch.ones((32, 32), device="cuda", dtype=dtype)
            if check_fp8:
                weight = weight.to(torch.float8_e4m3fn).to(dtype)
            (weight @ weight).sum().item()
            print(f"{torch.cuda.get_device_name(idx)}：{precision.upper()} 矩阵计算"
                  + ("和 FP8 存储转换通过" if check_fp8 else "通过"), flush=True)


if __name__ == "__main__":
    try:
        if sys.argv[1] == "probe":
            probe(sys.argv[2], sys.argv[3] == "1")
        else:
            convert(*sys.argv[2:])
    except (RuntimeError, OSError, ValueError, AttributeError) as exc:
        sys.exit(f"开训前的精度／权重检查失败：{exc}")
