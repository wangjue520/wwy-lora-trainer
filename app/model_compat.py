# -*- coding: utf-8 -*-
"""识别可以在训练前还原的 FP8 文件。模型选择与训练队列共用此检查。"""
import json
import os
import re
import struct

import safetensors_meta as stm

FP8 = {"F8_E4M3", "F8_E5M2"}
PREVIEW_SLOTS = {"sample_dit", "turbo"}


def fp8_layout(path):
    """返回 (张量表, 缩放映射, 辅助键, 数据起点, 预计字节数)。"""
    if re.search(r"-\d+-of-\d+\.safetensors$", os.fspath(path), re.I):
        raise ValueError("暂不支持还原分片 FP8，请用完整的 BF16／FP16 分片或单文件。")
    header, error = stm.read_header(path)
    if error:
        raise ValueError(error)
    tensors = {k: v for k, v in header.items() if k != "__metadata__"}
    fp8 = {k for k, v in tensors.items() if v["dtype"] in FP8}
    if not fp8:
        raise ValueError("文件没有可还原的 E4M3／E5M2 权重。")
    scales, auxiliary = {}, set()
    metadata = header.get("__metadata__", {})
    declared = json.loads(metadata["_quantization_metadata"])["layers"] if "_quantization_metadata" in metadata else {}
    if not isinstance(declared, dict):
        raise ValueError("文件的量化元数据格式不正确。")
    formats = {"F8_E4M3": "float8_e4m3fn", "F8_E5M2": "float8_e5m2"}
    for layer, detail in declared.items():
        key = layer + ".weight"
        if key not in fp8 or not isinstance(detail, dict) or detail.get("format") != formats[tensors[key]["dtype"]] or detail.get("convrot"):
            raise ValueError(f"{layer} 使用当前无法还原的量化格式。")
    with open(path, "rb") as f:
        start = 8 + struct.unpack("<Q", f.read(8))[0]
        for key in fp8:
            base = key[:-7] if key.endswith(".weight") else key
            names = [base + "." + suffix for suffix in ("weight_scale", "scale_weight") if base + "." + suffix in tensors]
            if len(names) > 1:
                raise ValueError(f"{key} 有多份缩放数据，无法确定该用哪一份。")
            scale = names[0] if names else None
            if scale:
                if tensors[scale]["shape"] not in ([], [1], [1, 1]) or tensors[scale]["dtype"] not in ("F32", "BF16", "F16"):
                    raise ValueError(f"{scale} 使用非标准标量缩放。块量化或逐通道缩放需要原引擎支持。")
                scales[key] = scale
                auxiliary.add(scale)
            if base in declared and not scale:
                raise ValueError(f"{key} 缺少量化元数据中声明的缩放张量。")
            marker = base + ".comfy_quant"
            if marker in tensors:
                lo, hi = tensors[marker]["data_offsets"]
                if not scale or tensors[marker]["dtype"] != "U8" or not 0 < hi - lo <= 4096:
                    raise ValueError(f"{key} 的量化说明或缩放数据不完整。")
                f.seek(start + lo)
                data = json.loads(f.read(hi - lo))
                if not isinstance(data, dict) or data.get("format") != formats[tensors[key]["dtype"]] or data.get("convrot"):
                    raise ValueError(f"{key} 使用当前无法还原的 ComfyUI 量化格式。")
                auxiliary.add(marker)
            # input_scale 只用于量化推理的激活，浮点权重不需要它。
            auxiliary.update(base + "." + name for name in ("input_scale", "scale_input")
                             if base + "." + name in tensors)
    for key, value in tensors.items():
        if key in auxiliary or key in fp8:
            continue
        if stm._strip(key) == "scaled_fp8" and value["shape"] in ([0], [1], [2]):
            auxiliary.add(key)
        elif (value["dtype"] in stm.QUANT_DTYPES or key.endswith(
                (".comfy_quant", ".weight_scale", ".scale_weight", ".input_scale", ".scale_input", ".weight_scale_inv", ".scale_inv"))):
            raise ValueError(f"{key} 包含其它量化数据，无法安全还原为 BF16。")
    size = 0
    for key, value in tensors.items():
        if key not in auxiliary:
            lo, hi = value["data_offsets"]
            size += (hi - lo) * (2 if key in fp8 else 1)
    return header, scales, auxiliary, start, size


def assess(spec, slot, item, path, engine_preview=False):
    """模型仍可选。已知会失败的格式在开训前阻止，能还原的格式自动安排转换。"""
    status = spec.selection_status(slot, item)
    if (status in ("recommended", "blocked") or not item.get("quant")
            or (slot.key in PREVIEW_SLOTS and not engine_preview)):
        return "", "", 0
    if item.get("qtype") != "fp8":
        return "error", "当前引擎没有接受这种预量化格式。请换成该槽位支持的原版模型或量化格式。", 0
    try:
        size = fp8_layout(path)[-1]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return "error", f"无法还原 FP8 文件：{exc} 请改用该槽位兼容的 BF16／FP16 权重。", 0
    return "convert", f"开训前会生成约 {size / 1e9:.2f} GB 的临时 BF16 权重。原文件会保留。", size
