# -*- coding: utf-8 -*-
"""把 musubi-tuner 存的 LoRA（lora_unet_xxx_yyy）转成 ComfyUI 认的 diffusion_model.xxx.yyy。

musubi 自带的 convert_lora.py 靠「下划线猜层级」，遇到名字本身带下划线的层（Krea 2 的 txtfusion.layerwise_blocks、
FLUX.2 的 img_attn.proj 这类）会转错，ComfyUI 加载时这些层直接丢掉。这里改成读主模型文件里真实的层名逐一对照：
lora_unet_ 后面那串 = 层名把「.」换成「_」，反查回去就是准确的层名。只改键名，权重、alpha、LyCORIS 的键原样保留。

用法：lora_to_comfy.py --input 原 LoRA --output 输出 --model 主模型（diffusers 分片给第 1 片，同目录的其余分片一起读）
"""
import argparse
import glob
import json
import os
import re
import struct
import sys

PREFIXES = ("model.diffusion_model.", "diffusion_model.", "transformer.")


def header_keys(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return [k for k in json.loads(f.read(n).decode("utf-8")) if k != "__metadata__"]


def model_modules(path):
    files = [path]
    m = re.search(r"-\d{5}-of-(\d{5})\.safetensors$", path)
    if m:   # diffusers 分片
        files = sorted(glob.glob(re.sub(r"-\d{5}-of-(\d{5})\.safetensors$", r"-*-of-\1.safetensors", path)))
    mods = {}
    for f in files:
        for k in header_keys(f):
            if not k.endswith(".weight"):
                continue
            name = k[: -len(".weight")]
            for p in PREFIXES:
                if name.startswith(p):
                    name = name[len(p):]
                    break
            mods.setdefault(name.replace(".", "_"), name)
    return mods


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--model", required=True)
    a = ap.parse_args()

    from safetensors import safe_open
    from safetensors.torch import save_file

    mods = model_modules(a.model)
    out, missing, done = {}, set(), set()
    with safe_open(a.input, "pt") as f:
        meta = f.metadata() or {}
        for k in f.keys():
            if not k.startswith("lora_unet_"):
                out[k] = f.get_tensor(k)   # 文本编码器之类的键原样留着
                continue
            mod, _, suf = k[len("lora_unet_"):].partition(".")
            name = mods.get(mod)
            if name is None:
                missing.add(mod)
                continue
            out[f"diffusion_model.{name}.{suf}"] = f.get_tensor(k)
            done.add(name)
    if missing:
        # 只是附带的导出：对不上就不导出，不能让整个训练任务因此变成失败
        print(f"[提示] 有 {len(missing)} 层在主模型里找不到对应的层名，没有导出 ComfyUI 格式（训练出的原格式 LoRA 不受影响，ComfyUI 一般能直接读）：")
        for x in sorted(missing)[:10]:
            print("  ", x)
        return
    save_file(out, a.output, metadata=meta)
    print(f"已导出 ComfyUI 格式：{len(done)} 层全部和主模型的层名对上 → {a.output}")


if __name__ == "__main__":
    main()
