# -*- coding: utf-8 -*-
"""编辑模型训练集：从目标图（完成品）自动造出「原图」，存到训练集的 _原图 子文件夹（同名）。

  gray     灰度（练上色）
  lineart  线稿（练线稿上色）：边缘检测 + 反色，黑线白底
  blur     高斯模糊（练去模糊 / 清晰化）
  mosaic   打马赛克（练去码）：整张图按块平均
  lowres   缩小再放大（练超分 / 修复）
  jpeg     重度 JPEG 压缩（练去压缩痕迹）

用法：python make_controls.py <cfg.json>   cfg = {files, out_dir, mode, strength(0–1)}
每张图输出一行 @@{json} 进度。"""
import json
import os
import sys

import numpy as np
from PIL import Image, ImageFilter, ImageOps

Image.MAX_IMAGE_PIXELS = None


def emit(**kw):
    print("@@" + json.dumps(kw, ensure_ascii=False), flush=True)


def make(im, mode, s):
    im = ImageOps.exif_transpose(im).convert("RGB")
    w, h = im.size
    if mode == "gray":
        return ImageOps.grayscale(im).convert("RGB")
    if mode == "lineart":
        import cv2
        # 颜色减淡素描：灰度 ÷ 反色模糊，大块明暗被抵消，只留下轮廓线；再按强度二值化（强度越大线越多）
        g = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2GRAY).astype(np.float32)
        k = max(3, int(min(w, h) / 100) | 1)
        blur = cv2.GaussianBlur(255 - g, (k * 2 + 1, k * 2 + 1), 0)
        sk = np.clip(g * 255.0 / np.maximum(1.0, 255.0 - blur), 0, 255)
        th = 235 - 40 * s
        line = np.where(sk < th, 0, 255).astype(np.uint8)
        line = cv2.medianBlur(line, 3)   # 去掉零星噪点
        return Image.fromarray(line).convert("RGB")
    if mode == "blur":
        return im.filter(ImageFilter.GaussianBlur(radius=max(1.0, min(w, h) * 0.004 + 12 * s)))
    if mode == "mosaic":
        block = max(4, int(min(w, h) * (0.01 + 0.04 * s)))
        small = im.resize((max(1, w // block), max(1, h // block)), Image.BILINEAR)
        return small.resize((w, h), Image.NEAREST)
    if mode == "lowres":
        f = 2 + int(6 * s)
        return im.resize((max(8, w // f), max(8, h // f)), Image.BICUBIC).resize((w, h), Image.BICUBIC)
    if mode == "jpeg":
        import io
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=max(3, int(30 - 25 * s)))
        buf.seek(0)
        return Image.open(buf).convert("RGB")
    raise ValueError(f"未知的方式：{mode}")


def main():
    cfg = json.load(open(sys.argv[1], encoding="utf-8"))
    out = cfg["out_dir"]
    os.makedirs(out, exist_ok=True)
    files, mode, s = cfg["files"], cfg["mode"], float(cfg.get("strength", 0.5))
    for i, f in enumerate(files):
        try:
            dst = os.path.join(out, os.path.splitext(os.path.basename(f))[0] + ".png")
            if cfg.get("skip_existing") and os.path.isfile(dst):
                emit(i=i + 1, n=len(files), file=f, skipped=True)
                continue
            make(Image.open(f), mode, s).save(dst)
            emit(i=i + 1, n=len(files), file=f, made=dst)
        except Exception as e:  # noqa: BLE001
            emit(i=i + 1, n=len(files), file=f, error=str(e))
    emit(stage="done")


if __name__ == "__main__":
    main()
