# -*- coding: utf-8 -*-
"""批量生成缩略图（在训练环境里运行，需要 Pillow）。

用法：python thumbs.py <任务.json>   任务 = [[原图, 缩略图, 边长], ...]
每完成一张输出一行「OK <缩略图>」，界面进程据此知道哪些已就绪。"""
import json
import os
import sys

from PIL import Image, ImageOps

Image.MAX_IMAGE_PIXELS = None
VIDEO_EXTS = (".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v", ".flv", ".wmv", ".mpg", ".mpeg")


def video_frame(src):
    """视频缩略图：取第 1 秒左右的一帧（片头常是黑屏）。"""
    import av
    with av.open(src) as c:
        v = c.streams.video[0]
        dur = float(c.duration / 1e6) if c.duration else 0
        if dur > 2:
            c.seek(int(min(1.0, dur / 3) * 1e6), any_frame=False, backward=True)
        for fr in c.decode(v):
            return fr.to_image()
    raise RuntimeError("解码不出画面")


for src, dst, size in json.load(open(sys.argv[1], encoding="utf-8")):
    try:
        if os.path.isfile(dst):
            print("OK " + dst, flush=True)
            continue
        if src.lower().endswith(VIDEO_EXTS):
            im = video_frame(src)
        else:
            im = Image.open(src)
            im.draft("RGB", (size * 2, size * 2))   # JPEG 直接按小尺寸解码，快很多
            im = ImageOps.exif_transpose(im)
        im.thumbnail((size, size), Image.LANCZOS)
        if im.mode not in ("RGB", "L"):
            bg = Image.new("RGB", im.size, (255, 255, 255))
            im = im.convert("RGBA")
            bg.paste(im, mask=im.split()[-1])
            im = bg
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        tmp = dst + ".tmp"
        im.convert("RGB").save(tmp, "JPEG", quality=85)
        os.replace(tmp, dst)
        print("OK " + dst, flush=True)
    except Exception as e:  # 坏图不影响其他图
        print(f"FAIL {src} {e}", flush=True)
