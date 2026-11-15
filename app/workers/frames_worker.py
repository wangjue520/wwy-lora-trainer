# -*- coding: utf-8 -*-
"""给 API 视频反推抽帧：每个视频均匀抽 n 帧存成 jpg。参数：list.json {files, n, out}，结果写 out/result.json。"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import media_caption as mc   # noqa: E402


def main():
    cfg = json.load(open(sys.argv[1], encoding="utf-8"))
    res = {}
    for i, f in enumerate(cfg["files"]):
        try:
            info = mc.probe(f)
            fr, _, _ = mc.frames(f, fps=max(0.2, cfg["n"] / max(0.5, info["duration"])), max_frames=cfg["n"], max_pixels=768 * 768)
            paths = []
            for k, im in enumerate(fr):
                p = os.path.join(cfg["out"], f"{i:05d}_{k:02d}.jpg")
                im.save(p, quality=90)
                paths.append(p)
            res[f] = paths
        except Exception as e:  # noqa: BLE001
            print(f"[抽帧失败] {f}：{e}", flush=True)
    json.dump(res, open(os.path.join(cfg["out"], "result.json"), "w", encoding="utf-8"), ensure_ascii=False)


if __name__ == "__main__":
    main()
