# -*- coding: utf-8 -*-
"""AI 批量改写描述（在训练环境里运行，本地 Qwen3-VL 只用文字能力）。

用法：python rewrite_worker.py <cfg.json>   cfg = {files: [[标签文件, 原文], ...], instruction, vlm: {...}, models_dir}
每条输出一行 @@{json}：{i, n, file, text} 或 {i, n, file, error}。不直接写文件，由界面进程写（方便统一备份 / 撤销）。"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    import tag_worker as tw
    cfg = json.load(open(sys.argv[1], encoding="utf-8"))
    vcfg = dict(cfg.get("vlm") or {}, batch=1, launcher_vlm=cfg.get("launcher_vlm"))
    if not str(vcfg.get("model") or "").startswith("qwen3vl"):
        vcfg["model"] = "qwen3vl8b"
    vlm = tw.VLM(vcfg, cfg["models_dir"])
    torch = vlm.torch
    items = cfg["files"]
    for i, (f, old) in enumerate(items):
        try:
            # raw：触发词 AI 整理等别的用途，instruction 就是完整的问题，不套「改写描述」的外壳
            system = cfg.get("system") or ("You rewrite training captions for image / video generation models. "
                                            "Follow the instruction exactly and output only the rewritten caption.")
            user = cfg["instruction"] if cfg.get("raw") else cfg["instruction"] + "\n\nCaption:\n" + (old or "").strip()
            msgs = [{"role": "system", "content": [{"type": "text", "text": system}]},
                    {"role": "user", "content": [{"type": "text", "text": user}]}]
            text = vlm.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inputs = vlm.proc(text=[text], return_tensors="pt", padding=True).to(vlm.model.device)
            out = vlm._generate(inputs, int(cfg.get("max_tokens") or max(256, int(len(old or "") / 2) + 200)))[0]
            out = out.strip().strip('"').strip()
            if out.lower().startswith("caption:"):
                out = out[8:].strip()
            tw.emit(i=i + 1, n=len(items), file=f, text=out)
        except Exception as e:  # noqa: BLE001
            tw.emit(i=i + 1, n=len(items), file=f, error=str(e))
        torch.cuda.empty_cache()
    tw.emit(stage="done")


if __name__ == "__main__":
    main()
