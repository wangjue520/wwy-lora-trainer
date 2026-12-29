# -*- coding: utf-8 -*-
"""在训练引擎的测试点，用同一时刻的 LoRA 生成第 2 条对照图。"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from uuid import uuid4


def try_sample(accelerator, args, prompt, epoch, steps, save_dir):
    config_file = os.environ.get("LORA_SAMPLE_COMPARISON")
    if not config_file or prompt.get("enum", 0) != 1:
        return False
    try:
        config = json.loads(Path(config_file).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        print(f"[lora] 读取测试底模失败：{exc}", flush=True)
        return False
    if not config:
        return False
    model = Path(config["dit"]).name
    print(f"[lora] 第 2 条测试图 · {model}", flush=True)
    try:
        _render(config, accelerator, args, prompt, epoch, steps, Path(save_dir))
    except Exception as exc:
        print(f"[lora] 第 2 条对照图失败，训练继续：{exc}", flush=True)
    else:
        print("[lora] 第 2 条对照图已保存", flush=True)
    return True


def _render(config, accelerator, args, prompt, epoch, steps, save_dir):
    import torch

    save_dir.mkdir(parents=True, exist_ok=True)
    temp = save_dir / f"comparison-{uuid4().hex}"
    temp.mkdir()
    try:
        lora = None
        if steps is None or steps > 0:
            networks = {id(m): m for m in map(accelerator.unwrap_model, accelerator._models)
                        if callable(getattr(m, "save_weights", None))}
            if len(networks) != 1:
                raise RuntimeError("没找到唯一的训练 LoRA，跳过对照图")
            lora = temp / "live.safetensors"
            next(iter(networks.values())).save_weights(str(lora), None, {})

        row = {"slot": 2, "dit": config["dit"], "prompt": prompt["prompt"],
               "negative": prompt.get("negative_prompt") or "",
               "width": int(prompt.get("width", 1024)), "height": int(prompt.get("height", 1024)),
               "steps": int(prompt.get("sample_steps", 28)),
               "cfg": float(prompt.get("cfg_scale", prompt.get("scale", 4))),
               "seed": int(prompt.get("seed") or 0)}
        request = temp / "request.json"
        request.write_text(json.dumps({**config, "lora": str(lora) if lora else None, "rows": [row],
                                       "during_training": True}, ensure_ascii=False), encoding="utf-8")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        env = dict(os.environ, PYTHONUTF8="1", TMPDIR=str(temp), TEMP=str(temp), TMP=str(temp))
        env.pop("PYTHONPATH", None)
        if accelerator.device.type == "cuda" and accelerator.device.index is not None:
            visible = env.get("CUDA_VISIBLE_DEVICES", "").split(",")
            index = accelerator.device.index
            if visible != [""] and index < len(visible):
                env["CUDA_VISIBLE_DEVICES"] = visible[index]
        rc = subprocess.run([config["python"], "-s", "-X", "faulthandler", config["worker"], str(request)],
                            cwd=config["comfy"], env=env, stdin=subprocess.DEVNULL,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), timeout=900).returncode
        if rc:
            raise RuntimeError(f"出图进程退出（{rc}），详情见上方日志")
        num = f"e{epoch:06d}" if epoch is not None else f"{steps:06d}"
        stamp = time.strftime("%Y%m%d%H%M%S")
        name = f"{args.output_name or 'lora'}_{num}_01_{stamp}_{row['seed']}.png"
        # 原图库按这个文件名归入同一个轮次／步数列的第 2 行。
        (temp / "2.png").replace(save_dir / name)
    finally:
        try:
            shutil.rmtree(temp)
        except OSError as exc:
            print(f"[lora] 无法清理对照图的临时目录 {temp}：{exc}", flush=True)
