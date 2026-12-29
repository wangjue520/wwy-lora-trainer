# -*- coding: utf-8 -*-
"""训练自动预览的按提示词底模选择。"""
import json
import os
from pathlib import Path

import paths
import safetensors_meta as stm
import scanner
from models.base import write_atomic


KINDS = {"anima": "anima_dit", "anima29": "anima29_dit", "moss": "moss_dit", "krea2": "krea2_dit"}


def candidates(model_type):
    kind = KINDS.get(model_type)
    if not kind:
        return []
    return [{"path": item["path"], "name": item["name"]}
            for item in scanner.list_models() if item.get("kind") == kind]


def _runtime():
    for root, py in scanner.comfy_runtimes():
        if (Path(root) / "comfy" / "sd.py").is_file():
            return root, py
    raise ValueError("找不到带 Python 环境的本地 ComfyUI，无法用自选底模出图")


def config_path(task_dir):
    return os.path.join(task_dir, "sample_comparison.json")


def selected(prompts):
    return prompts[1].get("sample_dit") if len(prompts) > 1 else None


def live_ready(task, prompts):
    """整组换模由引擎启动参数决定。普通预览可以在开训后加一张对照图。"""
    smp = task.get("sample") or {}
    return bool(task["model_type"] in KINDS and smp.get("enabled")
                and any((p.get("prompt") or "").strip() for p in prompts)
                and not (smp.get("use_turbo") or (
                    task["model_type"] == "moss" and (task.get("models") or {}).get("sample_dit"))))


def make_config(task, prompts):
    kind = KINDS.get(task["model_type"])
    model = selected(prompts)
    if not model:
        return {}
    if not kind:
        raise ValueError("这个训练引擎不支持第 2 条自选底模")
    if not all((p.get("prompt") or "").strip() for p in prompts[:2]):
        raise ValueError("选择第 2 条的底模后，请填写第 1 条和第 2 条提示词")
    if not isinstance(model, str) or not os.path.isfile(model) or stm.classify(model)["kind"] != kind:
        raise ValueError("第 2 条的出图底模不存在或与训练模型架构不匹配")
    if os.path.normcase(os.path.realpath(model)) == os.path.normcase(os.path.realpath((task.get("models") or {}).get("dit") or ".")):
        raise ValueError("第 2 条请选另一个同架构底模。两条都用训练底模时，选择「沿用预览底模」即可。")
    original = task.get("models") or {}
    if not all(os.path.isfile(original.get(k) or "") for k in ("te", "vae")):
        raise ValueError("找不到该任务的文本编码器或 VAE，无法用自选底模出图")
    comfy, py = _runtime()
    return {"dit": model, "kind": kind, "te": original["te"], "vae": original["vae"],
            "comfy": comfy, "python": py, "worker": os.path.join(paths.APP, "workers", "post_preview_worker.py")}


def save_config(task_dir, config):
    return write_atomic(config_path(task_dir), json.dumps(config, ensure_ascii=False))
