# -*- coding: utf-8 -*-
"""Qwen-Image-2.1（7B 单流 DiT + Qwen3-VL-8B + RGBA VAE，生图和编辑是同一个模型）—— DiffSynth-Studio（可选引擎，独立环境）。

musubi-tuner 还不支持 2.1，这里用魔搭官方的 DiffSynth-Studio：examples/qwen_image_21/model_training/train.py，
外面包一层 workers/diffsynth_train.py 打出 kohya 格式的进度、写 TensorBoard、按「保存名称-00000N」存文件。
训练集：生图 = 图片 + 同名 .txt；编辑 = 目标图 + 同名编辑指令，原图放「原图文件夹」或训练集里的 _原图（同名配对）。
训练器把它转成 DiffSynth 要的 metadata.csv / metadata.json。"""
import csv
import glob
import json
import os
import re

import paths
from .base import ModelSpec, Slot, F, ParamError, dataset_subsets, split_args, control_dir_for, control_pairs, IMAGE_EXTS
from .common import override

DS_DIR = os.path.join(paths.ENGINES, "DiffSynth-Studio")
OFFICIAL = "Qwen/Qwen-Image-2.1"


def _shards(first):
    """官方 diffusers 分片：填了第 1 片，找出同一组的全部分片。"""
    m = re.match(r"^(.*-)\d{5}(-of-\d{5}\.safetensors)$", first or "")
    if not m:
        return [first]
    fs = sorted(glob.glob(m.group(1) + "*" + m.group(2)))
    return fs or [first]


class QwenImage21(ModelSpec):
    id = "qwen_image21"
    category = ("general", "edit")
    label = "Qwen-Image-2.1"
    subtitle = "千问 2.1 · 7B · 生图 + 编辑同一个模型 · DiffSynth-Studio"
    engine = "DiffSynth"
    engine_label = "DiffSynth-Studio"
    engine_note = "可选引擎，第一次用要在「训练器设置 → 可选训练引擎」安装（独立环境，约 4.5 GB）"
    family = "qwen_image21"
    caption_style = "natural"
    extra_engine = "diffsynth"
    slots = [
        Slot("dit", "主模型（官方 transformer 第 1 片）", ["qwen_image21_dit"],
             help="官方 Qwen/Qwen-Image-2.1 文件夹里 transformer/diffusion_pytorch_model-00001-of-00002.safetensors，其余分片自动加载。",
             downloads=[{"label": "Qwen-Image-2.1 官方完整文件夹（主模型 + 文本编码器 + VAE，约 33 GB）", "repo": OFFICIAL,
                         "file": "transformer/diffusion_pytorch_model-00001-of-00002.safetensors", "size_gb": 9.97}]),
        Slot("te", "文本编码器（Qwen3-VL-8B，text_encoder 第 1 片）", ["qwen3vl_8b"],
             help="官方文件夹里 text_encoder/model-00001-of-00004.safetensors，其余分片自动加载。"),
        Slot("vae", "VAE（Qwen-Image-2.1 RGBA VAE）", ["qwen_image21_vae"],
             help="官方文件夹里 vae/diffusion_pytorch_model.safetensors。"),
    ]
    sample_defaults = {"prompt": "A young woman with long black hair standing on a city street at dusk, soft natural light.",
                       "negative": "", "width": 1024, "height": 1024, "steps": 30, "cfg": 4.0, "seed": 42}

    def accept(self, slot, item):
        return item["kind"] in slot.kinds and not item.get("quant")

    def score(self, slot_key, item):
        return 10 if "2.1" in item.get("path", "") or "2.1" in item["name"] else 0

    def is_official(self, name):
        return "diffusion_pytorch_model" in name

    def base_label(self, task):
        return "Qwen-Image-2.1"

    def params(self):
        return [
            F("gradient_checkpointing", "梯度检查点", "bool", True, "top", help="一定要开，否则 24 GB 显卡放不下。"),
            F("dataset_dir", "训练集位置", "dir", "", "basic",
              help="生图：图片 + 同名 .txt 描述。编辑：放目标图（修改后）+ 同名 .txt 编辑指令，原图放下面的「原图文件夹」或训练集里的 _原图 子文件夹。"),
            F("output_name", "保存名称", "text", "mylora_qwen_image21_v1", "basic"),
            F("task_mode", "训练什么", "select", "t2i", "basic",
              options=[["t2i", "生图（文生图）"], ["edit", "编辑（原图 → 目标图）"]],
              help="2.1 生图和编辑是同一个模型，练哪种看训练集。"),
            F("control_dir", "原图文件夹", "dir", "", "basic", show_if={"task_mode": "edit"},
              help="和目标图同名的原图；不填就用训练集里的 _原图 子文件夹。"),
            F("repeats", "每张图重复次数", "int", 10, "basic", min=1, max=1000),
            F("use_folder_repeats", "沿用文件夹名里的重复次数", "bool", True, "basic"),
            F("epochs", "训练轮数", "int", 5, "basic", min=1, max=1000),
            F("save_every_n_epochs", "每几轮保存一次", "int", 1, "basic", min=0, max=100, help="0 = 只保存最终结果。"),
            F("batch_size", "单批训练数量", "int", 1, "basic", min=1, max=1, help="DiffSynth 每批固定 1 张，想要更大批量用梯度累积。"),
            F("max_pixels", "训练分辨率（最大像素）", "select", 1048576, "basic",
              options=[[589824, "768×768 面积"], [1048576, "1024×1024 面积（官方示例，推荐）"], [1638400, "1280×1280 面积"],
                       [4194304, "2048×2048 面积（2.1 原生分辨率，显存很大）"]],
              help="超过这个面积的图按比例缩小，宽高取 32 的倍数。"),
            F("network_dim", "LoRA rank", "int", 32, "basic", min=1, max=256),
            F("learning_rate", "学习率", "float", 1e-4, "lr", step=1e-5, sci=True),
            F("lr_warmup_steps", "预热步数", "int", 5, "lr", min=0),
            F("weight_decay", "权重衰减", "float", 0.01, "lr", step=0.01, min=0),
            F("grad_accum", "梯度累积步数", "int", 1, "adv", "训练细节", min=1, max=64),
            F("lora_target_modules", "LoRA 作用的层", "text", "", "adv", "LoRA 结构",
              help="逗号分隔的层名；留空 = 官方默认（推荐）。"),
            F("network_weights", "从已有 LoRA 继续训练", "file", "", "adv", "LoRA 结构"),
            F("vram_mode", "省显存方式", "select", "auto", "adv", "显存 / 速度",
              options=[["auto", "自动（按显存选）"], ["none", "不省（显存 ≥ 40 GB）"], ["fp8", "主模型 / 文本编码器 fp8 存储"],
                       ["offload", "fp8 + 逐层卸载到内存（最省显存，最慢）"]],
              help="7B 主模型 bf16 约 14 GB，加上 Qwen3-VL-8B 约 17 GB；24 GB 显卡要 fp8。"),
            F("gc_offload", "梯度检查点卸载到内存", "bool", False, "adv", "显存 / 速度"),
            F("num_workers", "数据加载线程", "int", 0, "adv", "显存 / 速度", min=0, max=8),
            F("extra_args", "额外命令行参数", "textarea", "", "adv", "其他", help="原样追加给 DiffSynth 的 train.py。"),
        ]

    def vram_presets(self):
        return [
            {"id": "16g", "label": "16 GB", "min_gb": 15.5, "note": "fp8 + 逐层卸载 + 768 面积",
             "values": {"vram_mode": "offload", "max_pixels": 589824, "gradient_checkpointing": True, "gc_offload": True}},
            {"id": "24g", "label": "24 GB", "min_gb": 23, "note": "主模型 / 文本编码器 fp8 存储，1024 面积",
             "values": {"vram_mode": "fp8", "max_pixels": 1048576, "gradient_checkpointing": True, "gc_offload": False}},
            {"id": "48g", "label": "48 GB+", "min_gb": 46, "note": "不省显存（质量最好）",
             "values": {"vram_mode": "none", "max_pixels": 1048576, "gradient_checkpointing": True}},
        ]

    def write_metadata(self, p, task_dir):
        """训练集 → DiffSynth 的 metadata（生图 csv：image,prompt；编辑 json：image,edit_image,prompt）。图片路径写绝对路径。"""
        ext = p.get("caption_extension") or ".txt"
        rows = []
        subsets = dataset_subsets(p.get("dataset_dir"), p.get("repeats") or 1, p.get("use_folder_repeats", True))
        if not subsets:
            raise ParamError("训练集里没有图片。")
        edit = p.get("task_mode") == "edit"
        pairs = {}
        if edit:
            cd = control_dir_for(p)
            if not cd:
                raise ParamError("编辑训练要有原图：填「原图文件夹」，或者在训练集里建 _原图 子文件夹放同名原图。")
            pairs = {t: c for t, c in control_pairs(p.get("dataset_dir"), cd)["pairs"]}
            if not pairs:
                raise ParamError(f"原图文件夹 {cd} 里没有和目标图同名的图片。")
        for s in subsets:
            for fn in sorted(os.listdir(s["dir"])):
                if not fn.lower().endswith(IMAGE_EXTS):
                    continue
                f = os.path.join(s["dir"], fn)
                cap = ""
                cp = os.path.splitext(f)[0] + ext
                if os.path.isfile(cp):
                    cap = open(cp, encoding="utf-8", errors="replace").read().strip()
                row = {"image": f.replace("\\", "/"), "prompt": cap}
                if edit:
                    c = pairs.get(f)
                    if not c:
                        continue
                    row["edit_image"] = [x.replace("\\", "/") for x in c] if len(c) > 1 else c[0].replace("\\", "/")
                rows.extend([row] * int(s["repeats"]))   # 重复次数：直接把这一行写几遍（dataset_repeat 设 1）
        if not rows:
            raise ParamError("没有可训练的样本（编辑训练时目标图都没配上原图）。")
        if edit:
            path = os.path.join(task_dir, "metadata.json")
            json.dump(rows, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
        else:
            path = os.path.join(task_dir, "metadata.csv")
            with open(path, "w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=["image", "prompt"])
                w.writeheader()
                w.writerows(rows)
        return path, len(rows)

    def build_steps(self, task, task_dir):
        import gpu as gpu_mod
        import extra_engines
        if not extra_engines.installed("diffsynth"):
            raise ParamError("Qwen-Image-2.1 要用 DiffSynth-Studio 引擎，还没安装：到「训练器设置 → 可选训练引擎」点安装（独立环境，约 4.5 GB）。")
        p = dict(self.defaults())
        p.update(task.get("params") or {})
        m = task.get("models") or {}
        out_dir = task["output_dir"]
        os.makedirs(out_dir, exist_ok=True)
        meta, n = self.write_metadata(p, task_dir)
        dit, te, vae = _shards(m.get("dit")), _shards(m.get("te")), m.get("vae") or ""
        if not dit[0] or not te[0] or not vae:
            raise ParamError("主模型、文本编码器、VAE 都要选（官方 Qwen/Qwen-Image-2.1 文件夹里的文件）。")
        root = os.path.dirname(os.path.dirname(dit[0]))
        proc = os.path.join(root, "processor")
        mp = json.dumps([dit, te, vae], ensure_ascii=False)
        vm = p.get("vram_mode") or "auto"
        if vm == "auto":
            g = (gpu_mod.info() or {}).get("total_gb") or 24
            vm = "none" if g >= 46 else ("fp8" if g >= 23 else "offload")
        script = os.path.join(DS_DIR, "examples", "qwen_image_21", "model_training", "train.py")
        ds_out = os.path.join(task_dir, "ds_out")
        a = ["--dataset_base_path", "", "--dataset_metadata_path", meta,
             "--max_pixels", str(int(p.get("max_pixels") or 1048576)), "--dataset_repeat", "1",
             "--model_paths", mp, "--learning_rate", str(p.get("learning_rate") or 1e-4),
             "--num_epochs", str(int(p.get("epochs") or 1)), "--remove_prefix_in_ckpt", "pipe.dit.",
             "--output_path", ds_out, "--lora_base_model", "dit", "--lora_target_modules", p.get("lora_target_modules") or "",
             "--lora_rank", str(int(p.get("network_dim") or 32)), "--warm_up_steps", str(int(p.get("lr_warmup_steps") or 0)),
             "--weight_decay", str(p.get("weight_decay") if p.get("weight_decay") is not None else 0.01),
             "--gradient_accumulation_steps", str(int(p.get("grad_accum") or 1)),
             "--dataset_num_workers", str(int(p.get("num_workers") or 0)), "--find_unused_parameters"]
        if os.path.isdir(proc):
            a += ["--processor_path", proc]
        if p.get("task_mode") == "edit":
            a += ["--data_file_keys", "image,edit_image", "--extra_inputs", "edit_image"]
        else:
            a += ["--data_file_keys", "image"]
        if p.get("gradient_checkpointing", True):
            a.append("--use_gradient_checkpointing")
            if p.get("gc_offload"):
                a.append("--use_gradient_checkpointing_offload")
        env = {"PYTHONPATH": DS_DIR, "LORA_DS_BASE": "qwen_image_21"}
        if vm in ("fp8", "offload"):
            env["LORA_DS_FP8"] = "0,1"   # model_paths 里第 0 个（主模型）、第 1 个（文本编码器）用 fp8 存；见 workers/diffsynth_train.py
        if vm == "offload":
            a += ["--enable_model_cpu_offload"]
        if p.get("network_weights"):
            a += ["--lora_checkpoint", p["network_weights"]]
        a += split_args(p.get("extra_args") or "")
        name = p.get("output_name") or "lora"
        cmd = [os.path.join(paths.APP, "workers", "diffsynth_train.py"), script, name, os.path.join(task_dir, "logs"),
               str(int(p.get("save_every_n_epochs") or 0)), out_dir, "--"] + a
        return [{"name": "训练（DiffSynth-Studio）", "kind": "train", "cmd": cmd, "cwd": DS_DIR,
                 "python": extra_engines.env_python("diffsynth"), "env": env,
                 "notes": [f"共 {n} 个样本（重复次数已展开），每批 1 张。"], "info": {"vram_mode": vm}}]
