# -*- coding: utf-8 -*-
"""MiniMax-H3-Image（H3 的 DiT 去掉音频流、蒸馏到 6 步不用 CFG 的图像模型：文生图 + 参考图编辑）—— AI Toolkit（可选引擎）。

和「MiniMax H3 视频模型的单帧图像 LoRA」不是一回事：这是 MiniMax 单独发布的图像模型（Comfy-Org/MiniMax-H3-Image）。
它是步数 + CFG 双蒸馏的，AI Toolkit 训练时挂 ostris 的训练适配器（assistant LoRA，只在训练时生效，出图时自动关掉）。
文本编码器和 H3 视频模型是同一个（Qwen3-VL-32B），已有的直接复用。"""
import json
import os

import paths
from .base import ModelSpec, Slot, F, ParamError, dataset_subsets, estimate_steps, split_args

AITK_DIR = os.path.join(paths.ENGINES, "ai-toolkit")
CF = "Comfy-Org/MiniMax-H3-Image"
ADAPTER = "ostris/minimax_h3_training_adapter/minimax_h3_image_training_adapter_v1.safetensors"


class MiniMaxH3Img(ModelSpec):
    id = "minimax_h3_img"
    category = ("general", "edit")
    label = "MiniMax H3 Image"
    subtitle = "H3 图像模型 · 6 步蒸馏 · 文生图 / 参考图编辑 · AI Toolkit"
    engine = "AI Toolkit"
    engine_label = "AI Toolkit"
    engine_note = "可选引擎，第一次用要在「训练器设置 → 可选训练引擎」安装（独立环境，约 6 GB）"
    family = "minimax_h3_img"
    caption_style = "natural"
    extra_engine = "ai-toolkit"
    slots = [
        Slot("dit", "主模型（MiniMax-H3-Image）", ["minimax_h3_image_dit"], allow_quant=True,
             help="pruned int8 ConvRot 版（约 21 GB）24 GB 显卡可以直接用；bf16 版约 40 GB。",
             downloads=[{"label": "H3-Image pruned int8 ConvRot（推荐）", "repo": CF,
                         "file": "diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors", "size_gb": 20.98},
                        {"label": "H3-Image pruned bf16", "repo": CF, "file": "diffusion_models/minimax_h3_image_pruned_bf16.safetensors",
                         "size_gb": 40.23}]),
        Slot("te", "文本编码器（Qwen3-VL-32B，和 H3 视频模型同一个）", ["qwen3vl_32b"], allow_quant=True,
             downloads=[{"label": "Qwen3-VL-32B nvfp4 AWQ（推荐）", "repo": CF,
                         "file": "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", "size_gb": 15.69}]),
        Slot("vae", "VAE（H3-Image）", ["minimax_h3_image_vae"],
             downloads=[{"label": "MiniMax-H3-Image VAE fp16", "repo": CF, "file": "vae/minimax_h3_image_vae_fp16.safetensors", "size_gb": 1.17}]),
    ]
    sample_defaults = {"prompt": "A young woman with long black hair standing on a rainy neon-lit street at night, detailed, cinematic lighting.",
                       "negative": "", "width": 2048, "height": 2048, "steps": 6, "cfg": 1, "seed": 42}

    def accept(self, slot, item):
        if item["kind"] not in slot.kinds:
            return False
        n = item["name"].lower()
        if item.get("quant"):
            return ("convrot" in n and item.get("qtype") == "int8") or "w4a8" in n or "nvfp4" in n
        return True

    def score(self, slot_key, item):
        n = item["name"].lower()
        return (20 if "int8" in n else 0) + (10 if "nvfp4" in n else 0)

    def is_official(self, name):
        return name.startswith("minimax_h3_image")

    def base_label(self, task):
        return "MiniMax H3 Image"

    def params(self):
        return [
            F("gradient_checkpointing", "梯度检查点", "bool", True, "top"),
            F("dataset_dir", "训练集位置", "dir", "", "basic", help="图片 + 同名 .txt 描述。H3-Image 按原样读提示词，描述要写完整、写细。"),
            F("output_name", "保存名称", "text", "mylora_minimax_h3_img_v1", "basic"),
            F("repeats", "每张图重复次数", "int", 4, "basic", min=1, max=1000),
            F("use_folder_repeats", "沿用文件夹名里的重复次数", "bool", True, "basic"),
            F("steps_mode", "训练长度按", "select", "epochs", "basic", options=[["epochs", "轮数"], ["steps", "总步数"]]),
            F("epochs", "训练轮数", "int", 10, "basic", min=1, max=1000, show_if={"steps_mode": "epochs"}),
            F("max_train_steps", "总步数", "int", 1500, "basic", min=1, show_if={"steps_mode": "steps"}),
            F("save_every_n_epochs", "每几轮保存一次", "int", 2, "basic", min=0, max=100, help="AI Toolkit 按步数存，这里换算成步数。0 = 只存最后。"),
            F("batch_size", "单批训练数量", "int", 1, "basic", min=1, max=8),
            F("resolution", "训练分辨率", "select", 1024, "basic",
              options=[[1024, "1024（3090 推荐）"], [1536, "1536"], [2048, "2048（官方出图 4 MP 起，显存大）"]],
              help="官方出图是 4–20 MP，分辨率低一些训练也能用，只是细节少些。"),
            F("network_dim", "LoRA rank", "int", 16, "basic", min=1, max=256),
            F("network_alpha", "LoRA alpha", "float", 16, "basic", min=0, step=1),
            F("learning_rate", "学习率", "float", 1e-4, "lr", step=1e-5, sci=True),
            F("optimizer_type", "优化器", "select", "adamw8bit", "lr",
              options=[["adamw8bit", "AdamW8bit（推荐）"], ["adamw", "AdamW"], ["adafactor", "Adafactor"], ["prodigy", "Prodigy（学习率填 1）"]]),
            F("use_adapter", "训练时挂训练适配器（推荐）", "bool", True, "adv", "训练细节",
              help="H3-Image 是步数 + CFG 双蒸馏的模型，ostris 的训练适配器只在训练时生效，出图时自动关掉。第一次用会自动下载。"),
            F("caption_dropout", "标签随机丢弃比例", "float", 0.05, "adv", "训练细节", step=0.01, min=0, max=1),
            F("grad_accum", "梯度累积步数", "int", 1, "adv", "训练细节", min=1, max=64),
            F("low_vram", "低显存模式", "bool", True, "adv", "显存 / 速度", help="24 GB 显卡开着；48 GB 以上可以关掉更快。"),
            F("layer_offload", "主模型分层卸载到内存", "bool", True, "adv", "显存 / 速度",
              help="把一部分层放在内存里轮流搬进显卡（AI Toolkit 的 layer offloading）。24 GB 显卡要开，否则 1024 分辨率会显存不足。"),
            F("offload_percent", "卸载比例", "float", 0.5, "adv", "显存 / 速度", step=0.1, min=0.1, max=1, show_if={"layer_offload": True},
              help="0.5 = 一半的层放内存。还显存不足就调大，越大越慢。"),
            F("extra_args", "额外配置（JSON，合并进 process[0]）", "textarea", "", "adv", "其他",
              help='例如 {"train": {"timestep_type": "shift"}}'),
        ]

    def vram_presets(self):
        return [
            {"id": "24g", "label": "24 GB", "min_gb": 23, "note": "int8 主模型 + nvfp4 文本编码器 + 低显存模式，1024",
             "values": {"low_vram": True, "layer_offload": True, "offload_percent": 0.5, "resolution": 1024, "batch_size": 1}},
            {"id": "48g", "label": "48 GB+", "min_gb": 46, "note": "关低显存，1536",
             "values": {"low_vram": False, "layer_offload": False, "resolution": 1536, "batch_size": 1}},
        ]

    def build_steps(self, task, task_dir):
        import extra_engines
        if not extra_engines.installed("ai-toolkit"):
            raise ParamError("MiniMax H3 Image 要用 AI Toolkit 引擎，还没安装：到「训练器设置 → 可选训练引擎」点安装（独立环境，约 6 GB）。")
        p = dict(self.defaults())
        p.update(task.get("params") or {})
        m = task.get("models") or {}
        out_dir = task["output_dir"]
        name = p.get("output_name") or "lora"
        subs = dataset_subsets(p.get("dataset_dir"), p.get("repeats") or 1, p.get("use_folder_repeats", True))
        if not subs:
            raise ParamError("训练集里没有图片。")
        est = estimate_steps(p, subs)
        total = int(est["total_steps"]) or 1
        per_epoch = max(1, int(est["steps_per_epoch"]))
        every = int(p.get("save_every_n_epochs") or 0)
        save_every = per_epoch * every if every > 0 else total
        res = int(p.get("resolution") or 1024)
        datasets = [{"folder_path": s["dir"], "caption_ext": (p.get("caption_extension") or ".txt").lstrip("."),
                     "caption_dropout_rate": float(p.get("caption_dropout") or 0), "cache_latents_to_disk": True,
                     "resolution": [res], "num_repeats": int(s["repeats"])} for s in subs]
        dit, te, vae = m.get("dit") or "", m.get("te") or "", m.get("vae") or ""
        n = os.path.basename(dit).lower()
        model = {"name_or_path": CF, "arch": "minimax_h3_image", "quantize": True,
                 "qtype": "convrotw4a8" if "w4a8" in n else ("convrot8" if "int8" in n or "convrot" in n else "qfloat8"),
                 "quantize_te": True, "qtype_te": "nvfp4" if "nvfp4" in os.path.basename(te).lower() else "convrot8",
                 "low_vram": bool(p.get("low_vram", True)),
                 "model_kwargs": {k: v for k, v in (("dit_path", dit), ("text_encoder_path", te), ("vae_path", vae)) if v}}
        if p.get("layer_offload", True):
            model["layer_offloading"] = True
            model["layer_offloading_transformer_percent"] = float(p.get("offload_percent") or 0.5)
            model["layer_offloading_text_encoder_percent"] = 1.0
        if p.get("use_adapter", True):
            model["assistant_lora_path"] = ADAPTER
        proc = {
            "type": "sd_trainer", "training_folder": os.path.join(task_dir, "aitk_out"), "device": "cuda:0",
            "network": {"type": "lora", "linear": int(p.get("network_dim") or 16), "linear_alpha": float(p.get("network_alpha") or 16),
                        "network_kwargs": {"ignore_if_contains": ["adaln_proj"]}},
            "save": {"dtype": "bf16", "save_every": int(save_every), "max_step_saves_to_keep": 1000},
            "datasets": datasets,
            "train": {"batch_size": int(p.get("batch_size") or 1), "steps": total, "gradient_accumulation": int(p.get("grad_accum") or 1),
                      "train_unet": True, "train_text_encoder": False, "gradient_checkpointing": bool(p.get("gradient_checkpointing", True)),
                      "noise_scheduler": "flowmatch", "optimizer": p.get("optimizer_type") or "adamw8bit",
                      "lr": float(p.get("learning_rate") or 1e-4), "dtype": "bf16", "cache_text_embeddings": True, "disable_sampling": True},
            "model": model,
            "sample": {"sampler": "flowmatch", "sample_every": 10 ** 9, "width": 2048, "height": 2048, "prompts": ["a photo"], "neg": "",
                       "seed": 42, "guidance_scale": 1, "sample_steps": 6},
        }
        if (p.get("extra_args") or "").strip():
            try:
                extra = json.loads(p["extra_args"])
            except ValueError as e:
                raise ParamError(f"「额外配置」不是合法的 JSON：{e}")
            for k, v in extra.items():
                if isinstance(v, dict) and isinstance(proc.get(k), dict):
                    proc[k].update(v)
                else:
                    proc[k] = v
        cfg = {"job": "extension", "config": {"name": name, "process": [proc]}, "meta": {"name": name, "version": "1.0"}}
        cf = os.path.join(task_dir, "aitk_config.json")
        json.dump(cfg, open(cf, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        models_dir = os.path.join(paths.ROOT, "models", "aitk")
        os.makedirs(models_dir, exist_ok=True)
        return [{"name": "训练（AI Toolkit）", "kind": "train", "cwd": AITK_DIR, "python": extra_engines.env_python("ai-toolkit"),
                 "cmd": [os.path.join(paths.APP, "workers", "aitk_train.py"), os.path.join(AITK_DIR, "run.py"), cf, name,
                         os.path.join(task_dir, "aitk_out"), out_dir, os.path.join(task_dir, "logs")],
                 "env": {"MODELS_PATH": models_dir, "PYTHONUTF8": "1"},
                 "notes": [f"共 {total} 步，每 {save_every} 步存一次；训练中不出测试图（H3-Image 出图要 4 MP 以上，太慢）。"]}]
