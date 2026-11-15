# -*- coding: utf-8 -*-
"""LTX-2.3（Lightricks 22B 视频 + 音频，Gemma-3-12B 文本编码器）—— AI Toolkit（可选引擎）。

主模型是单文件（里面带视频 VAE、音频 VAE、声码器），训练要 dev 版（distilled 是蒸馏版）。
文本编码器用 Lightricks/gemma-3-12b-it-qat-q4_0-unquantized 整个文件夹。
训练集放视频 + 同名 .txt（帧数 8n+1，默认 121 帧 = 5 秒 @24fps），视频带音轨时连声音一起练。"""
import json
import os

import paths
from .base import ModelSpec, Slot, F, ParamError, dataset_subsets, estimate_steps

AITK_DIR = os.path.join(paths.ENGINES, "ai-toolkit")


class LTX23(ModelSpec):
    id = "ltx23"
    label = "LTX-2.3"
    subtitle = "Lightricks 22B · 视频 + 音频 · Gemma-3-12B · AI Toolkit"
    engine = "AI Toolkit"
    engine_label = "AI Toolkit"
    engine_note = "可选引擎，第一次用要在「训练器设置 → 可选训练引擎」安装"
    family = "ltx23"
    caption_style = "natural"
    media = "video"
    extra_engine = "ai-toolkit"
    slots = [
        Slot("dit", "主模型（LTX-2.3 dev 单文件）", ["ltx2_dit"], allow_quant=False,
             help="要 dev 版（ltx-2.3-22b-dev.safetensors，约 46 GB）；distilled 是蒸馏版，FP4 / fp8 版不能训练。",
             downloads=[{"label": "LTX-2.3 22B dev", "repo": "Lightricks/LTX-2.3", "file": "ltx-2.3-22b-dev.safetensors", "size_gb": 46.15}]),
    ]
    sample_defaults = {"prompt": "A young woman with long black hair walks along a rainy neon-lit street at night, the camera tracking slowly "
                                 "beside her. Soft rain and distant traffic can be heard.",
                       "negative": "", "width": 768, "height": 512, "steps": 30, "cfg": 4, "seed": 42}

    def accept(self, slot, item):
        n = item["name"].lower()
        return item["kind"] in slot.kinds and not item.get("quant") and "distilled" not in n and "fp4" not in n

    def is_official(self, name):
        return "dev" in name

    def base_label(self, task):
        return "LTX-2.3"

    def params(self):
        return [
            F("gradient_checkpointing", "梯度检查点", "bool", True, "top"),
            F("dataset_dir", "训练集位置", "dir", "", "basic", help="视频（mp4 …）+ 同名 .txt 描述。视频带音轨时声音一起练。"),
            F("output_name", "保存名称", "text", "mylora_ltx23_v1", "basic"),
            F("te_dir", "文本编码器文件夹（Gemma-3-12B）", "dir", "", "basic",
              help="Lightricks/gemma-3-12b-it-qat-q4_0-unquantized 整个文件夹（约 24 GB）。不填就在共享模型库的 text_encoders 里找，再没有就让 AI Toolkit 自己下载。"),
            F("repeats", "每个视频重复次数", "int", 2, "basic", min=1, max=1000),
            F("use_folder_repeats", "沿用文件夹名里的重复次数", "bool", True, "basic"),
            F("steps_mode", "训练长度按", "select", "steps", "basic", options=[["epochs", "轮数"], ["steps", "总步数"]]),
            F("epochs", "训练轮数", "int", 10, "basic", min=1, show_if={"steps_mode": "epochs"}),
            F("max_train_steps", "总步数", "int", 1500, "basic", min=1, show_if={"steps_mode": "steps"}),
            F("save_every_steps", "每多少步保存一次", "int", 250, "basic", min=0, help="0 = 只存最后。"),
            F("batch_size", "单批训练数量", "int", 1, "basic", min=1, max=4),
            F("num_frames", "每段帧数（24 fps，8n+1）", "select", 121, "basic",
              options=[[49, "49 帧（2 秒，省显存）"], [81, "81 帧（3.4 秒）"], [121, "121 帧（5 秒，官方默认）"]]),
            F("resolution", "训练分辨率", "select", 512, "basic", options=[[384, "384（24 GB 推荐）"], [512, "512"], [768, "768（官方默认，显存大）"]]),
            F("do_audio", "连声音一起练", "bool", True, "basic", help="视频有音轨时学声音；素材的声音没价值就关掉。"),
            F("network_dim", "LoRA rank", "int", 32, "basic", min=1, max=256),
            F("network_alpha", "LoRA alpha", "float", 32, "basic", min=0, step=1),
            F("learning_rate", "学习率", "float", 1e-4, "lr", step=1e-5, sci=True),
            F("optimizer_type", "优化器", "select", "adamw8bit", "lr", options=[["adamw8bit", "AdamW8bit（推荐）"], ["adamw", "AdamW"], ["adafactor", "Adafactor"]]),
            F("low_vram", "低显存模式", "bool", True, "adv", "显存 / 速度"),
            F("layer_offload", "主模型分层卸载到内存", "bool", True, "adv", "显存 / 速度", help="24 GB 显卡要开。"),
            F("offload_percent", "卸载比例", "float", 0.7, "adv", "显存 / 速度", step=0.1, min=0.1, max=1, show_if={"layer_offload": True}),
            F("grad_accum", "梯度累积步数", "int", 1, "adv", "训练细节", min=1, max=64),
            F("extra_args", "额外配置（JSON，合并进 process[0]）", "textarea", "", "adv", "其他"),
        ]

    def vram_presets(self):
        return [
            {"id": "24g", "label": "24 GB", "min_gb": 23, "note": "fp8 量化 + 分层卸载 70% + 384 分辨率 + 49 帧；⚠ 加载时要先把 46 GB 主模型读进内存再量化，64 GB 内存的电脑会因为提交内存不够失败，建议 96 GB 以上内存或把页面文件调大",
             "values": {"low_vram": True, "layer_offload": True, "offload_percent": 0.7, "resolution": 384, "num_frames": 49}},
            {"id": "48g", "label": "48 GB+", "min_gb": 46, "note": "fp8 量化，512 分辨率 121 帧",
             "values": {"low_vram": False, "layer_offload": False, "resolution": 512, "num_frames": 121}},
        ]

    def find_te(self, p):
        d = (p.get("te_dir") or "").strip()
        if d:
            return d
        import scanner
        for root, _label in scanner.model_dirs():
            c = os.path.join(root, "text_encoders", "gemma-3-12b-it-qat-q4_0-unquantized")
            if os.path.isfile(os.path.join(c, "config.json")):
                return c
        return "Lightricks/gemma-3-12b-it-qat-q4_0-unquantized"

    def build_steps(self, task, task_dir):
        import extra_engines
        if not extra_engines.installed("ai-toolkit"):
            raise ParamError("LTX-2.3 要用 AI Toolkit 引擎，还没安装：到「训练器设置 → 可选训练引擎」点安装。")
        p = dict(self.defaults())
        p.update(task.get("params") or {})
        m = task.get("models") or {}
        name = p.get("output_name") or "lora"
        subs = dataset_subsets(p.get("dataset_dir"), p.get("repeats") or 1, p.get("use_folder_repeats", True), media="video")
        if not subs:
            raise ParamError("训练集里没有视频。")
        est = estimate_steps(p, subs)
        total = int(p.get("max_train_steps") or 1500) if p.get("steps_mode") == "steps" else int(est["total_steps"]) or 1
        save_every = int(p.get("save_every_steps") or 0) or total
        res = int(p.get("resolution") or 512)
        nf = int(p.get("num_frames") or 121)
        datasets = [{"folder_path": s["dir"], "caption_ext": "txt", "caption_dropout_rate": 0.05, "cache_latents_to_disk": True,
                     "resolution": [res], "num_repeats": int(s["repeats"]), "num_frames": nf, "fps": 24,
                     "do_audio": bool(p.get("do_audio", True)), "do_i2v": False} for s in subs]
        model = {"name_or_path": m.get("dit") or "Lightricks/LTX-2.3/ltx-2.3-22b-dev.safetensors", "arch": "ltx2.3",
                 "te_name_or_path": self.find_te(p), "quantize": True, "qtype": "qfloat8", "quantize_te": True, "qtype_te": "qfloat8",
                 "low_vram": bool(p.get("low_vram", True))}
        if p.get("layer_offload", True):
            model.update(layer_offloading=True, layer_offloading_transformer_percent=float(p.get("offload_percent") or 0.7),
                         layer_offloading_text_encoder_percent=1.0)
        proc = {"type": "sd_trainer", "training_folder": os.path.join(task_dir, "aitk_out"), "device": "cuda:0",
                "network": {"type": "lora", "linear": int(p.get("network_dim") or 32), "linear_alpha": float(p.get("network_alpha") or 32)},
                "save": {"dtype": "bf16", "save_every": save_every, "max_step_saves_to_keep": 1000},
                "datasets": datasets,
                "train": {"batch_size": int(p.get("batch_size") or 1), "steps": total, "gradient_accumulation": int(p.get("grad_accum") or 1),
                          "train_unet": True, "train_text_encoder": False, "gradient_checkpointing": bool(p.get("gradient_checkpointing", True)),
                          "noise_scheduler": "flowmatch", "timestep_type": "weighted", "optimizer": p.get("optimizer_type") or "adamw8bit",
                          "lr": float(p.get("learning_rate") or 1e-4), "dtype": "bf16", "cache_text_embeddings": True, "disable_sampling": True,
                          "audio_loss_multiplier": 1.0},
                "model": model,
                "sample": {"sampler": "flowmatch", "sample_every": 10 ** 9, "width": 768, "height": 512, "num_frames": nf, "fps": 24,
                           "prompts": ["a video"], "neg": "", "seed": 42, "guidance_scale": 4, "sample_steps": 30}}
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
        notes = [f"共 {total} 步，每 {save_every} 步存一次；训练中不出测试视频。"]
        try:
            import ctypes

            class _MS(ctypes.Structure):
                _fields_ = [("l", ctypes.c_ulong), ("load", ctypes.c_ulong), ("phys", ctypes.c_ulonglong), ("aphys", ctypes.c_ulonglong),
                            ("page", ctypes.c_ulonglong), ("apage", ctypes.c_ulonglong), ("v", ctypes.c_ulonglong), ("av", ctypes.c_ulonglong),
                            ("x", ctypes.c_ulonglong)]
            ms = _MS()
            ms.l = ctypes.sizeof(_MS)
            if os.name == "nt" and ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)) and ms.apage / 2 ** 30 < 100:
                notes.append(f"⚠ 现在可用的提交内存只有 {ms.apage / 2 ** 30:.0f} GB：LTX-2.3 加载 + 量化要 90 GB 以上，很可能失败"
                             "（报「CUDA out of memory」但显存其实是空的）。请关掉占内存的程序，或者把系统页面文件调大。")
        except Exception:  # noqa: BLE001
            pass
        return [{"name": "训练（AI Toolkit）", "kind": "train", "cwd": AITK_DIR, "python": extra_engines.env_python("ai-toolkit"),
                 "cmd": [os.path.join(paths.APP, "workers", "aitk_train.py"), os.path.join(AITK_DIR, "run.py"), cf, name,
                         os.path.join(task_dir, "aitk_out"), task["output_dir"], os.path.join(task_dir, "logs")],
                 "env": {"MODELS_PATH": models_dir, "PYTHONUTF8": "1"},
                 "notes": notes}]
