# -*- coding: utf-8 -*-
"""Qwen-Image（20B MMDiT + Qwen2.5-VL-7B + Qwen-Image VAE）生图 / Qwen-Image-Edit（Edit、2509、2511）编辑 —— kohya-ss musubi-tuner。

编辑模型的训练集：目标图（修改后的图）+ 同名标签放训练集里，原图（修改前）放「原图文件夹」，按文件名配对；
2509 / 2511 支持多张原图，按 名字_0 / 名字_1 … 命名。"""
import json
import os
import re

import paths
from .base import ModelSpec, Slot, F, ParamError, dataset_subsets, q, split_args, write_atomic, control_dir_for, control_pairs
from .common import common_fields, insert_after, override, drop, common_args, common_network_args, optimizer_name, SCHEDULERS, \
    scheduler_name, resolution_wh, lycoris_fields, network_module, lycoris_args
from .krea2 import OPTIMIZERS

MUSUBI_SRC = os.path.join(paths.MUSUBI, "src", "musubi_tuner")
CF_GEN = "Comfy-Org/Qwen-Image_ComfyUI"
CF_EDIT = "Comfy-Org/Qwen-Image-Edit_ComfyUI"
MAX_SWAP = 58   # 60 块

TE_SLOT = Slot("te", "文本编码器（Qwen2.5-VL-7B）", ["qwen25vl_7b"],
               help="bf16 单文件，或官方 diffusers 文件夹 text_encoder 里的第 1 片（其余分片自动加载）。fp8_scaled 版不能用。",
               downloads=[{"label": "Qwen2.5-VL-7B bf16", "repo": CF_GEN, "file": "split_files/text_encoders/qwen_2.5_vl_7b.safetensors",
                           "size_gb": 16.58}])
VAE_SLOT = Slot("vae", "VAE（Qwen-Image VAE）", ["qwen_image_vae", "wan_vae"],
                downloads=[{"label": "Qwen-Image VAE", "repo": CF_GEN, "file": "split_files/vae/qwen_image_vae.safetensors", "size_gb": 0.25}])


class _QwenBase(ModelSpec):
    engine = "musubi-tuner"
    caption_style = "natural"
    versions = ()      # 这个规格接受的主模型版本（safetensors_meta._qwen_image_version）

    def _version(self, path):
        import safetensors_meta as stm
        try:
            return stm.classify(path).get("qwen_version") or "original"
        except Exception:  # noqa: BLE001
            return "original"

    def accept(self, slot, item):
        if item["kind"] not in slot.kinds:
            return False
        if item.get("quant"):
            return False   # musubi 不能读 fp8_scaled / fp8_e4m3fn 版；显存不够用「主模型量化」现场转 fp8
        n = item["name"].lower()
        if slot.key == "dit":
            if re.search(r"lightning|turbo|distill|[-_]\d+steps?", n):
                return False
            v = item.get("qwen_version") or (self._version(item["path"]) if item.get("path") else "")
            return (v or "original") in self.versions
        return True

    def score(self, slot_key, item):
        n = item["name"].lower()
        s = 0
        if slot_key == "dit":
            s += 20 if "bf16" in n else 0
            s += 10 if "/" not in item["name"] else 0     # 单文件优先于 diffusers 分片
        if slot_key == "vae" and item["kind"] == "qwen_image_vae":
            s += 30
        return s

    def is_official(self, name):
        return name.startswith("qwen_image") or "diffusion_pytorch_model" in name

    def _fields(self, d):
        f = common_fields(d, optimizers=OPTIMIZERS, schedulers=SCHEDULERS[:-1] + [["rex", "rex · REX 衰减"], SCHEDULERS[-1]],
                          timesteps=[["qwen_shift", "qwen_shift（按分辨率自动 shift，和推理一致，推荐）"], ["shift", "shift（固定 shift）"],
                                     ["sigmoid", "sigmoid"], ["uniform", "uniform"], ["logsnr", "logsnr"]])
        override(f, "discrete_flow_shift", default=2.2, help="官方 1328×1328 推理约 2.2，比别的模型低。")
        override(f, "blocks_to_swap", max=MAX_SWAP, help=f"把部分模型块放到内存里轮换，最多 {MAX_SWAP}（共 60 块）。超过 45 内存占用会明显变大，建议 64 GB 内存。")
        override(f, "attn_mode", options=[["sdpa", "torch SDPA（默认，最稳）"], ["xformers", "xformers"], ["flash_attn", "flash-attn"],
                                          ["sage_attn", "SageAttention"]], default="sdpa")
        override(f, "resolution", options=[[512, "512"], [768, "768"], [1024, "1024（推荐）"], [1328, "1328（官方）"], ["custom", "自定义宽×高"]])
        override(f, "export_comfy", default=True)
        f = drop(f, "cache_latents_to_disk")
        f = insert_after(f, "blocks_to_swap", [
            F("quant", "主模型量化", "select", "auto", "adv", "显存 / 速度",
              options=[["auto", "自动（48 GB 以下用 fp8）"], ["none", "不量化 bf16（约 42 GB 显存）"], ["fp8", "fp8 scaled（约 30 GB → 配块交换）"]],
              help="20B 模型 bf16 就有 41 GB，24 GB 显卡必须量化 + 块交换。量化只作用于主干，LoRA 本身仍是 bf16。"),
            F("fp8_vl", "文本编码器 fp8（16 GB 以下显卡）", "bool", False, "adv", "显存 / 速度",
              help="缓存文本编码时 Qwen2.5-VL 用 fp8，显存小于 16 GB 时打开。"),
            F("gc_cpu_offload", "梯度检查点卸载到内存", "bool", False, "adv", "显存 / 速度"),
            F("disable_numpy_memmap", "不用内存映射读模型", "bool", False, "adv", "显存 / 速度",
              help="多占内存，但有时读模型快很多（模型放在机械硬盘上时试试）。"),
        ])
        return f

    def vram_presets(self):
        return [
            {"id": "12g", "label": "12 GB", "min_gb": 11.5, "note": "fp8 + 块交换 45 + 文本编码器 fp8；内存要 64 GB",
             "values": {"quant": "fp8", "blocks_to_swap": 45, "fp8_vl": True, "resolution": 768, "batch_size": 1,
                        "gradient_checkpointing": True, "gc_cpu_offload": True, "num_workers": 1}},
            {"id": "16g", "label": "16 GB", "min_gb": 15.5, "note": "fp8 + 块交换 32",
             "values": {"quant": "fp8", "blocks_to_swap": 32, "fp8_vl": False, "resolution": 1024, "batch_size": 1,
                        "gradient_checkpointing": True, "gc_cpu_offload": False, "num_workers": 2}},
            {"id": "24g", "label": "24 GB", "min_gb": 23, "note": "fp8 + 块交换 16（官方实测 1024 约 24 GB）",
             "values": {"quant": "fp8", "blocks_to_swap": 16, "fp8_vl": False, "resolution": 1024, "batch_size": 1,
                        "gradient_checkpointing": True, "gc_cpu_offload": False, "num_workers": 2}},
            {"id": "32g", "label": "32 GB", "min_gb": 31, "note": "fp8 不交换",
             "values": {"quant": "fp8", "blocks_to_swap": 0, "resolution": 1024, "batch_size": 1, "gradient_checkpointing": True,
                        "num_workers": 2}},
            {"id": "48g", "label": "48 GB+", "min_gb": 46, "note": "不量化 bf16（质量最好）",
             "values": {"quant": "none", "blocks_to_swap": 0, "resolution": 1024, "batch_size": 1, "gradient_checkpointing": True,
                        "num_workers": 4}},
        ]

    def model_version(self, p, m):
        v = p.get("model_version") or "auto"
        if v != "auto":
            return v
        return self._version(m.get("dit") or "")

    def extra_dataset(self, p, i, s):
        return []

    def check_dataset(self, p):
        pass

    def build_steps(self, task, task_dir):
        import gpu as gpu_mod
        p = dict(self.defaults())
        p.update(task.get("params") or {})
        m = task.get("models") or {}
        out_dir = task["output_dir"]
        rw, rh = resolution_wh(p)
        cache_dir = os.path.join(task_dir, "cache")
        ver = self.model_version(p, m)
        if ver not in self.versions:
            raise ParamError(f"选的主模型是 Qwen-Image「{ver}」，不是{self.label}能用的版本。请到「模型设置」换主模型，"
                             f"或者在「高级参数 → 模型版本」里手动指定。")
        self.check_dataset(p)
        subsets = dataset_subsets(p.get("dataset_dir"), p.get("repeats") or 1, p.get("use_folder_repeats", True))
        lines = ["[general]", f"resolution = [{rw}, {rh}]", f"caption_extension = {q(p.get('caption_extension') or '.txt')}",
                 f"batch_size = {int(p.get('batch_size') or 1)}",
                 f"enable_bucket = {str(bool(p.get('enable_bucket', True))).lower()}",
                 f"bucket_no_upscale = {str(bool(p.get('bucket_no_upscale', True))).lower()}"]
        for i, s in enumerate(subsets):
            lines += ["", "[[datasets]]", f"image_directory = {q(s['dir'])}",
                      f"cache_directory = {q(os.path.join(cache_dir, str(i)))}", f"num_repeats = {s['repeats']}"] + self.extra_dataset(p, i, s)
        ds = os.path.join(task_dir, "dataset.toml")
        with open(ds, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")

        mv = ["--model_version", ver]
        tc = [os.path.join(MUSUBI_SRC, "qwen_image_cache_text_encoder_outputs.py"), "--dataset_config", ds,
              "--text_encoder", m.get("te", ""), "--batch_size", "1", *mv]
        if p.get("fp8_vl"):
            tc.append("--fp8_vl")
        steps = [
            {"name": "缓存潜变量", "kind": "cache", "cwd": paths.MUSUBI,
             "cmd": [os.path.join(MUSUBI_SRC, "qwen_image_cache_latents.py"), "--dataset_config", ds, "--vae", m.get("vae", ""), *mv]},
            {"name": "缓存文本编码", "kind": "cache", "cwd": paths.MUSUBI, "cmd": tc},
        ]
        g = gpu_mod.info()
        quant = p.get("quant") or "auto"
        if quant == "auto":
            quant = "none" if ((g or {}).get("total_gb") or 24) >= 46 else "fp8"
        attn = p.get("attn_mode") or "sdpa"
        a = [os.path.join(MUSUBI_SRC, "qwen_image_train_network.py"),
             "--dit", m.get("dit", ""), "--vae", m.get("vae", ""), "--text_encoder", m.get("te", ""), "--dataset_config", ds, *mv,
             "--" + ("sdpa" if attn in ("torch", "sdpa") else attn),
             "--mixed_precision", p.get("mixed_precision") or "bf16", "--save_precision", p.get("save_precision") or "bf16",
             "--timestep_sampling", p.get("timestep_sampling") or "qwen_shift",
             "--discrete_flow_shift", str(p.get("discrete_flow_shift") or 2.2),
             "--sigmoid_scale", str(p.get("sigmoid_scale") or 1.0),
             "--optimizer_type", optimizer_name(p), "--learning_rate", str(p.get("learning_rate")),
             "--lr_scheduler", scheduler_name(p),
             "--max_grad_norm", str(p.get("max_grad_norm") if p.get("max_grad_norm") is not None else 1.0),
             "--max_data_loader_n_workers", str(int(p.get("num_workers") or 0)),
             "--network_module", network_module(p, "networks.lora_qwen_image"),
             "--network_dim", str(int(p.get("network_dim") or 16)), "--network_alpha", str(p.get("network_alpha") or 16),
             "--seed", str(int(p.get("seed") or 42)),
             "--gradient_accumulation_steps", str(int(p.get("grad_accum") or 1)),
             "--output_dir", out_dir, "--output_name", p.get("output_name") or "lora"]
        if attn in ("sage_attn", "flash_attn") and not p.get("split_attn"):
            a.append("--split_attn")
        if (p.get("weighting_scheme") or "none") == "none":
            a += ["--weighting_scheme", "none"]
        if int(p.get("num_workers") or 0) > 0:
            a.append("--persistent_data_loader_workers")
        if quant == "fp8":
            a += ["--fp8_base", "--fp8_scaled"]
        if p.get("fp8_vl"):
            a.append("--fp8_vl")
        if p.get("gradient_checkpointing"):
            a.append("--gradient_checkpointing")
            if p.get("gc_cpu_offload"):
                a.append("--gradient_checkpointing_cpu_offload")
        swap = int(p.get("blocks_to_swap") or 0)
        if swap > 0:
            a += ["--blocks_to_swap", str(min(swap, MAX_SWAP))]
        a += common_args(p, task_dir)
        if p.get("disable_numpy_memmap"):
            a.append("--disable_numpy_memmap")
        if (p.get("optimizer_args") or "").strip():
            a += ["--optimizer_args"] + split_args(p["optimizer_args"])
        if float(p.get("network_dropout") or 0) > 0:
            a += ["--network_dropout", str(p["network_dropout"])]
        net_args = common_network_args(p) + lycoris_args(p)
        if net_args:
            a += ["--network_args"] + net_args
        if p.get("network_weights"):
            a += ["--network_weights", p["network_weights"]]
        if p.get("steps_mode") == "steps":
            a += ["--max_train_steps", str(int(p.get("max_train_steps") or 1000))]
        else:
            a += ["--max_train_epochs", str(int(p.get("epochs") or 1))]
        if int(p.get("save_every_n_epochs") or 0) > 0:
            a += ["--save_every_n_epochs", str(int(p["save_every_n_epochs"]))]
            if int(p.get("save_last_n") or 0) > 0:
                a += ["--save_last_n_epochs", str(int(p["save_last_n"]))]
        if p.get("save_state"):
            a.append("--save_state")
        notes = []
        f = self.write_sample_prompts(task, task_dir)
        if f:
            a += ["--sample_prompts", f] + self.sample_interval_args(task)
            if (task.get("sample") or {}).get("at_first"):
                a.append("--sample_at_first")
        a += split_args(p.get("extra_args") or "")
        steps.append({"name": "训练", "kind": "train", "cmd": a, "cwd": paths.MUSUBI, "notes": notes,
                      "info": {"quant": quant, "model_version": ver}})
        if p.get("export_comfy"):
            name = p.get("output_name") or "lora"
            steps.append({"name": "导出 ComfyUI 格式", "kind": "post", "cwd": paths.MUSUBI,
                          "cmd": [os.path.join(MUSUBI_SRC, "convert_lora.py"), "--input", os.path.join(out_dir, name + ".safetensors"),
                                  "--output", os.path.join(out_dir, name + "_comfy.safetensors"), "--target", "other"]})
        return steps

    def sample_item(self, pr):
        d = {"prompt": (pr.get("prompt") or "").replace("\n", " ").strip()}
        for k, key, conv in (("width", "width", int), ("height", "height", int), ("steps", "sample_steps", int),
                             ("cfg", "cfg_scale", float), ("seed", "seed", int)):
            if pr.get(k) not in (None, ""):
                d[key] = conv(pr[k])
        d["negative_prompt"] = (pr.get("negative") or "").replace("\n", " ").strip() or " "
        return d

    def write_sample_prompts(self, task, task_dir):
        smp = task.get("sample") or {}
        prompts = [x for x in smp.get("prompts") or [] if (x.get("prompt") or "").strip()]
        if not smp.get("enabled") or not prompts:
            return None
        items = [self.sample_item(x) for x in prompts]
        items = [x for x in items if x]
        if not items:
            return None
        return write_atomic(os.path.join(task_dir, "sample_prompts.json"), json.dumps(items, ensure_ascii=False, indent=1))


class QwenImage(_QwenBase):
    id = "qwen_image"
    category = ("general",)
    label = "Qwen-Image"
    subtitle = "千问生图 20B · Qwen2.5-VL 文本编码器 · musubi-tuner"
    family = "qwen_image"
    engine_label = "musubi-tuner（原版 / 2512）"
    versions = ("original",)
    slots = [
        Slot("dit", "主模型（Qwen-Image）", ["qwen_image_dit"],
             help="bf16 单文件或官方 diffusers 文件夹 transformer 里的第 1 片。fp8 版不能用（显存不够在高级参数里开「主模型量化」）。",
             downloads=[{"label": "Qwen-Image bf16", "repo": CF_GEN, "file": "split_files/diffusion_models/qwen_image_bf16.safetensors",
                         "size_gb": 40.86}]),
        TE_SLOT, VAE_SLOT,
    ]
    sample_defaults = {"prompt": "A young woman with long black hair standing on a city street at dusk, soft natural light, detailed, high quality.",
                       "negative": "low quality, worst quality, blurry, distorted, deformed, bad anatomy, watermark, text",
                       "width": 1024, "height": 1024, "steps": 30, "cfg": 4.0, "seed": 42}

    def params(self):
        f = self._fields({"output_name": "mylora_qwen_image_v1", "learning_rate": 1e-4, "network_dim": 16, "network_alpha": 16,
                          "batch_size": 1, "epochs": 10, "repeats": 5, "timestep_sampling": "qwen_shift", "lr_scheduler": "constant",
                          "lr_warmup_steps": 0, "blocks_to_swap": 16, "num_workers": 2})
        return insert_after(f, "network_alpha", [
            F("model_version", "模型版本", "select", "auto", "adv", "训练细节",
              options=[["auto", "自动（看主模型文件）"], ["original", "Qwen-Image 原版 / 2512"]])])

    def base_label(self, task):
        return "Qwen-Image"


class QwenImageEdit(_QwenBase):
    id = "qwen_image_edit"
    category = ("edit",)
    label = "Qwen-Image-Edit"
    subtitle = "千问编辑 20B · Edit / 2509 / 2511 · 原图 → 目标图 · musubi-tuner"
    family = "qwen_image_edit"
    engine_label = "musubi-tuner（Edit / 2509 / 2511）"
    control = "edit"
    versions = ("edit", "edit-2509", "edit-2511")
    slots = [
        Slot("dit", "主模型（Qwen-Image-Edit）", ["qwen_image_dit"],
             help="推荐 2511（最新、多图编辑）。bf16 单文件或官方 diffusers 文件夹 transformer 里的第 1 片。fp8 版不能用。",
             downloads=[{"label": "Qwen-Image-Edit-2511 bf16（推荐）", "repo": CF_EDIT,
                         "file": "split_files/diffusion_models/qwen_image_edit_2511_bf16.safetensors", "size_gb": 40.86},
                        {"label": "Qwen-Image-Edit-2509 bf16", "repo": CF_EDIT,
                         "file": "split_files/diffusion_models/qwen_image_edit_2509_bf16.safetensors", "size_gb": 40.86}]),
        TE_SLOT, VAE_SLOT,
    ]
    sample_defaults = {"prompt": "Change the background to a sunny beach while keeping the person unchanged.",
                       "negative": "", "width": 1024, "height": 1024, "steps": 30, "cfg": 4.0, "seed": 42}

    def params(self):
        f = self._fields({"output_name": "mylora_qwen_image_edit_v1", "learning_rate": 1e-4, "network_dim": 16, "network_alpha": 16,
                          "batch_size": 1, "epochs": 10, "repeats": 5, "timestep_sampling": "qwen_shift", "lr_scheduler": "constant",
                          "lr_warmup_steps": 0, "blocks_to_swap": 20, "num_workers": 2})
        override(f, "dataset_dir", label="训练集位置（目标图）",
                 help="放修改后的图（目标图）和同名 .txt 编辑指令，例如「把头发改成蓝色」。原图放到下面的「原图文件夹」，或者训练集里的 _原图 子文件夹。")
        override(f, "repeats", label="每对图重复次数")
        f = insert_after(f, "dataset_dir", [
            F("control_dir", "原图文件夹", "dir", "", "basic",
              help="修改前的原图，和目标图同名（扩展名可以不同）。2509 / 2511 多张原图：名字_0.png、名字_1.png …"
                   "不填就用训练集里的「_原图」或「_control」子文件夹。"),
        ])
        f = insert_after(f, "network_alpha", [
            F("model_version", "模型版本", "select", "auto", "adv", "训练细节",
              options=[["auto", "自动（看主模型文件）"], ["edit", "Qwen-Image-Edit（只支持一张原图）"], ["edit-2509", "Edit-2509"],
                       ["edit-2511", "Edit-2511"]]),
            F("control_resolution", "原图缩放到", "select", 1024, "adv", "训练细节",
              options=[["same", "和目标图一样大"], [1024, "1024×1024 面积（官方，强烈推荐）"], [768, "768×768 面积"]],
              help="官方推理时原图按约 1024×1024 的面积缩放，训练时保持一致效果最好。"),
            F("no_resize_control", "原图不缩放", "bool", False, "adv", "训练细节",
              help="原图保持原尺寸（可以和上面的面积设置一起用）。"),
        ])
        return f

    def base_label(self, task):
        return "Qwen-Image-Edit"

    def check_dataset(self, p):
        cd = control_dir_for(p)
        if not cd or not os.path.isdir(cd):
            raise ParamError("编辑模型要有原图：请在「高级参数」填「原图文件夹」，或者在训练集里建「_原图」子文件夹放原图（和目标图同名）。")
        r = control_pairs(p.get("dataset_dir"), cd)
        if not r["pairs"]:
            raise ParamError(f"原图文件夹 {cd} 里没有和目标图同名的图片，一对都配不上。")
        if r["missing"] and len(r["missing"]) > len(r["pairs"]):
            raise ParamError(f"{len(r['missing'])} 张目标图找不到原图（只配上 {len(r['pairs'])} 对），请检查文件名是否一致。")

    def extra_dataset(self, p, i, s):
        cd = control_dir_for(p)
        if s["dir"] != p.get("dataset_dir"):
            sub = os.path.join(cd, os.path.relpath(s["dir"], p.get("dataset_dir")))
            cd = sub if os.path.isdir(sub) else cd
        lines = [f"control_directory = {q(cd)}"]
        cr = p.get("control_resolution", 1024)
        if cr not in (None, "", "same"):
            lines.append(f"control_resolution = [{int(cr)}, {int(cr)}]")
        if p.get("no_resize_control"):
            lines.append("no_resize_control = true")
        return lines

    def sample_item(self, pr):
        d = super().sample_item(pr)
        imgs = [x.strip() for x in str(pr.get("control_image") or "").split(";") if x.strip()]
        if not imgs:
            return None   # 编辑模型的测试图必须给原图
        d["control_image_path"] = imgs
        return d


for _cls in (QwenImage, QwenImageEdit):   # LoHa / LoKr：musubi 的通用模块支持 Qwen-Image 系列
    _cls.params = (lambda orig: lambda self: insert_after(orig(self), "module_dropout", lycoris_fields()))(_cls.params)
