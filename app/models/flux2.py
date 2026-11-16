# -*- coding: utf-8 -*-
"""FLUX.2（Klein 4B / 9B、dev）—— kohya-ss musubi-tuner。

Klein 4B / 9B 用 Qwen3（4B / 8B）当文本编码器，dev 用 Mistral 3（24B，太大，这里只做提示）。
训练推荐 base 版（klein-base-4b / 9b）：非 base 的 klein 是步数蒸馏版，直接练效果差。
可以带「原图」（参考图）练编辑：在训练集里建 _原图 子文件夹放同名原图即可（可选）。"""
import json
import os
import re

import paths
from .base import ModelSpec, Slot, F, ParamError, dataset_subsets, q, split_args, write_atomic, control_dir_for
from .common import common_fields, insert_after, override, drop, common_args, common_network_args, optimizer_name, SCHEDULERS, \
    scheduler_name, resolution_wh, lycoris_fields, network_module, lycoris_args
from .krea2 import OPTIMIZERS

MUSUBI_SRC = os.path.join(paths.MUSUBI, "src", "musubi_tuner")
CF = "Comfy-Org/flux2-klein-4B"
SWAP_MAX = {"klein-4b": 13, "klein-base-4b": 13, "klein-9b": 16, "klein-base-9b": 16, "dev": 29}


def version_of(path, info=None):
    """主模型是哪一版：按文件名（klein / base / 9b），认不出就按层数（4B 5 个双流块、9B 8 个）。"""
    n = os.path.basename(path or "").lower().replace("_", "-")
    if "klein" in n:
        size = "9b" if "9b" in n else "4b"
        return ("klein-base-" if "base" in n else "klein-") + size
    if "dev" in n:
        return "dev"
    blocks = (info or {}).get("double_blocks")
    if blocks:
        return {5: "klein-base-4b", 8: "klein-base-9b"}.get(blocks, "dev")
    return "klein-base-4b"


class Flux2(ModelSpec):
    id = "flux2"
    category = ("general",)
    label = "FLUX.2 Klein"
    subtitle = "BFL FLUX.2 Klein 4B / 9B · Qwen3 文本编码器 · 可带参考图 · musubi-tuner"
    engine = "musubi-tuner"
    caption_style = "natural"
    slots = [
        Slot("dit", "主模型（推荐 Klein base）", ["flux2_dit"],
             help="训练推荐 base 版（flux-2-klein-base-4b / 9b）；不带 base 的是蒸馏版，直接练效果差。",
             downloads=[{"label": "FLUX.2 Klein base 4B", "repo": CF, "file": "split_files/diffusion_models/flux-2-klein-base-4b.safetensors",
                         "size_gb": 7.75}]),
        Slot("te", "文本编码器（Qwen3-4B，9B 版用 Qwen3-8B）", ["qwen3_4b", "qwen3_8b"],
             help="bf16 单文件；和 Z-Image 用的是同一个 Qwen3-4B。",
             downloads=[{"label": "Qwen3-4B bf16", "repo": CF, "file": "split_files/text_encoders/qwen_3_4b.safetensors", "size_gb": 8.04}]),
        Slot("vae", "VAE（FLUX.2，32 通道）", ["flux2_vae"],
             downloads=[{"label": "FLUX.2 VAE", "repo": CF, "file": "split_files/vae/flux2-vae.safetensors", "size_gb": 0.34}]),
    ]
    sample_defaults = {"prompt": "A young woman with long black hair standing on a city street at dusk, soft natural light, photorealistic.",
                       "negative": "", "width": 1024, "height": 1024, "steps": 30, "cfg": 4.0, "seed": 42}

    def accept(self, slot, item):
        return item["kind"] in slot.kinds and not item.get("quant")

    def score(self, slot_key, item):
        n = item["name"].lower()
        if slot_key == "dit":
            return 30 if "base" in n else 0
        if slot_key == "vae":
            return 20 if "flux2" in n else 0
        return 0

    def is_official(self, name):
        return "base" in name

    def base_label(self, task):
        return "FLUX.2 Klein"

    def params(self):
        f = common_fields({"output_name": "mylora_flux2_klein_v1", "learning_rate": 1e-4, "network_dim": 32, "network_alpha": 32,
                           "batch_size": 1, "epochs": 10, "repeats": 5, "timestep_sampling": "flux2_shift", "lr_scheduler": "constant",
                           "lr_warmup_steps": 0, "num_workers": 2, "export_comfy": False},
                          optimizers=OPTIMIZERS, schedulers=SCHEDULERS[:-1] + [["rex", "rex · REX 衰减"], SCHEDULERS[-1]],
                          timesteps=[["flux2_shift", "flux2_shift（按分辨率自动 shift，推荐）"], ["shift", "shift"], ["sigmoid", "sigmoid"],
                                     ["uniform", "uniform"]])
        override(f, "blocks_to_swap", max=29, help="Klein 4B 最多 13，9B 最多 16，dev 最多 29（开 fp8 时）。")
        override(f, "export_comfy", help="一般不用：训练器存的原格式（lora_unet_…）ComfyUI / WebUI 能直接读（ComfyUI 实测 80/80 层）。需要 diffusion_model.… 格式时再勾。")
        override(f, "attn_mode", options=[["sdpa", "torch SDPA（默认）"], ["flash_attn", "flash-attn"], ["xformers", "xformers"]], default="sdpa")
        f = drop(f, "cache_latents_to_disk")
        f = insert_after(f, "network_alpha", [
            F("model_version", "模型版本", "select", "auto", "adv", "训练细节",
              options=[["auto", "自动（看主模型文件名）"], ["klein-base-4b", "Klein base 4B"], ["klein-4b", "Klein 4B（蒸馏版）"],
                       ["klein-base-9b", "Klein base 9B"], ["klein-9b", "Klein 9B（蒸馏版）"], ["dev", "FLUX.2 dev"]]),
            F("use_control", "带原图（参考图）训练", "bool", False, "adv", "训练细节",
              help="练编辑 / 参考图 LoRA：训练集里建 _原图 子文件夹，放和目标图同名的参考图。"),
        ])
        return insert_after(f, "blocks_to_swap", [
            F("quant", "主模型量化", "select", "auto", "adv", "显存 / 速度",
              options=[["auto", "自动（Klein 4B 不量化；9B / dev 在 24 GB 以下用 fp8）"], ["none", "不量化 bf16"], ["fp8", "fp8 scaled"]]),
            F("fp8_te", "文本编码器 fp8", "bool", False, "adv", "显存 / 速度", help="缓存文本编码时用 fp8（dev 的 Mistral 不支持）。"),
            F("vae_bf16", "VAE 用 bf16", "bool", True, "adv", "显存 / 速度", help="省显存，质量影响很小。"),
            F("gc_cpu_offload", "梯度检查点卸载到内存", "bool", False, "adv", "显存 / 速度"),
        ])

    def vram_presets(self):
        return [
            {"id": "12g", "label": "12 GB", "min_gb": 11.5, "note": "fp8 + 块交换 8 + 文本编码器 fp8",
             "values": {"quant": "fp8", "blocks_to_swap": 8, "fp8_te": True, "resolution": 1024, "gradient_checkpointing": True}},
            {"id": "16g", "label": "16 GB", "min_gb": 15.5, "note": "Klein 4B 不量化",
             "values": {"quant": "auto", "blocks_to_swap": 0, "fp8_te": False, "resolution": 1024, "gradient_checkpointing": True}},
            {"id": "24g", "label": "24 GB", "min_gb": 23, "note": "Klein 4B bf16；9B 自动 fp8",
             "values": {"quant": "auto", "blocks_to_swap": 0, "resolution": 1024, "gradient_checkpointing": True}},
        ]

    def build_steps(self, task, task_dir):
        import gpu as gpu_mod
        import safetensors_meta as stm
        p = dict(self.defaults())
        p.update(task.get("params") or {})
        m = task.get("models") or {}
        out_dir = task["output_dir"]
        ver = p.get("model_version") or "auto"
        if ver == "auto":
            ver = version_of(m.get("dit"), stm.classify(m.get("dit") or "") if m.get("dit") else None)
        if ver == "dev":
            raise ParamError("FLUX.2 dev 要用 Mistral 3（24B）当文本编码器，这一版先只支持 Klein；请换成 Klein base 主模型。")
        rw, rh = resolution_wh(p)
        cache_dir = os.path.join(task_dir, "cache")
        subsets = dataset_subsets(p.get("dataset_dir"), p.get("repeats") or 1, p.get("use_folder_repeats", True))
        lines = ["[general]", f"resolution = [{rw}, {rh}]", f"caption_extension = {q(p.get('caption_extension') or '.txt')}",
                 f"batch_size = {int(p.get('batch_size') or 1)}", f"enable_bucket = {str(bool(p.get('enable_bucket', True))).lower()}",
                 f"bucket_no_upscale = {str(bool(p.get('bucket_no_upscale', True))).lower()}"]
        cd = control_dir_for(p) if p.get("use_control") else ""
        if p.get("use_control") and not cd:
            raise ParamError("开了「带原图训练」，但训练集里没有 _原图 子文件夹。")
        for i, s in enumerate(subsets):
            lines += ["", "[[datasets]]", f"image_directory = {q(s['dir'])}", f"cache_directory = {q(os.path.join(cache_dir, str(i)))}",
                      f"num_repeats = {s['repeats']}"]
            if cd:
                lines.append(f"control_directory = {q(cd)}")
        ds = os.path.join(task_dir, "dataset.toml")
        with open(ds, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")
        mv = ["--model_version", ver]
        lc = [os.path.join(MUSUBI_SRC, "flux_2_cache_latents.py"), "--dataset_config", ds, "--vae", m.get("vae", ""), *mv]
        tc = [os.path.join(MUSUBI_SRC, "flux_2_cache_text_encoder_outputs.py"), "--dataset_config", ds, "--text_encoder", m.get("te", ""),
              "--batch_size", "4", *mv]
        if p.get("vae_bf16", True):
            lc += ["--vae_dtype", "bfloat16"]
        if p.get("fp8_te"):
            tc.append("--fp8_text_encoder")
        steps = [{"name": "缓存潜变量", "kind": "cache", "cwd": paths.MUSUBI, "cmd": lc},
                 {"name": "缓存文本编码", "kind": "cache", "cwd": paths.MUSUBI, "cmd": tc}]
        quant = p.get("quant") or "auto"
        if quant == "auto":
            g = (gpu_mod.info() or {}).get("total_gb") or 24
            quant = "none" if ("4b" in ver or g >= 30) else "fp8"
        attn = p.get("attn_mode") or "sdpa"
        a = [os.path.join(MUSUBI_SRC, "flux_2_train_network.py"), *mv, "--dit", m.get("dit", ""), "--vae", m.get("vae", ""),
             "--text_encoder", m.get("te", ""), "--dataset_config", ds, "--" + ("sdpa" if attn in ("torch", "sdpa") else attn),
             "--mixed_precision", p.get("mixed_precision") or "bf16", "--save_precision", p.get("save_precision") or "bf16",
             "--timestep_sampling", p.get("timestep_sampling") or "flux2_shift", "--weighting_scheme", p.get("weighting_scheme") or "none",
             "--optimizer_type", optimizer_name(p), "--learning_rate", str(p.get("learning_rate")), "--lr_scheduler", scheduler_name(p),
             "--max_grad_norm", str(p.get("max_grad_norm") if p.get("max_grad_norm") is not None else 1.0),
             "--max_data_loader_n_workers", str(int(p.get("num_workers") or 0)), "--network_module", network_module(p, "networks.lora_flux_2"),
             "--network_dim", str(int(p.get("network_dim") or 32)), "--network_alpha", str(p.get("network_alpha") or 32),
             "--seed", str(int(p.get("seed") or 42)), "--gradient_accumulation_steps", str(int(p.get("grad_accum") or 1)),
             "--output_dir", out_dir, "--output_name", p.get("output_name") or "lora"]
        if p.get("timestep_sampling") == "shift":
            a += ["--discrete_flow_shift", str(p.get("discrete_flow_shift") or 3.0)]
        if p.get("vae_bf16", True):
            a += ["--vae_dtype", "bfloat16"]
        if attn == "xformers":
            a.append("--split_attn")
        if int(p.get("num_workers") or 0) > 0:
            a.append("--persistent_data_loader_workers")
        if quant == "fp8":
            a += ["--fp8_base", "--fp8_scaled"]
        if p.get("fp8_te"):
            a.append("--fp8_text_encoder")
        if p.get("gradient_checkpointing"):
            a.append("--gradient_checkpointing")
            if p.get("gc_cpu_offload"):
                a.append("--gradient_checkpointing_cpu_offload")
        if int(p.get("blocks_to_swap") or 0) > 0:
            a += ["--blocks_to_swap", str(min(int(p["blocks_to_swap"]), SWAP_MAX.get(ver, 13)))]
        cp = dict(p)
        cp["weighting_scheme"] = "none"   # 上面已经传了
        a += common_args(cp, task_dir)
        if (p.get("optimizer_args") or "").strip():
            a += ["--optimizer_args"] + split_args(p["optimizer_args"])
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
        f = self.write_sample_prompts(task, task_dir)
        if f:
            a += ["--sample_prompts", f] + self.sample_interval_args(task)
            if (task.get("sample") or {}).get("at_first"):
                a.append("--sample_at_first")
        a += split_args(p.get("extra_args") or "")
        steps.append({"name": "训练", "kind": "train", "cmd": a, "cwd": paths.MUSUBI, "info": {"quant": quant, "model_version": ver}})
        if p.get("export_comfy"):
            name = p.get("output_name") or "lora"
            # 不用 musubi 的 convert_lora.py：它靠下划线猜层级，名字带下划线的层会转错（Krea 2 丢 32 层、Klein 丢 20 层），这里按主模型真实层名对照
            steps.append({"name": "导出 ComfyUI 格式", "kind": "post", "cwd": paths.MUSUBI,
                          "cmd": [os.path.join(paths.APP, "workers", "lora_to_comfy.py"), "--input", os.path.join(out_dir, name + ".safetensors"),
                                  "--output", os.path.join(out_dir, name + "_comfy.safetensors"), "--model", m.get("dit") or ""]})
        return steps

    def write_sample_prompts(self, task, task_dir):
        smp = task.get("sample") or {}
        prompts = [x for x in smp.get("prompts") or [] if (x.get("prompt") or "").strip()]
        if not smp.get("enabled") or not prompts:
            return None
        items = []
        for pr in prompts:
            d = {"prompt": (pr.get("prompt") or "").replace("\n", " ").strip()}
            for k, key, conv in (("width", "width", int), ("height", "height", int), ("steps", "sample_steps", int),
                                 ("cfg", "cfg_scale", float), ("seed", "seed", int)):
                if pr.get(k) not in (None, ""):
                    d[key] = conv(pr[k])
            if float(pr.get("cfg") or 4) > 1:
                d["negative_prompt"] = (pr.get("negative") or "").replace("\n", " ").strip() or " "
            if (pr.get("control_image") or "").strip():
                d["control_image_path"] = [x.strip() for x in pr["control_image"].split(";") if x.strip()]
            items.append(d)
        return write_atomic(os.path.join(task_dir, "sample_prompts.json"), json.dumps(items, ensure_ascii=False, indent=1))


_fx_params = Flux2.params
Flux2.params = lambda self: insert_after(_fx_params(self), "module_dropout", lycoris_fields())
