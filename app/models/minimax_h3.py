# -*- coding: utf-8 -*-
"""MiniMax-H3（50 块单流 DiT，视频 + 音频；Qwen3-VL-32B 文本编码器）—— kohya-ss musubi-tuner。

一张卡片两种训练类型：视频 LoRA（文生视频 T2VA / 首尾帧 FL2VA）和图像 LoRA（单帧模式）。
官方模型是 CFG 蒸馏过的：直接按普通 flow 目标训练会把模型练「去蒸馏」（视频越练越淡、图像约 50 步就结构崩坏），
所以只提供 musubi 文档里验证过的三种损失方法：guidance loss（默认）、训练适配器、teacher matching。"""
import json
import os
import re

import paths
from .base import ModelSpec, Slot, F, ParamError, dataset_subsets, q, split_args, write_atomic
from .common import common_fields, insert_after, override, drop, common_args, common_network_args, optimizer_name, SCHEDULERS, \
    scheduler_name
from .krea2 import OPTIMIZERS

CF = "Comfy-Org/MiniMax-H3"
MUSUBI_SRC = os.path.join(paths.MUSUBI, "src", "musubi_tuner")
MAX_SWAP = 48   # 50 块里最多换 48 块

# 帧数必须是 17n+5（24 fps）；官方时长 5–15 秒
FRAME_OPTIONS = [[n, f"{n} 帧（{n / 24:.1f} 秒）" + ("，推荐" if n == 124 else "")] for n in (124, 141, 158, 175, 192, 243, 294, 345)]


def frames_ok(n):
    return n >= 5 and (n - 5) % 17 == 0


def wh32(text, default=(832, 480)):
    """「宽x高」→ 32 的倍数。"""
    try:
        w, h = [int(x) for x in str(text).lower().replace("×", "x").replace(",", "x").split("x")[:2]]
        return max(64, w // 32 * 32), max(64, h // 32 * 32)
    except (ValueError, TypeError):
        return default


class _H3Base(ModelSpec):
    engine = "musubi-tuner"
    caption_style = "natural"
    family = "minimax_h3"
    category = ("video",)
    switch_label = "训练类型"
    label = "MiniMax H3"
    one_frame = False
    variant_groups = [
        ["official", "官方主模型（FL2VA，文生视频 / 首尾帧 / 图像都用它）", ""],
        ["finetune", "其他", ""],
        ["turbo", "Turbo / 加速版（不能训练）", "⚠ 这是加速版，不能用来训练。"],
    ]
    slots = [
        Slot("dit", "主模型（FL2VA）", ["minimax_h3_dit"], allow_quant=True,
             help="文生视频、首尾帧、图像训练都用 FL2VA 主模型。pruned（剪枝）版小 40%、块交换更快；int8 ConvRot 版 3090 可以直接用。"
                  "用「训练适配器」时必须选 bf16 版（int8 预量化版不能合并适配器）。",
             downloads=[{"label": "FL2VA pruned int8 ConvRot（24 GB 显卡推荐）", "repo": CF,
                         "file": "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors", "size_gb": 20.97},
                        {"label": "FL2VA pruned bf16（可配训练适配器）", "repo": CF,
                         "file": "diffusion_models/minimax_h3_fl2va_pruned_bf16.safetensors", "size_gb": 40.2},
                        {"label": "FL2VA bf16 完整版", "repo": CF, "file": "diffusion_models/minimax_h3_fl2va_bf16.safetensors", "size_gb": 66.0}]),
        Slot("te", "文本编码器（Qwen3-VL-32B）", ["qwen3vl_32b"], allow_quant=True,
             help="nvfp4_awq 版最小（约 15 GB），int8 ConvRot 约 25 GB，bf16 约 48 GB。只在缓存文本编码和训练中出测试图时用。",
             downloads=[{"label": "Qwen3-VL-32B nvfp4 AWQ（推荐）", "repo": CF,
                         "file": "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", "size_gb": 15.69},
                        {"label": "Qwen3-VL-32B int8 ConvRot", "repo": CF,
                         "file": "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors", "size_gb": 25.0}]),
        Slot("video_vae", "视频 VAE", ["h3_video_vae"],
             downloads=[{"label": "MiniMax-H3 视频 VAE fp16", "repo": CF, "file": "vae/minimax_h3_video_vae_fp16.safetensors", "size_gb": 5.21}]),
        Slot("audio_vae", "音频 VAE", ["h3_audio_vae"],
             help="H3 每条样本都带音频行（图片和无声视频也一样），所以必须有。",
             downloads=[{"label": "MiniMax-H3 音频 VAE fp32", "repo": CF, "file": "vae/minimax_h3_audio_vae_fp32.safetensors", "size_gb": 0.61}]),
        Slot("dit_ref", "Ref2VA 主模型（只有练「参考图 Ref2VA」时用）", ["minimax_h3_dit"], required=False, allow_quant=True,
             help="参考图 / 参考视频生成视频（例如替换人物）要用 Ref2VA 主模型，其他训练方式不用填。",
             downloads=[{"label": "Ref2VA pruned int8 ConvRot", "repo": CF,
                         "file": "diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors", "size_gb": 20.97}]),
    ]

    def accept(self, slot, item):
        if item["kind"] not in slot.kinds:
            return False
        n = item["name"].lower()
        if slot.key == "dit_ref":
            if item.get("quant") and not (item.get("qtype") == "int8" and "convrot" in n):
                return False
            return "ref2va" in n or item.get("h3_task") == "ref2va"
        if slot.key == "dit":
            if "ref2va" in n:
                return False   # Ref2VA 主模型放下面的「Ref2VA 主模型」槽位
            if re.search(r"turbo|lightx2v|distill|step", n):
                return False
            if item.get("quant"):
                return item.get("qtype") == "int8" and "convrot" in n   # fp8 / nvfp4 主模型 musubi 不支持
            return True
        if slot.key == "te" and item.get("quant"):
            return ("convrot" in n and item.get("qtype") == "int8") or "nvfp4" in n or "awq" in n
        return True

    def score(self, slot_key, item):
        n = item["name"].lower()
        s = 0
        if slot_key == "dit":
            s += 30 if "pruned" in n else 0
            if item.get("quant"):
                s += 10
        elif slot_key == "te":
            s += 20 if "nvfp4" in n else (10 if "int8" in n else 0)
        return s

    def is_official(self, name):
        return name.startswith("minimax_h3_fl2va")

    def base_label(self, task):
        return "MiniMax H3"

    # ---------------- 参数 ----------------
    def _common(self, d):
        f = common_fields(d, optimizers=OPTIMIZERS, schedulers=SCHEDULERS[:-1] + [["rex", "rex · REX 衰减"], SCHEDULERS[-1]])
        # H3 只接受 uniform 时间步 + 不加权 + shift 1（它自己按两个 shift 推出视频 / 音频的噪声强度）
        f = drop(f, "timestep_sampling", "discrete_flow_shift", "sigmoid_scale", "weighting_scheme", "logit_mean", "logit_std",
                 "mode_scale", "cache_latents_to_disk", "full_bf16", "enable_bucket", "min_bucket_reso", "max_bucket_reso")
        override(f, "batch_size", default=1, min=1, max=1,
                 help="H3 每批固定 1 条（引擎限制）。想要更大的等效批量就加「梯度累积步数」。")
        override(f, "min_timestep", help="0–1000（1000 = 纯噪声），先限制基础时间步，再按视频 / 音频各自的 shift 换算。")
        override(f, "blocks_to_swap", max=MAX_SWAP, help=f"把部分模型块放到内存里轮换，最多 {MAX_SWAP}（共 50 块）。显存不够就加大，越大越慢。")
        override(f, "attn_mode", options=[["sdpa", "torch SDPA（默认，最稳）"], ["flash_attn", "flash-attn"], ["sage_attn", "SageAttention"],
                                          ["xformers", "xformers"]], default="sdpa")
        override(f, "export_comfy", default=True)
        override(f, "base_weights", label="先合并进底模的 LoRA（不是训练适配器）",
                 help="普通用途：把一个画风 LoRA 先合并进底模，再在上面练人物。训练适配器请在「损失方法」里选。")
        f = insert_after(f, "network_alpha", [
            F("loss_method", "损失方法", "select", "guidance", "basic", options=self.loss_options(),
              help="H3 官方模型是 CFG 蒸馏过的，普通训练会把它练坏，三选一：\n"
                   "· guidance loss：不需要额外文件，int8 主模型也能用，每步多算一次（约慢 1.5 倍）。\n"
                   "· 训练适配器：最快，要额外下载一个去蒸馏 LoRA，主模型必须是 bf16 版；训练中测试图看到的是去蒸馏后的模型，不代表最终效果。\n"
                   "· teacher matching：练人物身份用，外貌不用写进标签。"),
            F("adapter_file", "训练适配器文件", "file", "", "basic", show_if={"loss_method": "adapter"},
              help="去蒸馏 LoRA，例如 ostris/minimax_h3_training_adapter（v2）、circlestone-labs/MiniMax-H3-Image-Training-Adapter（图像为主）。"
                   "训练时合并进底模，练出的 LoRA 在原版底模上用，不用带着适配器。"),
            F("guidance_scale", "guidance loss 强度", "float", 4.0, "basic", step=0.5, min=1, max=8, show_if={"loss_method": "guidance"},
              help="3–4，练得久用 4 更稳。"),
            F("guidance_sigma_min", "guidance loss 跳过低噪声段", "float", 0.15, "adv", "损失方法", step=0.05, min=0, max=1,
              show_if={"loss_method": "guidance"}, help="噪声最小的这一段不做修正（修正量主要是放大的噪声）。0 = 全程都做。"),
        ])
        f = insert_after(f, "blocks_to_swap", [
            F("quant", "主模型量化", "select", "auto", "adv", "显存 / 速度",
              options=[["auto", "自动（int8 文件直接用；bf16 文件在 48 GB 以下现场转 int8 ConvRot）"], ["none", "不量化"],
                       ["convrot", "现场转 int8 ConvRot"]],
              help="和官方 int8 文件逐位一致，显存省一半、块交换快一倍。"),
            F("prune_adaln", "加载时剪枝 adaLN（完整 bf16 版用）", "bool", False, "adv", "显存 / 速度",
              help="把完整版现场剪成 pruned（约 66 → 40 GB），比官方 pruned 文件还原度略好。已经是 pruned 文件时不用开。"),
            F("block_swap_h2d_only", "块交换只往显卡搬（更快）", "bool", True, "adv", "显存 / 速度",
              help="冻结底模练 LoRA 时，换出去的块不用搬回内存，块交换明显变快。需要梯度检查点。"),
            F("te_swap", "文本编码器分层交换", "int", 50, "adv", "显存 / 速度", min=0, max=50,
              help="缓存文本编码和出测试图时，把 Qwen3-VL-32B 的 50 层放在内存里轮流搬进显卡。50 = 几乎不占显存（24 GB 及以下推荐），0 = 整个放进显存。"),
            F("gc_cpu_offload", "梯度检查点卸载到内存", "bool", False, "adv", "显存 / 速度"),
        ])
        f = insert_after(f, "attn_mode", [
            F("compile", "torch.compile 编译加速", "bool", False, "adv", "显存 / 速度",
              help="编译 50 个主块；开了块交换或 int8 时线性层不编译。分辨率 / 帧数变来变去时会反复编译。"),
            F("skip_broken", "跳过解码失败的素材", "bool", True, "adv", "显存 / 速度",
              help="缓存时遇到坏文件（时间轴断裂、音频太短、读不出来）记日志跳过，不让整个任务失败。"),
        ])
        return f

    def loss_options(self):
        return [["guidance", "guidance loss（推荐，不用额外文件）"], ["adapter", "训练适配器（最快，要 bf16 主模型）"]]

    def vram_presets(self):
        img = self.one_frame
        return [
            {"id": "16g", "label": "16 GB", "min_gb": 15.5, "note": "pruned int8 + 块交换 46 + 文本编码器全交换；内存要 64 GB",
             "values": {"blocks_to_swap": 46, "te_swap": 50, "gradient_checkpointing": True, "gc_cpu_offload": True, "num_workers": 1,
                        **({"resolution": 768} if img else {"video_res": "640x384", "target_frames": 124})}},
            {"id": "24g", "label": "24 GB", "min_gb": 23, "note": "pruned int8 + 块交换 " + ("30（768 约 5 秒/步）" if img else "36（832×480×124 帧约 2.3 分钟/步）") + " + 文本编码器全交换",
             "values": {"blocks_to_swap": 30 if img else 36, "te_swap": 50, "gradient_checkpointing": True, "gc_cpu_offload": False,
                        "num_workers": 2, **({"resolution": 1024} if img else {"video_res": "832x480", "target_frames": 124})}},
            {"id": "32g", "label": "32 GB", "min_gb": 31, "note": "pruned int8 + 块交换 16",
             "values": {"blocks_to_swap": 16, "te_swap": 50, "gradient_checkpointing": True, "num_workers": 2,
                        **({"resolution": 1024} if img else {"video_res": "832x480", "target_frames": 124})}},
            {"id": "48g", "label": "48 GB+", "min_gb": 46, "note": "pruned bf16 现场转 int8，不交换；可配训练适配器",
             "values": {"blocks_to_swap": 0, "te_swap": 0, "gradient_checkpointing": True, "num_workers": 4,
                        **({"resolution": 1024} if img else {"video_res": "1280x720", "target_frames": 124})}},
        ]

    # ---------------- 命令 ----------------
    def latent_task(self, p):
        return "t2va"

    def train_task(self, p):
        return "t2va"

    def te_task(self, p):
        return self.train_task(p)

    def dataset_lines(self, p, cache_dir):
        raise NotImplementedError

    def resolve_quant(self, p, dit_path, gpu):
        n = os.path.basename(dit_path or "").lower()
        if "int8" in n or "convrot" in n:
            return "prequant"
        qm = p.get("quant") or "auto"
        if qm != "auto":
            return qm
        return "none" if ((gpu or {}).get("total_gb") or 24) >= 46 else "convrot"

    def build_steps(self, task, task_dir):
        import gpu as gpu_mod
        p = dict(self.defaults())
        p.update(task.get("params") or {})
        m = task.get("models") or {}
        out_dir = task["output_dir"]
        cache_dir = os.path.join(task_dir, "cache")
        loss = p.get("loss_method") or "guidance"
        if self.train_task(p) == "ref2va":   # 参考图训练用 Ref2VA 主模型
            if not m.get("dit_ref"):
                raise ParamError("「参考图 Ref2VA」要用 Ref2VA 主模型：到「模型设置」选或下载「Ref2VA 主模型」。")
            m = dict(m, dit=m["dit_ref"])
        self._task_dir = task_dir
        quant = self.resolve_quant(p, m.get("dit"), gpu_mod.info())
        if loss == "adapter":
            if not (p.get("adapter_file") or "").strip() or not os.path.isfile(p["adapter_file"]):
                raise ParamError("损失方法选了「训练适配器」，但没有选适配器文件（或文件不存在）。")
            if quant == "prequant":
                raise ParamError("训练适配器要合并进 bf16 主模型，int8 预量化的主模型合并不了。请在「模型设置」换成 bf16 主模型"
                                 "（会自动现场转 int8），或者把损失方法改成 guidance loss。")

        ds = os.path.join(task_dir, "dataset.toml")
        with open(ds, "w", encoding="utf-8") as fh:
            fh.write("\n".join(self.dataset_lines(p, cache_dir)) + "\n")

        one = ["--one_frame"] if self.one_frame else []
        lc = [os.path.join(MUSUBI_SRC, "minimax_h3_cache_latents.py"), "--dataset_config", ds, "--task", self.latent_task(p), *one,
              "--video_vae", m.get("video_vae", ""), "--audio_vae", m.get("audio_vae", ""),
              "--cache_seed", str(int(p.get("seed") or 42)), "--skip_existing"]
        if p.get("skip_broken", True):
            lc.append("--skip_broken")
        uncond = os.path.join(cache_dir, "uncond.safetensors")
        tc = [os.path.join(MUSUBI_SRC, "minimax_h3_cache_text_encoder_outputs.py"), "--dataset_config", ds, "--task", self.te_task(p), *one,
              "--text_encoder", m.get("te", ""), "--text_cache_dtype", "bf16", "--skip_existing", "--batch_size", "1"]
        if int(p.get("te_swap") or 0) > 0:
            tc += ["--text_encoder_blocks_to_swap", str(min(50, int(p["te_swap"])))]
        if loss == "guidance":
            tc += ["--uncond_output", uncond]
        tc += self.teacher_cache_args(p)
        steps = [{"name": "缓存潜变量（视频 + 音频）" if not self.one_frame else "缓存潜变量", "kind": "cache", "cwd": paths.MUSUBI, "cmd": lc},
                 {"name": "缓存文本编码", "kind": "cache", "cwd": paths.MUSUBI, "cmd": tc}]

        attn = p.get("attn_mode") or "sdpa"
        a = [os.path.join(MUSUBI_SRC, "minimax_h3_train_network.py"),
             "--dataset_config", ds, "--task", self.train_task(p), *one, "--dit", m.get("dit", ""),
             "--" + ("sdpa" if attn in ("torch", "sdpa") else attn),
             "--mixed_precision", p.get("mixed_precision") or "bf16",
             "--save_precision", p.get("save_precision") or "bf16",
             "--timestep_sampling", "uniform", "--weighting_scheme", "none", "--discrete_flow_shift", "1.0",
             "--optimizer_type", optimizer_name(p), "--learning_rate", str(p.get("learning_rate")),
             "--lr_scheduler", scheduler_name(p),
             "--max_grad_norm", str(p.get("max_grad_norm") if p.get("max_grad_norm") is not None else 1.0),
             "--max_data_loader_n_workers", str(int(p.get("num_workers") or 0)),
             "--network_module", "networks.lora_minimax_h3",
             "--network_dim", str(int(p.get("network_dim") or 16)), "--network_alpha", str(p.get("network_alpha") or 16),
             "--seed", str(int(p.get("seed") or 42)),
             "--gradient_accumulation_steps", str(int(p.get("grad_accum") or 1)),
             "--output_dir", out_dir, "--output_name", p.get("output_name") or "lora"]
        if attn in ("sage_attn", "xformers", "flash_attn") and "--split_attn" not in a:
            a.append("--split_attn")
        if int(p.get("num_workers") or 0) > 0:
            a.append("--persistent_data_loader_workers")
        if quant == "convrot":
            a.append("--convrot_int8")
        if p.get("prune_adaln"):
            a.append("--prune_adaln")
        if p.get("gradient_checkpointing"):
            a.append("--gradient_checkpointing")
            if p.get("gc_cpu_offload"):
                a.append("--gradient_checkpointing_cpu_offload")
        swap = int(p.get("blocks_to_swap") or 0)
        if swap > 0:
            a += ["--blocks_to_swap", str(min(swap, MAX_SWAP))]
            if p.get("block_swap_h2d_only", True) and p.get("gradient_checkpointing"):
                a.append("--block_swap_h2d_only")
        a += self.audio_args(p)
        if loss == "guidance":
            a += ["--h3_guidance_loss_scale", str(p.get("guidance_scale") or 4.0),
                  "--h3_guidance_loss_sigma_min", str(p.get("guidance_sigma_min") if p.get("guidance_sigma_min") is not None else 0.15),
                  "--h3_guidance_loss_uncond_cache", uncond]
        elif loss == "adapter":
            a += ["--base_weights", p["adapter_file"]]
            if p.get("base_weights"):
                a += [p["base_weights"]]
        a += self.teacher_train_args(p)
        cp = dict(p)
        if loss == "adapter":
            cp.pop("base_weights", None)   # 已经和适配器一起放进 --base_weights
        a += common_args(cp, task_dir)
        if p.get("compile"):
            a.append("--compile")
        if (p.get("optimizer_args") or "").strip():
            a += ["--optimizer_args"] + split_args(p["optimizer_args"])
        if float(p.get("network_dropout") or 0) > 0:
            a += ["--network_dropout", str(p["network_dropout"])]
        net_args = common_network_args(p)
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
        if loss == "adapter":
            notes.append("用训练适配器训练：测试图看到的是去蒸馏后的模型，比最终效果淡、像低 CFG；练好的 LoRA 要在原版底模上出图判断。")
        a += self._sample_args(task, task_dir, m, p, notes)
        a += split_args(p.get("extra_args") or "")
        steps.append({"name": "训练", "kind": "train", "cmd": a, "cwd": paths.MUSUBI, "notes": notes, "info": {"quant": quant}})
        if p.get("export_comfy"):
            name = p.get("output_name") or "lora"
            steps.append({"name": "导出 ComfyUI 格式", "kind": "post", "cwd": paths.MUSUBI,
                          "cmd": [os.path.join(MUSUBI_SRC, "convert_lora.py"), "--input", os.path.join(out_dir, name + ".safetensors"),
                                  "--output", os.path.join(out_dir, name + "_comfy.safetensors"), "--target", "other"]})
        return steps

    def audio_args(self, p):
        return ["--video_only"]

    def teacher_cache_args(self, p):
        return []

    def teacher_train_args(self, p):
        return []

    # ---------------- 训练中测试 ----------------
    def sample_frames(self, p):
        return 1

    def sample_line(self, p, frames=1):
        line = (p.get("prompt") or "").replace("\n", " ").strip()
        w, h = int(p.get("width") or 832) // 32 * 32, int(p.get("height") or 480) // 32 * 32
        line += f" --w {w} --h {h} --f {frames}"
        for k, flag in (("steps", "s"), ("seed", "d")):
            if p.get(k) not in (None, ""):
                line += f" --{flag} {p[k]}"
        if (p.get("first_frame") or "").strip():
            line += f" --i {p['first_frame'].strip()}"
        if (p.get("last_frame") or "").strip():
            line += f" --ei {p['last_frame'].strip()}"
        for r in [x.strip() for x in str(p.get("control_image") or "").split(";") if x.strip()]:
            line += f" --ref {r}"   # Ref2VA 测试：参考图 / 参考视频
        return line

    def write_sample_prompts(self, task, task_dir):
        smp = task.get("sample") or {}
        prompts = [x for x in smp.get("prompts") or [] if (x.get("prompt") or "").strip()]
        if not smp.get("enabled") or not prompts:
            return None
        p = dict(self.defaults())
        p.update(task.get("params") or {})
        fr = self.sample_frames(p)
        lines = [self.sample_line(x, fr) for x in prompts]
        return write_atomic(os.path.join(task_dir, "sample_prompts.txt"), "\n".join(lines) + "\n")

    def _sample_args(self, task, task_dir, m, p, notes):
        smp = task.get("sample") or {}
        if smp.get("enabled") and self.train_task(p) == "fl2va" and not any(
                (x.get("first_frame") or x.get("last_frame")) for x in smp.get("prompts") or []):
            notes.append("首尾帧（FL2VA）训练的测试图要给首帧或尾帧图片，测试提示词里没填，本次不出测试图。")
            return []
        if smp.get("enabled") and self.train_task(p) == "ref2va" and not any(
                (x.get("control_image") or "").strip() for x in smp.get("prompts") or []):
            notes.append("参考图（Ref2VA）训练的测试要给参考图，测试提示词里没填，本次不出测试图。")
            return []
        f = self.write_sample_prompts(task, task_dir)
        if not f:
            return []
        a = ["--sample_prompts", f, "--text_encoder", m.get("te", ""), "--video_vae", m.get("video_vae", ""),
             "--audio_vae", m.get("audio_vae", "")]
        if int(p.get("te_swap") or 0) > 0:
            a += ["--text_encoder_blocks_to_swap", str(min(50, int(p["te_swap"])))]
        a += self.sample_interval_args(task)
        if smp.get("at_first"):
            a.append("--sample_at_first")
        return a


class MiniMaxH3Video(_H3Base):
    id = "minimax_h3"
    engine_label = "视频 LoRA"
    engine_note = "文生视频（T2VA）/ 首尾帧（FL2VA），训练集放视频 + 同名 txt，音频自动读视频里的音轨或同名 wav"
    subtitle = "视频 + 音频 · 文生视频 / 首尾帧 · musubi-tuner"
    media = "video"
    sample_defaults = {"prompt": "A young woman with long black hair walks along a rainy neon-lit street at night, the camera tracking "
                                 "slowly beside her as she looks up at the signs. sound: soft rain, distant traffic and her footsteps.",
                       "negative": "", "width": 832, "height": 480, "steps": 20, "cfg": 1, "seed": 42}

    def params(self):
        f = self._common({"output_name": "mylora_minimax_h3_v1", "learning_rate": 1e-4, "network_dim": 16, "network_alpha": 16,
                          "epochs": 16, "repeats": 2, "save_every_n_epochs": 2, "lr_scheduler": "constant_with_warmup",
                          "lr_warmup_steps": 50, "num_workers": 2, "blocks_to_swap": 36})
        override(f, "dataset_dir", help="视频（mp4 / mov / webm …）和同名 .txt 描述放在一起。音频：有同名 wav 用 wav，否则用视频自带音轨，"
                                        "都没有就当无声（不参与音频训练）。子文件夹会作为独立子集。")
        override(f, "repeats", label="每个视频重复次数", help="每轮里每个视频训练几次。")
        f = drop(f, "resolution", "resolution_wh", "bucket_no_upscale", "flip_aug")
        f = insert_after(f, "batch_size", [
            F("h3_task", "训练方式", "select", "t2va", "basic",
              options=[["t2va", "文生视频 T2VA（画风 / 动作 / 概念 / 人物带触发词）"], ["fl2va", "首尾帧 FL2VA（给首帧 / 尾帧图生成视频）"],
                       ["ref2va", "参考图 Ref2VA（给参考图 / 参考视频生成视频，例如替换人物）"]],
              help="FL2VA 会自动用每段视频的第一帧和最后一帧当条件。Ref2VA 要给每个视频配参考：放在「参考文件夹」里，和视频同名"
                   "（多张用 名字_0、名字_1，图片或视频都行，最多 9 张图 + 3 段视频）。"),
            F("ref_dir", "参考文件夹（Ref2VA）", "dir", "", "basic", show_if={"h3_task": "ref2va"},
              help="不填就用训练集里的「_参考」子文件夹。"),
            F("video_res", "视频分辨率（宽x高）", "select", "832x480", "basic",
              options=[["832x480", "832×480 横屏（推荐，3090 起步）"], ["480x832", "480×832 竖屏"], ["640x384", "640×384（省显存）"],
                       ["960x544", "960×544"], ["1280x720", "1280×720（48 GB+）"], ["custom", "自定义"]],
              help="按面积分桶，不同比例的视频自动按比例裁到接近这个面积；宽高都取 32 的倍数。"),
            F("video_res_custom", "自定义分辨率（宽x高）", "text", "832x480", "basic", show_if={"video_res": "custom"}),
            F("target_frames", "每段帧数（24 fps）", "select", 124, "basic", options=FRAME_OPTIONS,
              help="H3 的帧数必须是 17n+5，官方时长 5–15 秒。视频会先统一换算成 24 fps。帧数越多越吃显存、越慢。"),
            F("frame_extraction", "怎么从视频里截取", "select", "head", "basic",
              options=[["head", "head · 每个视频取开头一段"], ["chunk", "chunk · 按段长切成多段（长视频推荐）"],
                       ["slide", "slide · 滑动窗口（按间隔取多段，互相重叠）"], ["uniform", "uniform · 均匀取几段"]]),
            F("frame_stride", "滑动间隔（帧）", "int", 48, "basic", min=1, show_if={"frame_extraction": "slide"}),
            F("frame_sample", "均匀取几段", "int", 2, "basic", min=1, show_if={"frame_extraction": "uniform"}),
            F("max_frames", "最多用到第几帧", "int", 0, "adv", "训练细节", min=0, help="0 = 不限制。chunk / slide 模式下限制长视频只用前面一部分。"),
        ])
        f = insert_after(f, "guidance_sigma_min", [
            F("video_only", "只练画面，不练声音", "bool", False, "adv", "损失方法",
              help="关掉音频监督（模型仍然会看音频）。H3 是单流模型，只练画面的 LoRA 同样会改到声音那部分，出来的声音不受约束。"
                   "素材的声音没价值（背景杂音、和画面无关的配乐）时打开。"),
            F("audio_loss_weight", "声音损失权重", "float", 1.0, "adv", "损失方法", step=0.1, min=0, max=4, show_if={"video_only": False},
              help="有真实音频的样本额外加上 权重 × 音频损失。"),
            F("teacher_sigma_max", "teacher：保留构图的高噪声段", "float", 0.75, "adv", "损失方法", step=0.05, min=0, max=1,
              show_if={"loss_method": "teacher"}, help="最高噪声这一段当成「保持底模」锚点，构图不被改写。官方推荐 0.75。"),
            F("teacher_dc_weight", "teacher：色调权重", "float", 0.3, "adv", "损失方法", step=0.1, min=0, max=1,
              show_if={"loss_method": "teacher"}, help="小于 1 时不把训练集的整体色调当画风学进去；练画风请改成 1。"),
            F("teacher_focus_prob", "teacher：集中练内容段的比例", "float", 0.5, "adv", "损失方法", step=0.05, min=0, max=1,
              show_if={"loss_method": "teacher"}),
        ])
        return f

    def loss_options(self):
        return super().loss_options() + [["teacher", "teacher matching · 首尾帧老师（练人物身份，外貌不写进标签）"]]

    def train_task(self, p):
        if p.get("loss_method") == "teacher":
            return "t2va"
        return p.get("h3_task") if p.get("h3_task") in ("fl2va", "ref2va") else "t2va"

    def latent_task(self, p):
        if p.get("h3_task") == "ref2va" and p.get("loss_method") != "teacher":
            return "ref2va"
        return "fl2va" if (p.get("h3_task") == "fl2va" or p.get("loss_method") == "teacher") else "t2va"

    def ref_records(self, p, subset_dir):
        """Ref2VA：给 subset_dir 里每个视频找参考（参考文件夹里同名，或 名字_0 / 名字_1 …），返回 JSONL 记录。"""
        import captionutil as cu
        rd = (p.get("ref_dir") or "").strip() or os.path.join(p.get("dataset_dir") or "", "_参考")
        if not os.path.isdir(rd):
            raise ParamError(f"「参考图 Ref2VA」要给每个视频配参考：参考文件夹 {rd} 不存在。")
        names = sorted(os.listdir(rd))
        ext = p.get("caption_extension") or ".txt"
        recs, missing = [], 0
        for fn in sorted(os.listdir(subset_dir)):
            if not fn.lower().endswith(cu.VIDEO_EXTS):
                continue
            stem = os.path.splitext(fn)[0]
            refs = []
            for r in names:
                s, e = os.path.splitext(r)
                m_ = re.match(r"^(.*)_(\d{1,4})$", s)
                if s == stem or (m_ and m_.group(1) == stem):
                    typ = "image" if e.lower() in cu.IMAGE_EXTS else ("video" if e.lower() in cu.VIDEO_EXTS else "")
                    if typ:
                        refs.append({"type": typ, "path": os.path.join(rd, r).replace("\\", "/")})
            if not refs:
                missing += 1
                continue
            cap = cu.read_caption(os.path.join(subset_dir, fn), ext) or ""
            recs.append({"video_path": os.path.join(subset_dir, fn).replace("\\", "/"), "caption": cap.strip(), "references": refs[:12]})
        if not recs:
            raise ParamError(f"参考文件夹 {rd} 里没有和视频同名的参考图 / 参考视频。")
        return recs, missing

    def te_task(self, p):
        return self.train_task(p)

    def teacher_cache_args(self, p):
        return ["--teacher_conditions", "first,last"] if p.get("loss_method") == "teacher" else []

    def teacher_train_args(self, p):
        if p.get("loss_method") != "teacher":
            return []
        return ["--h3_teacher_matching", "--h3_teacher_conditions", "first,last",
                "--h3_teacher_condition_sigma_max", str(p.get("teacher_sigma_max") if p.get("teacher_sigma_max") is not None else 0.75),
                "--h3_teacher_loss_dc_weight", str(p.get("teacher_dc_weight") if p.get("teacher_dc_weight") is not None else 0.3),
                "--h3_timestep_focus_prob", str(p.get("teacher_focus_prob") if p.get("teacher_focus_prob") is not None else 0.5)]

    def audio_args(self, p):
        if p.get("video_only"):
            return ["--video_only"]
        w = p.get("audio_loss_weight")
        return ["--audio_loss_weight", str(w)] if w not in (None, "", 1, 1.0) else []

    def sample_frames(self, p):
        return int(p.get("target_frames") or 124)

    def dataset_lines(self, p, cache_dir):
        res = p.get("video_res") or "832x480"
        w, h = wh32(p.get("video_res_custom") if res == "custom" else res)
        n = int(p.get("target_frames") or 124)
        if not frames_ok(n):
            raise ParamError(f"每段帧数 {n} 不对：H3 要求 17n+5（124、141、158 …）。")
        lines = ["[general]", f"resolution = [{w}, {h}]", f"caption_extension = {q(p.get('caption_extension') or '.txt')}",
                 "batch_size = 1", "enable_bucket = true", "bucket_no_upscale = false"]
        subsets = dataset_subsets(p.get("dataset_dir"), p.get("repeats") or 1, p.get("use_folder_repeats", True), media="video")
        if not subsets:
            raise ParamError("训练集里没有视频（mp4 / mov / webm / mkv …）。H3 视频 LoRA 要用视频训练；只有图片的话切到「图像 LoRA」。")
        fe = p.get("frame_extraction") or "head"
        for i, s in enumerate(subsets):
            if p.get("h3_task") == "ref2va":   # Ref2VA：参考写在 JSONL 里（video_path + caption + references）
                recs, _miss = self.ref_records(p, s["dir"])
                jl = os.path.join(getattr(self, "_task_dir", cache_dir), f"ref2va_{i}.jsonl")
                os.makedirs(os.path.dirname(jl), exist_ok=True)
                with open(jl, "w", encoding="utf-8") as fh:
                    fh.write("\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n")
                src = f"video_jsonl_file = {q(jl)}"
            else:
                src = f"video_directory = {q(s['dir'])}"
            lines += ["", "[[datasets]]", src, f"cache_directory = {q(os.path.join(cache_dir, 'v' + str(i)))}",
                      f"num_repeats = {s['repeats']}", f"target_frames = [{n}]", f"frame_extraction = {q(fe)}"]
            if fe == "slide":
                lines.append(f"frame_stride = {int(p.get('frame_stride') or 48)}")
            if fe == "uniform":
                lines.append(f"frame_sample = {int(p.get('frame_sample') or 2)}")
            if int(p.get("max_frames") or 0) > 0:
                lines.append(f"max_frames = {int(p['max_frames'])}")
        return lines


class MiniMaxH3Image(_H3Base):
    id = "minimax_h3_image"
    engine_label = "单帧图像 LoRA"
    engine_note = "用图片训练视频模型的单帧模式，练出的 LoRA 出图和出视频都能用。（MiniMax 单独发布的 H3 图像模型请选「MiniMax H3 Image」卡片）"
    subtitle = "视频 + 音频 · 图像 LoRA（单帧） · musubi-tuner"
    one_frame = True
    sample_defaults = {"prompt": "A young woman with long black hair stands on a rainy neon-lit street at night, looking up at the signs. "
                                 "sound: silence, this is a silent still image.",
                       "negative": "", "width": 1024, "height": 1024, "steps": 20, "cfg": 1, "seed": 42}

    def params(self):
        f = self._common({"output_name": "mylora_minimax_h3_img_v1", "learning_rate": 1e-4, "network_dim": 16, "network_alpha": 16,
                          "epochs": 10, "repeats": 4, "save_every_n_epochs": 2, "lr_scheduler": "constant_with_warmup",
                          "lr_warmup_steps": 50, "num_workers": 2, "resolution": 1024, "blocks_to_swap": 30})
        override(f, "resolution", options=[[768, "768"], [1024, "1024（推荐）"], [1280, "1280"], [1536, "1536"], ["custom", "自定义宽×高"]],
                 help="按面积分桶，宽高自动取 32 的倍数。")
        override(f, "dataset_dir", help="图片和同名 .txt 描述放在一起。描述里写明「无声静止画面」（例如结尾加 sound: silence），"
                                        "和模型看到的无声音频一致，LoRA 拿去出视频时也更好用。")
        return f

    def dataset_lines(self, p, cache_dir):
        if p.get("resolution") == "custom":
            w, h = wh32(p.get("resolution_wh") or "1024x1024", (1024, 1024))
        else:
            w = h = int(p.get("resolution") or 1024) // 32 * 32
        lines = ["[general]", f"resolution = [{w}, {h}]", f"caption_extension = {q(p.get('caption_extension') or '.txt')}",
                 "batch_size = 1", "enable_bucket = true",
                 f"bucket_no_upscale = {str(bool(p.get('bucket_no_upscale', True))).lower()}"]
        subsets = dataset_subsets(p.get("dataset_dir"), p.get("repeats") or 1, p.get("use_folder_repeats", True))
        for i, s in enumerate(subsets):
            lines += ["", "[[datasets]]", f"image_directory = {q(s['dir'])}", f"cache_directory = {q(os.path.join(cache_dir, 'i' + str(i)))}",
                      f"num_repeats = {s['repeats']}"]
        return lines
