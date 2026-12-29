# -*- coding: utf-8 -*-
"""读 safetensors 文件头：判断模型种类、是否量化、文件是否完整（下载中断 / 损坏）。

只读文件开头的 JSON 头，几 GB 的模型也是毫秒级。"""
import json
import os
import re
import struct

VERSION = 12   # 分类规则改了就加 1，扫描缓存里旧版本的结果会重新分类
QUANT_DTYPES = {"I8", "U8", "F8_E4M3", "F8_E5M2", "F8_E8M0", "I4", "U4"}
_PREFIXES = ("model.diffusion_model.", "diffusion_model.")


def read_header(path):
    """返回 (header_dict, error)。error 为中文原因，正常时为 None。"""
    try:
        size = os.path.getsize(path)
        with open(path, "rb") as f:
            raw = f.read(8)
            if len(raw) < 8:
                return None, "文件不完整（只有几个字节）"
            n = struct.unpack("<Q", raw)[0]
            if n <= 2 or n > 200 * 1024 * 1024 or n + 8 > size:
                return None, "文件头损坏（不是有效的 safetensors 文件）"
            h = json.loads(f.read(n).decode("utf-8"))
    except (json.JSONDecodeError, UnicodeError):
        return None, "文件头损坏（JSON 解析失败）"
    except OSError as e:
        return None, f"无法读取文件：{e}"
    # 数据区长度和文件大小对不上 = 下载没下完 / 被截断
    if not isinstance(h, dict) or not isinstance(h.get("__metadata__", {}), dict):
        return None, "文件头损坏（张量表或元数据格式不正确）"
    end = 0
    for k, v in h.items():
        if k == "__metadata__":
            continue
        try:
            lo, hi = v["data_offsets"]
            if type(lo) is not int or type(hi) is not int or not 0 <= lo <= hi:
                raise ValueError
            if not isinstance(v["dtype"], str) or not isinstance(v["shape"], list) or any(
                    type(d) is not int or d < 0 for d in v["shape"]):
                raise ValueError
            end = max(end, hi)
        except Exception:
            return None, "文件头损坏（张量信息不完整）"
    if 8 + n + end > size:
        return None, f"文件不完整：应有 {(8 + n + end) / 1e9:.2f} GB，实际只有 {size / 1e9:.2f} GB（下载中断？）"
    return h, None


def _strip(k):
    for p in _PREFIXES:
        if k.startswith(p):
            return k[len(p):]
    return k


def unsupported_convrot_format(path):
    """读取小型 comfy_quant 张量，检查 sd-scripts 的 ConvRot 加载器能否处理其格式。"""
    header, error = read_header(path)
    if error:
        return None
    entries = [(k, v) for k, v in header.items() if k.endswith(".comfy_quant")]
    if not entries:
        return None
    with open(path, "rb") as f:
        start = 8 + struct.unpack("<Q", f.read(8))[0]
        for key, tensor in entries:
            lo, hi = tensor["data_offsets"]
            if tensor.get("dtype") != "U8" or tensor.get("shape") != [hi - lo] or not 0 < hi - lo <= 4096:
                return key, "无效的量化描述"
            f.seek(start + lo)
            try:
                spec = json.loads(f.read(hi - lo))
            except (ValueError, UnicodeError):
                return key, "无效的量化描述"
            if not isinstance(spec, dict):
                return key, "无效的量化描述"
            if spec.get("format") != "int8_tensorwise" or not spec.get("convrot"):
                return key, str(spec.get("format") or "未知格式")
    return None


def dit_blocks(keys):
    """Anima / Cosmos DiT 的主干层数（blocks.N. 的最大 N + 1，不算 llm_adapter 里的层）。"""
    import re
    n = -1
    for k in keys:
        if "llm_adapter" in k:
            continue
        m = re.match(r"(?:.*\.)?blocks\.(\d+)\.", k)
        if m:
            n = max(n, int(m.group(1)))
    return n + 1


def _qwen_image_version(path, keys):
    """Qwen-Image 主模型是哪一版：original / edit / edit-2509 / edit-2511 / layered（结构一样，靠标记、文件名、diffusers 配置判断）。"""
    name = os.path.basename(path).lower()
    d = os.path.dirname(path)
    probe = name
    for cfg in (os.path.join(d, "config.json"), os.path.join(os.path.dirname(d), "model_index.json")):
        try:
            with open(cfg, "r", encoding="utf-8") as f:
                probe += " " + f.read().lower()
        except OSError:
            pass
        probe += " " + os.path.basename(os.path.dirname(d)).lower() + " " + os.path.basename(d).lower()
    if "__index_timestep_zero__" in keys or "2511" in probe or '"zero_cond_t": true' in probe:
        return "edit-2511"
    if "2509" in probe or "editplus" in probe.replace("_", "").replace("-", ""):
        return "edit-2509"
    if "layered" in probe or "use_layer3d_rope\": true" in probe:
        return "layered"
    if "edit" in probe:
        return "edit"
    return "original"


def classify(path):
    """返回 {kind, quant, note, error}。kind 见下方各分支；认不出时为 'unknown'。"""
    h, err = read_header(path)
    if err:
        return {"kind": "broken", "quant": False, "error": err}
    meta = h.pop("__metadata__", None) or {}
    keys = {_strip(k): v for k, v in h.items()}
    quant = any(v.get("dtype") in QUANT_DTYPES and not k.endswith(("comfy_quant", "scale_weight"))
                for k, v in keys.items()) or any(k.endswith("comfy_quant") for k in keys)

    def shape(k):
        v = keys.get(k)
        return v.get("shape") if v else None

    qtype = ""
    if quant:
        dts = {v.get("dtype") for v in keys.values()}
        qtype = "fp8" if any(str(x).startswith("F8") for x in dts) else ("int8" if "I8" in dts else "low-bit")
        if "U8" in dts and "I8" not in dts and not any(str(x).startswith("F8") for x in dts):
            qtype = "fp4"
    if quant and "nvfp4" in os.path.basename(path).lower():
        qtype = "nvfp4"
    info = {"kind": "unknown", "quant": quant, "qtype": qtype, "error": None}

    # LoRA / LyCORIS：不是底模
    if any(".lora_down." in k or ".lora_A." in k or k.startswith("lora_") or ".hada_w1" in k for k in list(keys)[:400]):
        info["kind"] = "lora"
        return info

    # Anima（Cosmos-Predict2 2B 结构 + LLM Adapter）
    if "net.x_embedder.proj.1.weight" in keys or "x_embedder.proj.1.weight" in keys:
        has_adapter = any("llm_adapter." in k for k in keys)
        info["kind"] = "anima_dit" if has_adapter else "cosmos_dit"
        info["blocks"] = dit_blocks(keys)
        if has_adapter and info["blocks"] == 40:   # Anima 2.9B（Gazingstars123）：28 层加深到 40 层，其余结构不变
            info["kind"] = "anima29_dit"
        return info

    # Krea 2（single-stream MMDiT）
    if "first.weight" in keys and any(k.startswith("txtfusion.") for k in keys) and "blocks.0.attn.wq.weight" in keys:
        info["kind"] = "krea2_dit"
        return info

    # MOSS-Image DiT（5B 单流 DiT，42 块）：官方 diffusers 分片只有第 1 片带 video_embedder，训练时填第 1 片，其余分片自动加载
    if "layers.0.proj.ffn_up_gate.weight" in keys or "layers.41.proj.ffn_up_gate.weight" in keys:
        info["kind"] = "moss_dit" if "video_embedder.weight" in keys else "moss_dit_shard"
        return info

    # MiniMax-H3（50 块单流 DiT，视频 + 音频）：FL2VA 和 Ref2VA 两个主模型结构完全一样，只能看文件名
    if "video_patch_proj.weight" in keys and "audio_patch_proj.weight" not in keys:
        info["kind"] = "minimax_h3_image_dit"   # MiniMax-H3-Image：去掉音频流的图像模型
        return info
    if "video_patch_proj.weight" in keys and "audio_patch_proj.weight" in keys:
        info["kind"] = "minimax_h3_dit"
        name = os.path.basename(path).lower()
        info["h3_task"] = "ref2va" if "ref2va" in name else "fl2va"
        info["pruned"] = "adaln_t_table" in keys or "pruned" in name
        return info
    # MiniMax-H3 视频 VAE（ViT 解码器）/ 音频 VAE
    if "decoder.register_tokens" in keys or "minimax_h3_video_vae" in meta:
        # 视频 VAE 的解码器宽 2048、编码器是 3D 卷积；H3-Image 的图像 VAE 解码器宽 1024
        rt = shape("decoder.register_tokens") or [0, 0, 0]
        info["kind"] = "minimax_h3_image_vae" if rt[-1] == 1024 and "minimax_h3_video_vae" not in meta else "h3_video_vae"
        return info
    if ("dec_in_proj.weight" in keys and "mean_proj.weight" in keys) or "minimax_h3_audio_vae" in meta:
        info["kind"] = "h3_audio_vae"
        return info

    # FLUX.2（Klein 4B / 9B、dev）：BFL 格式，双流 / 单流块共用调制层
    if "double_stream_modulation_img.lin.weight" in keys:
        info["kind"] = "flux2_dit"
        info["double_blocks"] = len({k.split(".")[1] for k in keys if k.startswith("double_blocks.")})
        return info

    # Z-Image（通义 6B 单流 DiT）：有 noise_refiner / context_refiner 两组精炼块和 cap_embedder
    if any(k.startswith("noise_refiner.") for k in keys) and any(k.startswith("context_refiner.") for k in keys):
        info["kind"] = "zimage_dit"
        return info

    # Qwen-Image-2.1（32 块单流 DiT，MLP 带 gate_layer）：官方 diffusers 分 2 片，训练时填第 1 片
    if any(re.match(r"transformer_blocks\.\d+\.img_mlp\.gate_layer\.", k) for k in list(keys)[:600]):
        shard = re.search(r"-0000([2-9])-of-\d{5}\.safetensors$", os.path.basename(path))
        info["kind"] = "qwen_image21_dit_shard" if shard else "qwen_image21_dit"
        return info

    # Qwen-Image / Qwen-Image-Edit（60 块 MMDiT）：官方 diffusers 分片只有第 1 片带 img_in，训练时填第 1 片，其余分片自动加载
    if "txt_in.weight" in keys and "img_in.weight" in keys and any(k.startswith("transformer_blocks.") for k in keys):
        info["kind"] = "qwen_image_dit"
        info["zero_cond_t"] = "__index_timestep_zero__" in keys   # ComfyUI 版 Edit-2511 带这个标记
        info["qwen_version"] = _qwen_image_version(path, keys)
        return info
    if any(re.match(r"transformer_blocks\.\d+\.img_mod\.", k) for k in list(keys)[:400]):
        info["kind"] = "qwen_image_dit_shard"
        return info

    # Qwen3.5（MOSS-Image 的文本编码器 Qwen3.5-9B）：带 Gated DeltaNet（linear_attn）层
    if any(".linear_attn.in_proj_qkv." in k for k in list(keys)[:600]) or any(".linear_attn.in_proj_qkv." in k for k in keys):
        emb = shape("language_model.embed_tokens.weight") or shape("model.language_model.embed_tokens.weight") \
            or shape("model.embed_tokens.weight")
        if emb:
            info["kind"] = "qwen35_9b" if emb[1] == 4096 else "qwen35"
        else:
            info["kind"] = "qwen35_shard"   # 官方分片的第 2 片以后：训练时填第 1 片
        return info

    # Qwen3 系列文本编码器
    emb = shape("model.embed_tokens.weight") or shape("model.language_model.embed_tokens.weight") \
        or shape("language_model.model.embed_tokens.weight")
    if emb and len(emb) == 2:
        hidden = emb[1]
        has_visual = any(k.startswith(("model.visual.", "visual.")) for k in keys)
        if has_visual:
            info["kind"] = {2560: "qwen3vl_4b", 4096: "qwen3vl_8b", 2048: "qwen3vl_2b", 5120: "qwen3vl_32b"}.get(hidden, "qwen_vl")
            if hidden == 3584:
                info["kind"] = "qwen25vl_7b"
        else:
            info["kind"] = {1024: "qwen3_06b", 2560: "qwen3_4b", 4096: "qwen3_8b"}.get(hidden, "llm")
        return info

    # 文本编码器的官方分片（第 2 片以后没有 embed_tokens）：训练时填第 1 片
    if any(re.match(r"(model\.)?(language_model\.)?(model\.)?layers\.\d+\.self_attn\.q_proj\.", k) for k in list(keys)[:300]):
        info["kind"] = "llm_shard"
        return info

    # Wan2.1 / Qwen-Image VAE（3D 卷积因果 VAE，两者结构相同，靠文件名区分）
    dc = shape("decoder.conv1.weight")
    if dc and len(dc) == 5 and shape("conv2.weight") and shape("conv2.weight")[0] == 16:
        name = os.path.basename(path).lower()
        info["kind"] = "qwen_image_vae" if "qwen" in name else "wan_vae"
        c1 = shape("encoder.conv1.weight")
        if (c1 and len(c1) == 5 and c1[1] == 4) or "layered" in name:   # Qwen-Image-Layered 的 VAE 输入 RGBA 4 通道
            info["kind"] = "qwen_image_layered_vae"
        return info
    # SDXL（含 Illustrious / NoobAI / Pony / Animagine 等微调）：两个文本编码器 + 带 label_emb 的 UNet
    if "conditioner.embedders.1.model.ln_final.weight" in keys or "label_emb.0.0.weight" in keys:
        full = any(k.startswith("conditioner.embedders.") for k in keys) and any(k.startswith("first_stage_model.") for k in keys)
        info["kind"] = "sdxl_checkpoint" if full else "sdxl_unet"
        # v-pred 模型（NoobAI v-pred 等）在文件里放了 v_pred / ztsnr 标记，或者写在 modelspec 里
        info["vpred"] = "v_pred" in h or str(meta.get("modelspec.prediction_type", "")).lower() in ("v", "v_prediction")
        return info
    if any(k.startswith("cond_stage_model.") for k in keys) and "input_blocks.0.0.weight" in keys:
        info["kind"] = "sd2_checkpoint" if any(k.startswith("cond_stage_model.model.") for k in keys) else "sd15_checkpoint"
        return info
    vc = shape("decoder.conv_in.weight") or shape("first_stage_model.decoder.conv_in.weight")
    if vc and len(vc) == 4:
        if vc[1] == 4:   # SD1.5 和 SDXL 的 VAE 结构完全一样，只能靠文件名区分
            name = os.path.basename(path).lower()
            info["kind"] = "sdxl_vae" if "xl" in name else "sd_vae"
        elif vc[1] == 16:
            info["kind"] = "flux_vae"
        elif vc[1] == 32:
            info["kind"] = "flux2_vae"   # FLUX.2 VAE（MOSS-Image 用；官方 diffusers 版和 BFL / ComfyUI 版都是 32 通道）
        elif vc[1] == 64:
            info["kind"] = "qwen_image21_vae"   # Qwen-Image-2.1 的 RGBA VAE（64 通道潜空间，16 倍下采样）
        return info
    if meta.get("modelspec.architecture"):
        info["note"] = meta.get("modelspec.architecture")
    return info


# ---------------- LoRA 文件：继续训练前看清它是给哪个底模的、dim / alpha 多少 ----------------
_LORA_BASE_META = [   # (元数据里出现的字样, 底模 family；! 开头是本训练器不支持的底模)
    ("minimax_h3_image", "minimax_h3_img"), ("qwen_image_21", "qwen_image21"), ("qwen-image-2.1", "qwen_image21"),
    ("minimax", "minimax_h3"), ("zimage", "zimage"), ("z_image", "zimage"), ("z-image", "zimage"), ("flux.2", "flux2"), ("flux2", "flux2"), ("flux_2", "flux2"), ("qwen_image_edit", "qwen_image_edit"), ("qwen-image-edit", "qwen_image_edit"),
    ("qwen_image", "qwen_image"), ("qwen-image", "qwen_image"),
    ("anima", "anima"), ("krea", "krea2"), ("moss", "moss"), ("stable-diffusion-xl", "sdxl"), ("sdxl", "sdxl"),
    ("stable-diffusion-v1", "!SD 1.5"), ("sd_v1", "!SD 1.5"), ("flux", "!FLUX"),
]
_LORA_BASE_KEYS = [   # 没有元数据时按层名判断（sd-scripts / musubi-tuner 的命名）
    (r"lora_unet_input_blocks_|lora_unet_output_blocks_|lora_te1_|lora_te2_", "sdxl"),
    (r"lora_unet_down_blocks_|lora_unet_up_blocks_", "!SD 1.5"),
    (r"lora_unet_blocks_\d+_(self|cross)_attn_", "anima"),
    (r"lora_unet_layers_\d+_proj_", "moss"),
    (r"blocks[._]\d+[._]attn[._]w[qkv]", "krea2"),
    (r"blocks[._]\d+[._](attn[._]qkv[._]proj|mlp[._]fc[12])", "minimax_h3"),
    (r"(noise|context)[._]refiner[._]\d+|layers[._]\d+[._]attention[._]to[._][qkv]", "zimage"),
    (r"transformer[._]blocks[._]\d+[._]img[._]mlp[._]gate[._]layer", "qwen_image21"),
    (r"transformer[._]blocks[._]\d+[._](img[._]mod|img[._]mlp|attn[._]add[._]q[._]proj|attn[._]to[._]add[._]out)", "qwen_image"),
]


def _scalar(path, h, n_head, key):
    """读一个标量张量（alpha）的值。"""
    v = h.get(key) or {}
    s, e = (v.get("data_offsets") or [0, 0])[:2]
    try:
        with open(path, "rb") as f:
            f.seek(8 + n_head + s)
            raw = f.read(e - s)
    except OSError:
        return None
    dt = v.get("dtype")
    if dt == "BF16" and len(raw) == 2:
        return struct.unpack("<f", b"\0\0" + raw)[0]
    if dt == "F16" and len(raw) == 2:
        return struct.unpack("<e", raw)[0]
    if dt == "F32" and len(raw) == 4:
        return struct.unpack("<f", raw)[0]
    return None


def lora_info(path):
    """{base, dim, alpha, network_type, conv_dim, comfy, epoch, steps, error}。base 是底模 family（认不出为空）。"""
    import re
    h, err = read_header(path)
    if err:
        return {"error": err}
    with open(path, "rb") as f:
        n_head = struct.unpack("<Q", f.read(8))[0]
    meta = h.pop("__metadata__", None) or {}
    keys = list(h)
    if not any(".lora_down." in k or ".lora_A." in k or ".hada_w1" in k or ".lokr_w1" in k for k in keys):
        return {"error": "这不是 LoRA 文件"}
    info = {"error": None, "network_type": "lokr" if any(".lokr_w" in k for k in keys) else "loha" if any(".hada_w1" in k for k in keys) else "lora",
            "comfy": not any(".lora_down." in k or ".hada_w1" in k or ".lokr_w1" in k for k in keys),
            "epoch": meta.get("ss_epoch"), "steps": meta.get("ss_steps"), "base": ""}
    sig = " ".join(str(meta.get(k) or "") for k in ("ss_base_model_version", "modelspec.architecture", "ss_network_module")).lower()
    info["base"] = next((b for s, b in _LORA_BASE_META if s in sig), "")
    if not info["base"]:
        sample = " ".join(keys[:200])
        info["base"] = next((b for r, b in _LORA_BASE_KEYS if re.search(r, sample)), "")
    if info["base"] == "anima" and any(re.match(r"lora_unet_blocks_(2[89]|3\d)_", k) for k in keys):
        info["base"] = "anima29"   # Anima 2.9B 有 40 层，2B 只有 0–27 层
    downs = [k for k in keys if k.endswith((".lora_down.weight", ".lora_A.weight"))]
    try:
        info["dim"] = int(float(meta["ss_network_dim"]))
    except (KeyError, ValueError, TypeError):
        info["dim"] = max((h[k]["shape"][0] for k in downs), default=None)
    try:
        info["alpha"] = float(meta["ss_network_alpha"])
    except (KeyError, ValueError, TypeError):
        a = next((k for k in keys if k.endswith(".alpha")), None)
        info["alpha"] = _scalar(path, h, n_head, a) if a else None
    if info["alpha"] is not None:
        info["alpha"] = round(info["alpha"], 4)
    try:
        info["conv_dim"] = int(json.loads(meta.get("ss_network_args") or "{}").get("conv_dim") or 0)
    except (ValueError, TypeError, AttributeError):
        info["conv_dim"] = 0
    return info
