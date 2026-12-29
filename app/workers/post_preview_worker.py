# -*- coding: utf-8 -*-
"""在本机 ComfyUI 的 Python 里用指定底模、LoRA 和提示词出图。"""
import gc
import json
import os
from pathlib import Path
import sys


def emit(progress, text):
    print("@@" + json.dumps({"progress": progress, "text": text}, ensure_ascii=False), flush=True)


def setup_comfy(during_training):
    """初始化与 ComfyUI 主入口一致的动态显存加载，避免 Windows 同时分配整份模型。"""
    sys.path.insert(0, os.getcwd())
    import comfy.options
    comfy.options.enable_args_parsing()
    sys.argv = [sys.argv[0], "--lowvram"]
    if during_training:
        sys.argv += ["--reserve-vram", "0.75"]
    from comfy.cli_args import args
    try:
        import comfy_aimdo.control as control
    except ImportError:
        if os.name == "nt":
            raise RuntimeError("本地 ComfyUI 缺少动态显存组件。请先修复 ComfyUI 环境再使用第 2 条对照出图。")
        return
    try:
        control.init(simple_vram_headroom=None if args.reserve_vram is None else int(args.reserve_vram * 1024 ** 3))
    except TypeError:
        control.init()
    import comfy.model_management as mm
    import comfy.model_patcher as mp
    import comfy.memory_management as memory

    devices = mm.get_all_torch_devices()
    try:
        active = control.init_devices((device.index, int(getattr(args, "vram_headroom", 0.5) * 1024 ** 3))
                                      for device in devices)
    except TypeError:
        active = control.init_devices(device.index for device in devices)
    if active:
        mp.CoreModelPatcher = mp.ModelPatcherDynamic
        memory.aimdo_enabled = True
        print("第 2 条对照图已启用 ComfyUI 动态显存加载", flush=True)
    elif os.name == "nt":
        raise RuntimeError("ComfyUI 动态显存初始化失败，无法在训练期间加载第 2 个底模。")


def render(config, row, target):
    import torch
    from PIL import Image, PngImagePlugin
    import comfy.model_management as mm
    import comfy.sd as sd
    import comfy.utils as utils
    import nodes
    kind = config["kind"]
    is_moss = kind == "moss_dit"
    clip_name, family = {"krea2_dit": ("KREA2", "krea2"), "moss_dit": ("MOSS_IMAGE", "moss_image"),
                         "anima_dit": ("STABLE_DIFFUSION", "anima"), "anima29_dit": ("STABLE_DIFFUSION", "anima")}[kind]
    clip_type = getattr(sd.CLIPType, clip_name, None)
    if clip_type is None:
        raise ValueError(f"当前 ComfyUI 缺少 {family} 的文本编码支持，请更新 ComfyUI 后再选对照底模")
    steps, cfg = row["steps"], row["cfg"]
    print(f"加载出图底模：{Path(row['dit']).name}", flush=True)
    model = sd.load_diffusion_model(row["dit"])
    if model is None or model.model.model_config.unet_config.get("image_model") != family:
        raise ValueError("ComfyUI 无法把所选底模加载成当前 LoRA 的架构")
    clip = sd.load_clip([config["te"]], clip_type=clip_type)
    # 读取这次测试点导出的实时权重。
    if config["lora"]:
        state = utils.load_torch_file(config["lora"], safe_load=True)
        model, clip = sd.load_lora_for_models(model, clip, state, 1.0, 1.0)
        if not model.patches:
            raise ValueError("这份 LoRA 的层名和所选底模没有匹配，无法生成有效的对照图")
        print(f"已加载 LoRA：{Path(config['lora']).name}，匹配 {len(model.patches)} 层", flush=True)
    if is_moss:
        from comfy_extras.nodes_slg import SkipLayerGuidanceDiTSimple
        model = SkipLayerGuidanceDiTSimple.execute(model, 0.35, 0.7, single_layers="22")[0]

    def encode(text):
        return clip.encode_from_tokens_scheduled(clip.tokenize(text))

    with torch.no_grad():
        positive, negative = encode(row["prompt"]), encode(row["negative"])
        del clip
        if is_moss:
            from comfy_extras.nodes_flux import EmptyFlux2LatentImage
            latent = EmptyFlux2LatentImage.execute(row["width"], row["height"], 1)[0]
        else:
            latent = nodes.EmptyLatentImage().generate(row["width"], row["height"], 1)[0]
        samples = nodes.common_ksampler(model, row["seed"], steps, cfg, "euler", "simple", positive, negative, latent)[0]
        mm.unload_all_models()
        mm.soft_empty_cache()
        vae_state, metadata = utils.load_torch_file(config["vae"], safe_load=True, return_metadata=True)
        vae = sd.VAE(sd=vae_state, metadata=metadata)
        vae.throw_exception_if_invalid()
        image = (nodes.VAEDecode().decode(vae, samples)[0][0].clamp(0, 1) * 255).to(torch.uint8).cpu().numpy()
    meta = PngImagePlugin.PngInfo()
    if config["lora"]:
        meta.add_itxt("lora_filename", Path(config["lora"]).name)
    meta.add_itxt("test_settings", json.dumps(row, ensure_ascii=False))
    temp = target.with_suffix(".tmp")
    Image.fromarray(image).save(temp, format="PNG", pnginfo=meta)
    temp.replace(target)


def main():
    request = Path(sys.argv[1])
    config = json.loads(request.read_text(encoding="utf-8"))
    setup_comfy(config.get("during_training"))
    import comfy.model_management as mm

    rows = config["rows"]
    for index, row in enumerate(rows, 1):
        emit((index - 1) / len(rows), f"正在生成第 {index}/{len(rows)} 张测试图")
        target = request.parent / f"{row.get('slot', index)}.png"
        try:
            render(config, row, target)
        finally:
            gc.collect()
            mm.unload_all_models()
            mm.soft_empty_cache()
    emit(1, "测试图已保存")


if __name__ == "__main__":
    main()
