# -*- coding: utf-8 -*-
"""在 DiffSynth-Studio 的独立环境里跑它的训练脚本，外面包一层，让训练器能像 kohya 引擎一样显示进度、画图、存文件：

- 进度打成 kohya 的格式（steps: 12%|…| 3/24 [00:10<01:10, avr_loss=0.12]、epoch 1/4），训练页的进度条和 loss 曲线直接能用
- loss / 学习率写 TensorBoard（loss/current、loss/average、lr/unet），训练页的图表从这里读
- 每轮保存的 epoch-N.safetensors 改名成 <保存名称>-00000N.safetensors，最后一轮再存一份 <保存名称>.safetensors

用法：python diffsynth_train.py <训练脚本.py> <保存名称> <日志目录> <每几轮保存(0=只存最后)> <保存位置> -- <训练脚本参数…>"""
import os
import runpy
import shutil
import sys
import time


def main():
    script, name, logdir, every, out_dir = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
    os.makedirs(out_dir, exist_ok=True)
    rest = sys.argv[sys.argv.index("--") + 1:]
    sys.argv = [script] + rest
    sys.path.insert(0, os.path.dirname(script))
    epochs = int(rest[rest.index("--num_epochs") + 1]) if "--num_epochs" in rest else 1
    lr = float(rest[rest.index("--learning_rate") + 1]) if "--learning_rate" in rest else 1e-4

    # --fp8_models 只能按「单个文件路径」匹配，官方分片是一个列表匹配不上：按 model_paths 里的序号指定（LORA_DS_FP8=0,1）
    fp8_idx = {int(x) for x in (os.environ.get("LORA_DS_FP8") or "").split(",") if x.strip().isdigit()}
    if fp8_idx:
        import json as _json
        import diffsynth.diffusion.training_module as tm
        from diffsynth.core import ModelConfig
        orig_parse = tm.DiffusionTrainingModule.parse_model_configs

        def parse_model_configs(self, model_paths, model_id_with_origin_paths, fp8_models=None, offload_models=None,
                                quant_options=None, device="cpu"):
            if not model_paths:
                return orig_parse(self, model_paths, model_id_with_origin_paths, fp8_models, offload_models, quant_options, device)
            quant_map = self.parse_quant_options(quant_options)
            out = []
            for i, path in enumerate(_json.loads(model_paths)):
                vc = self.parse_vram_config(fp8=i in fp8_idx, offload=False, device=device)
                out.append(ModelConfig(path=path, quantize=self.get_quant_config(quant_map, path), **vc))
            print(f"fp8 存储：model_paths 第 {sorted(fp8_idx)} 个", flush=True)
            return out

        tm.DiffusionTrainingModule.parse_model_configs = parse_model_configs
    import diffsynth.diffusion.runner as runner
    import diffsynth.diffusion.logger as dlog
    writer = None
    try:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(log_dir=os.path.join(logdir, "network_train"))
    except Exception as e:  # noqa: BLE001
        print(f"（TensorBoard 不可用，训练页不显示曲线：{e}）", flush=True)
    st = {"step": 0, "total": 0, "t0": time.time(), "losses": [], "epoch": 0}

    def hms(s):
        s = int(s)
        return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60:02d}:{s % 60:02d}"

    class Prog:
        """替换 runner 里的 tqdm：数步数、打印 kohya 格式的进度。"""

        def __init__(self, it, *a, **k):
            self.it = it
            try:
                n = len(it)
            except TypeError:
                n = 0
            if not st["total"]:
                st["total"] = n * epochs
            st["epoch"] += 1
            print(f"epoch {st['epoch']}/{epochs}", flush=True)

        def __iter__(self):
            for x in self.it:
                yield x

    runner.tqdm = Prog
    orig_step = dlog.ModelLogger.on_step_end

    def on_step_end(self, accelerator, model, save_steps=None, **kw):
        loss = kw.get("loss")
        v = float(loss.detach().float().item()) if hasattr(loss, "detach") else (float(loss) if loss is not None else None)
        st["step"] += 1
        if v is not None:
            st["losses"].append(v)
            st["losses"] = st["losses"][-200:]
        avg = sum(st["losses"]) / max(1, len(st["losses"]))
        el = time.time() - st["t0"]
        tot = max(st["total"], st["step"])
        eta = el / st["step"] * (tot - st["step"])
        pct = int(st["step"] * 100 / tot)
        print(f"steps: {pct:3d}%|{'█' * (pct // 10):10s}| {st['step']}/{tot} [{hms(el)}<{hms(eta)}, {el / st['step']:.2f}s/it, avr_loss={avg:.4g}]",
              flush=True)
        if writer and v is not None and accelerator.is_main_process:
            writer.add_scalar("loss/current", v, st["step"])
            writer.add_scalar("loss/average", avg, st["step"])
            writer.add_scalar("lr/unet", lr, st["step"])
        return orig_step(self, accelerator, model, save_steps, **kw)

    dlog.ModelLogger.on_step_end = on_step_end
    orig_save = dlog.ModelLogger.save_model

    base_tag = os.environ.get("LORA_DS_BASE") or "diffsynth"
    rank = int(rest[rest.index("--lora_rank") + 1]) if "--lora_rank" in rest else 32

    def to_comfy(path):
        """DiffSynth（peft）存的键是 transformer_blocks.0.attn.to_q.lora_A.default.weight，ComfyUI / WebUI 认
        diffusion_model.transformer_blocks.0.attn.to_q.lora_A.weight：改名、补 alpha（= rank，强度不变）、写上底模信息。"""
        import torch
        from safetensors.torch import load_file, save_file
        sd = load_file(path)
        out, mods = {}, set()
        for k, v in sd.items():
            k2 = k.replace(".default.weight", ".weight")
            if not k2.startswith("diffusion_model."):
                k2 = "diffusion_model." + k2
            out[k2] = v
            if ".lora_A." in k2:
                mods.add(k2.split(".lora_A.")[0])
        for m in mods:
            out[m + ".alpha"] = torch.tensor(float(rank))
        meta = {"ss_network_dim": str(rank), "ss_network_alpha": str(rank), "ss_base_model_version": base_tag,
                "ss_network_module": "diffsynth.lora", "modelspec.architecture": base_tag + "/lora"}
        save_file(out, path, metadata=meta)

    def save_model(self, accelerator, model, file_name):
        orig_save(self, accelerator, model, file_name)
        if not accelerator.is_main_process or not file_name.startswith("epoch-"):
            return
        ep = int(file_name[len("epoch-"):].split(".")[0]) + 1
        src = os.path.join(self.output_path, file_name)
        if not os.path.isfile(src):
            return
        try:
            to_comfy(src)
        except Exception as e:  # noqa: BLE001
            print(f"（转成 ComfyUI 格式失败，保留原格式：{e}）", flush=True)
        if ep == epochs:
            shutil.copy2(src, os.path.join(out_dir, name + ".safetensors"))
        if every > 0 and ep % every == 0 and ep != epochs:
            os.replace(src, os.path.join(out_dir, f"{name}-{ep:06d}.safetensors"))
        else:
            os.remove(src)
        print(f"saving checkpoint: {name}-{ep:06d}", flush=True)

    dlog.ModelLogger.save_model = save_model
    runpy.run_path(script, run_name="__main__")
    if writer:
        writer.close()


if __name__ == "__main__":
    main()
