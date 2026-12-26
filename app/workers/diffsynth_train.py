# -*- coding: utf-8 -*-
"""在 DiffSynth-Studio 的独立环境里跑它的训练脚本，外面包一层，让训练器能像 kohya 引擎一样显示进度、画图、存文件：

- 进度打成 kohya 的格式（steps: 12%|…| 3/24 [00:10<01:10, avr_loss=0.12]、epoch 1/4），训练页的进度条和 loss 曲线直接能用
- loss / 学习率写 TensorBoard（loss/current、loss/average、lr/unet），训练页的图表从这里读
- 每轮保存的 epoch-N.safetensors 改名成 <保存名称>-00000N.safetensors，最后一轮再存一份 <保存名称>.safetensors

用法：python diffsynth_train.py <训练脚本.py> <保存名称> <日志目录> <每几轮保存(0=只存最后)> <保存位置> -- <训练脚本参数…>"""
import json
import os
import runpy
import shutil
import sys
import time


def patch_fp8(cls, fp8_idx):
    """让 DiffSynth 按 model_paths 里的序号（LORA_DS_FP8=0,1）决定哪些模型用 fp8 存。

    引擎的 --fp8_models 只能按「单个文件路径」匹配，官方分片是一个列表，匹配不上，所以要打这个补丁。
    引擎经常给 parse_model_configs 加参数（2026-12-11 加了 extra_model_config_file），这里不照抄它的参数表：
    参数原样转给引擎自己的函数，只在它逐个模型问「怎么存」（parse_vram_config）时按序号改成 fp8。"""
    orig_parse = cls.parse_model_configs

    def parse_model_configs(self, model_paths=None, *args, **kwargs):
        if not model_paths:
            return orig_parse(self, model_paths, *args, **kwargs)
        total = len(json.loads(model_paths))
        want = {i for i in fp8_idx if i < total}
        orig_vram = self.parse_vram_config
        seen = []

        def parse_vram_config(fp8=False, *a, **kw):
            i = len(seen)
            seen.append(i)
            return orig_vram(fp8 or i in want, *a, **kw)

        self.parse_vram_config = parse_vram_config   # 只盖住这一个对象，用完就还原
        try:
            out = orig_parse(self, model_paths, *args, **kwargs)
        finally:
            del self.parse_vram_config
        if len(seen) < total:   # 引擎改了写法，fp8 没生效：直接说清楚，别等到爆显存才发现
            raise RuntimeError("fp8 省显存没有生效：DiffSynth-Studio 引擎的写法变了，和这一版训练器对不上。"
                               "请到「训练器设置」把训练器更新到最新版；已经是最新版的话，请把这段日志发给作者。")
        print(f"fp8 存储：model_paths 第 {sorted(want)} 个", flush=True)
        return out

    cls.parse_model_configs = parse_model_configs


def main():
    script, name, logdir, every, out_dir = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
    os.makedirs(out_dir, exist_ok=True)
    rest = sys.argv[sys.argv.index("--") + 1:]
    sys.argv = [script] + rest
    sys.path.insert(0, os.path.dirname(script))
    epochs = int(rest[rest.index("--num_epochs") + 1]) if "--num_epochs" in rest else 1
    lr = float(rest[rest.index("--learning_rate") + 1]) if "--learning_rate" in rest else 1e-4

    fp8_idx = {int(x) for x in (os.environ.get("LORA_DS_FP8") or "").split(",") if x.strip().isdigit()}
    if fp8_idx:
        import diffsynth.diffusion.training_module as tm
        patch_fp8(tm.DiffusionTrainingModule, fp8_idx)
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
