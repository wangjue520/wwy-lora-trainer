# -*- coding: utf-8 -*-
"""在 AI Toolkit 的独立环境里跑 run.py，把它的输出翻成训练器认识的样子：

- AI Toolkit 的进度条是「名字:  12%|…| 25/200 [00:10<01:10, 2.5s/it, lr: 1.0e-04 loss: 4.5e-01]」，
  改打成 kohya 格式（steps: 12%|…| 25/200 [00:10<01:10, avr_loss=0.45]），训练页进度和 loss 曲线直接能用
- loss 写 TensorBoard（loss/current、loss/average），训练页的图表从这里读
- 训练完把 <training_folder>/<名字>/ 里存的 LoRA 复制到保存位置：中间存档 <名字>-step000250.safetensors，最终 <名字>.safetensors

用法：python aitk_train.py <run.py> <配置.json> <名字> <训练目录> <保存位置> <日志目录>"""
import glob
import os
import re
import shutil
import subprocess
import sys
import time

RE = re.compile(r"(\d+)%\|[^|]*\|\s*(\d+)/(\d+)\s*\[([\d:]+)<([\d:?]+)([^\]]*)\]")
RE_LOSS = re.compile(r"\bloss:\s*([\d.eE+-]+)")


def main():
    run_py, cfg, name, train_dir, out_dir, logdir = sys.argv[1:7]
    os.makedirs(out_dir, exist_ok=True)
    writer = None
    try:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(log_dir=os.path.join(logdir, "network_train"))
    except Exception as e:  # noqa: BLE001
        print(f"（TensorBoard 不可用，训练页不显示曲线：{e}）", flush=True)
    p = subprocess.Popen([sys.executable, run_py, cfg], cwd=os.path.dirname(run_py), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         stdin=subprocess.DEVNULL)
    losses, last_step, buf = [], -1, b""
    while True:
        ch = p.stdout.read1(4096) if hasattr(p.stdout, "read1") else p.stdout.read(1)
        if not ch:
            break
        buf += ch
        while True:
            j = min([x for x in (buf.find(b"\n"), buf.find(b"\r")) if x >= 0], default=-1)
            if j < 0:
                break
            line, buf = buf[:j].decode("utf-8", errors="replace").strip(), buf[j + 1:]
            if not line:
                continue
            m = RE.search(line)
            if m and line.startswith(name):
                step, total = int(m.group(2)), int(m.group(3))
                lm = RE_LOSS.search(m.group(6))
                if lm:
                    v = float(lm.group(1))
                    if step != last_step:
                        losses.append(v)
                        del losses[:-100]
                        if writer:
                            writer.add_scalar("loss/current", v, step)
                            writer.add_scalar("loss/average", sum(losses) / len(losses), step)
                avg = sum(losses) / len(losses) if losses else 0
                if step != last_step:
                    last_step = step
                    print(f"steps: {m.group(1):>3}%|{'█' * (int(m.group(1)) // 10):10s}| {step}/{total} [{m.group(4)}<{m.group(5)}, avr_loss={avg:.4g}]",
                          flush=True)
                continue
            print(line, flush=True)
    rc = p.wait()
    if writer:
        writer.close()
    # 收集存下来的 LoRA
    src_dir = os.path.join(train_dir, name)
    for f in sorted(glob.glob(os.path.join(src_dir, f"{name}*.safetensors"))):
        b = os.path.basename(f)
        mm = re.match(re.escape(name) + r"_(\d+)\.safetensors$", b)
        dst = os.path.join(out_dir, f"{name}-step{int(mm.group(1)):06d}.safetensors" if mm else b)
        shutil.copy2(f, dst)
        print(f"saving checkpoint: {os.path.basename(dst)}", flush=True)
    sdir = os.path.join(src_dir, "samples")
    if os.path.isdir(sdir):
        dd = os.path.join(out_dir, "sample")
        os.makedirs(dd, exist_ok=True)
        for f in glob.glob(os.path.join(sdir, "*")):
            shutil.copy2(f, dd)
    sys.exit(rc)


if __name__ == "__main__":
    main()
