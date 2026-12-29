# -*- coding: utf-8 -*-
"""将兼容的 ComfyUI PyTorch 安装复制进独立版的 venv。"""
import json
import re
import shutil
import subprocess
import sys
import sysconfig
from importlib import metadata
from pathlib import Path

import paths
import scanner
import settings

# Windows wheel 的运行依赖；pip 仍会解析训练引擎的依赖并补齐缺少的包。
PACKAGES = ("torch", "torchvision", "filelock", "typing_extensions", "sympy", "networkx",
            "jinja2", "fsspec", "mpmath", "markupsafe", "numpy", "pillow")
PROBE = "import json,site,sys,struct; print(json.dumps([list(sys.version_info[:2]),struct.calcsize('P'),site.getsitepackages()]))"


def copy_torch(job, specs, torch_check):
    target = Path(paths.ENV, "Lib", "site-packages")
    config = settings.load()
    configured = config["torch_variant"] if config.get("torch_variant_explicit") else None
    for _, python in scanner.comfy_runtimes():
        copied = set()
        try:
            result = subprocess.check_output([python, "-I", "-X", "utf8", "-c", PROBE],
                                             text=True, encoding="utf-8", timeout=15)
            version, width, sites = json.loads(result.splitlines()[-1])
            if version != list(sys.version_info[:2]) or width != 8 or sysconfig.get_platform() != "win-amd64":
                continue
            source = next((Path(site).resolve() for site in sites if (Path(site) / "torch" / "version.py").is_file()), None)
            if source is None or source == target.resolve():
                continue
            distributions = {re.sub(r"[-_]+", "-", d.metadata["Name"].lower()): d for d in metadata.distributions(path=[str(source)])
                             if d.metadata.get("Name")}
            torch, vision = distributions.get("torch"), distributions.get("torchvision")
            variant = torch.version.split("+")[-1] if torch else ""
            if variant not in ("cu126", "cu128", "cu130") or (configured and variant != configured) or not vision:
                continue
            if specs(variant) != [f"torch=={torch.version}", f"torchvision=={vision.version}"]:
                continue
            job.write(f"发现兼容的 ComfyUI PyTorch {torch.version}，复制到本训练器的独立环境…")
            for name in PACKAGES:
                dist = distributions.get(re.sub(r"[-_]+", "-", name))
                if not dist:
                    continue
                for file in dist.files or ():
                    src = (source / file).resolve()
                    if not src.is_relative_to(source) or not src.is_file() or file.suffix in (".pth", ".pyc"):
                        continue
                    dst = target / src.relative_to(source)
                    if dst.exists():
                        continue
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    copied.add(dst)
                    shutil.copy2(src, dst)
            info = torch_check(job)
            if info and info.get("ok"):
                settings.save({"torch_variant": variant})
                job.write("已验证独立环境可使用 CUDA，ComfyUI 环境保持原样。")
                return info
            job.write("复用后 CUDA 检查未通过，改为官方安装。")
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            job.write(f"无法复用这个 ComfyUI 环境，尝试下一个来源：{exc}")
        for file in copied:
            file.unlink(missing_ok=True)
    return None
