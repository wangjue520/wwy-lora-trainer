# -*- coding: utf-8 -*-
"""可选训练引擎（按需安装，各用各的环境）：DiffSynth-Studio、AI Toolkit。

它们的依赖（transformers / diffusers / peft / torch 版本）和 kohya 两个引擎不一样，装进主训练环境会互相打架，
所以每个引擎一个独立的 venv：envs/<名字>/。代码放 engines/<名字>/，和主引擎一样支持 git / zip 两种获取方式。
不进「一键更新」的自动同步（没装的人不用下载），在「训练器设置 → 可选训练引擎」里手动安装 / 更新。"""
import json
import os
import shutil

import envsetup
import netpick
import paths
import settings

ENVS = os.path.join(paths.ROOT, "envs")

EXTRA = {
    "diffsynth": {"label": "DiffSynth-Studio", "repo": "https://github.com/modelscope/DiffSynth-Studio", "branch": "main",
                  "dir": os.path.join(paths.ENGINES, "DiffSynth-Studio"),
                  "desc": "魔搭官方的训练框架：Qwen-Image-2.1（生图 + 编辑）等。",
                  "pip": [["-e", "{dir}"], ["peft", "pandas", "modelscope", "accelerate", "safetensors", "tensorboard"]],
                  "check": "import diffsynth, peft; print('ok')", "size_gb": 4.5},
    "ai-toolkit": {"label": "AI Toolkit（ostris）", "repo": "https://github.com/ostris/ai-toolkit", "branch": "main",
                   "dir": os.path.join(paths.ENGINES, "ai-toolkit"),
                   "desc": "ostris 的训练框架：LTX-2 / 2.3、FLUX.2 Klein、Qwen-Image-2.1、MiniMax H3 等（备用引擎）。",
                   "pip": [["-r", "{relaxed}"]], "check": "from jobs import ExtensionJob; print('ok')", "size_gb": 6.0, "torch_audio": True,
                   # 上游钉死的几个版本没有 Python 3.13 的安装包（scipy 1.12 要现场编译会失败）或和 torch 2.11 对不上：放宽成「不低于」
                   "requirements": ["requirements_base.txt", "requirements.txt"],
                   "relax": {"scipy": "scipy>=1.12", "torchcodec": "torchcodec", "torchao": "torchao>=0.10", "matplotlib": "matplotlib>=3.10"}},
}


def env_dir(name):
    return os.path.join(ENVS, name)


def env_python(name):
    d = env_dir(name)
    p = os.path.join(d, "Scripts", "python.exe") if os.name == "nt" else os.path.join(d, "bin", "python")
    return p if os.path.isfile(p) else None


def _stamp(name):
    return os.path.join(env_dir(name), "lora_engine_ok.json")


def installed(name):
    return bool(env_python(name)) and os.path.isfile(_stamp(name)) and os.path.isdir(EXTRA[name]["dir"])


def status():
    out = {}
    for k, e in EXTRA.items():
        st = {}
        if os.path.isfile(_stamp(k)):
            try:
                st = json.load(open(_stamp(k), encoding="utf-8"))
            except ValueError:
                st = {}
        out[k] = {"label": e["label"], "desc": e["desc"], "installed": installed(k), "size_gb": e["size_gb"],
                  "commit": envsetup.head(k) if os.path.isdir(e["dir"]) else None, "time": st.get("time")}
    return out


def _pip(job, py, args, cwd=None):
    """在这个引擎的环境里 pip install，镜像源按测速排序，一个失败换下一个。"""
    explicit = any(a in ("-i", "--index-url", "-f", "--find-links") for a in args)
    routes = [(None, None, "指定源")] if explicit else (netpick.rank_pip() or [(settings.pip_index(), None, "默认")])
    for idx, proxy, label in routes:
        cmd = [py, "-m", "pip", "install", "--progress-bar", "off"] + args + (["-i", idx] if idx else [])
        env = netpick.proxy_env(envsetup._env(), proxy) if idx else envsetup._env()
        if job.run_cmd(cmd, cwd=cwd, env=env) == 0:
            return
        if job.stop_flag:
            raise RuntimeError("已取消")
        job.write(f"⚠ 这个源（{label}）安装失败，换下一个")
    raise RuntimeError("pip 安装失败：" + " ".join(args))


def install(job, name, update=False):
    """装 / 修复 / 更新一个可选引擎：代码 → 独立 venv → 和主训练环境同一版 CUDA PyTorch → 引擎依赖 → 检查能不能 import。"""
    e = EXTRA[name]
    envsetup.ENGINE_REGISTRY_EXTRA[name] = e   # 让 envsetup.fetch_engine / head 认得这个引擎
    job.set_progress(0.02, f"下载 {e['label']} 代码")
    envsetup.fetch_engine(job, name, update=update)
    py = env_python(name)
    if not py:
        job.set_progress(0.1, "创建独立环境")
        base = paths.base_python()
        os.makedirs(ENVS, exist_ok=True)
        if job.run_cmd([base, "-m", "venv", env_dir(name)], env=envsetup._env()) != 0 or not env_python(name):
            shutil.rmtree(env_dir(name), ignore_errors=True)
            raise RuntimeError("创建独立环境失败（Python 缺 venv 模块）")
        py = env_python(name)
    job.set_progress(0.15, "安装 PyTorch（和主训练环境同一版本）")
    v = settings.load().get("torch_variant") or "cu128"
    ok = False
    for src, proxy, label in (netpick.rank_torch(v) or [(s, None, "默认") for s in envsetup.torch_sources()]):
        job.write(f"安装 PyTorch（{label}）")
        env = netpick.proxy_env(envsetup._env(), proxy)
        specs = envsetup.torch_specs(v) + ([f"torchaudio=={envsetup.TORCH_VERSION}+{v}"] if e.get("torch_audio") else [])
        if job.run_cmd([py, "-m", "pip", "install", "--progress-bar", "off"] + specs + src, env=env) == 0:
            ok = True
            break
    if not ok:
        raise RuntimeError("PyTorch 安装失败")
    pin = os.path.join(env_dir(name), "torch_pin.txt")
    with open(pin, "w", encoding="utf-8") as f:
        f.write(f"torch=={envsetup.TORCH_VERSION}+{v}\ntorchvision=={envsetup.TORCHVISION_VERSION}+{v}\n"
                + (f"torchaudio=={envsetup.TORCH_VERSION}+{v}\n" if e.get("torch_audio") else ""))
    relaxed = os.path.join(env_dir(name), "requirements_relaxed.txt")
    if e.get("requirements"):
        lines = []
        for rf in e["requirements"]:
            for ln in open(os.path.join(e["dir"], rf), encoding="utf-8").read().splitlines():
                s = ln.strip()
                if not s or s.startswith("#") or s.startswith("-r"):
                    continue
                pkg = s.split("==")[0].split(">=")[0].strip().lower()
                lines.append(e.get("relax", {}).get(pkg, s))
        with open(relaxed, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
    for i, args in enumerate(e["pip"]):
        job.set_progress(0.5 + 0.4 * i / len(e["pip"]), f"安装 {e['label']} 依赖")
        args = [a.replace("{dir}", e["dir"]).replace("{relaxed}", relaxed) for a in args]
        _pip(job, py, args + ["-c", pin], cwd=e["dir"])
    if os.name == "nt" and e.get("torch_audio"):
        try:   # int8 ConvRot 的加速内核（AI Toolkit 量化 H3 / 千问 2.1 用）；装不上只是慢一些
            _pip(job, py, ["triton-windows>=3.7,<3.8", "-c", pin])
        except Exception as ex:  # noqa: BLE001
            job.write(f"triton 没装上（不影响训练，只是 int8 量化慢一些）：{ex}")
    job.set_progress(0.95, "检查环境")
    if job.run_cmd([py, "-c", e["check"]], cwd=e["dir"], env=envsetup._env()) != 0:
        raise RuntimeError(f"{e['label']} 装好了但导入失败，看上面的日志")
    import time
    json.dump({"time": time.time(), "commit": envsetup.head(name)}, open(_stamp(name), "w", encoding="utf-8"))
    job.write(f"{e['label']} 安装完成")
    return status()[name]


envsetup.ENGINE_REGISTRY_EXTRA.update(EXTRA)
