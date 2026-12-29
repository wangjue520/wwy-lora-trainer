# -*- coding: utf-8 -*-
"""Windows 独立版的诊断和安装入口。"""
import argparse
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import traceback


ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "data" / "deployment.log"
sys.path.insert(0, str(ROOT / "app"))


def redact(text):
    text = re.sub(r"(https?://)[^\s/@]+@(?=[^\s/])", r"\1已隐藏@", text)
    return re.sub(r"(?i)\b(?:hf_[A-Za-z0-9]{15,}|sk-[A-Za-z0-9_-]{15,})\b", "已隐藏凭据", text)


def report(message):
    line = redact(str(message).rstrip())
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def diagnose_exit(output):
    if re.search(r"no space|disk full|磁盘空间不足|winerror 112", output, re.I):
        return "磁盘空间不足。清理独立版所在磁盘后再重试。"
    if re.search(r"access is denied|permissionerror|winerror 5|拒绝访问", output, re.I):
        return "目录或文件无法写入。把发行包完整放到当前用户有写入权限的位置，检查文件是否被占用。"
    if re.search(r"SSL|certificate|timed out|HTTP.*(?:403|429|5\d\d)|connection|网络", output, re.I):
        return "至少一条下载线路有连接、证书或限流错误。请检查代理、系统时间及日志中失败的下载地址。"
    if re.search(r"DLL load failed|winerror (126|127)|cuda.*(?:not|error)", output, re.I):
        return "原生依赖或 CUDA 初始化失败。检查 NVIDIA 驱动、PyTorch 版本及 VC++ x64 运行库。"
    if re.search(r"no matching distribution|resolutionimpossible|no module named", output, re.I):
        return "依赖包缺失或版本不匹配。请把最后一段错误、Python 版本和 CUDA 版本一起提供给 AI。"
    return "请查看上方最后一条具体错误，并附上本次部署日志。"


def run(script, args):
    cmd = [sys.executable, "-I", "-X", "utf8", "-u", str(ROOT / script), *args]
    recent = []
    with subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          encoding="utf-8", errors="replace") as p:
        for line in p.stdout:
            recent = (recent + [line])[-80:]
            report(line)
        code = p.wait()
    if code:
        report(f"[失败] {script} 退出码 {code}。{diagnose_exit(''.join(recent))}")
    return code


def main():
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="只诊断，不安装、不打开网页")
    mode.add_argument("--install", action="store_true", help="安装独立训练环境，然后打开网页")
    mode.add_argument("--repair", action="store_true", help="修复独立训练环境，然后打开网页")
    ap.add_argument("--torch", choices=("cu126", "cu128", "cu130"), help="安装或修复时固定 CUDA 版本")
    args, forwarded = ap.parse_known_args()
    (ROOT / "data").mkdir(exist_ok=True)
    from datetime import datetime
    report(f"\n===== {datetime.now():%Y-%m-%d %H:%M:%S} · WWY LoRA 训练器资源诊断 =====")
    try:
        missing = [p for p in ("version.json", "app/main.py", "app/envsetup.py", "web/index.html", "scripts/setup_env.py")
                   if not (ROOT / p).is_file()]
        if missing:
            raise ValueError("发行包文件缺失：" + "、".join(missing) + "。请完整解压后再启动。")
        if struct.calcsize("P") != 8 or sys.version_info < (3, 10):
            raise ValueError("需要 64 位 Python 3.10 或以上，请恢复发行包自带的便携 Python。")

        import envsetup
        import gpu
        import paths
        import scanner
        import settings

        for folder in (Path(paths.DATA), Path(settings.load()["output_dir"]), ROOT / "engines"):
            folder.mkdir(parents=True, exist_ok=True)
            from tempfile import TemporaryFile
            with TemporaryFile(dir=folder) as f:
                f.write(b"ok")
                f.flush()
        free = shutil.disk_usage(ROOT).free / 1024 ** 3
        report(f"[通过] Python {sys.version.split()[0]} · 64 位 · 目标磁盘剩余 {free:.1f} GiB")
        cards = gpu.info().get("all") or []
        report("[显卡] " + ("、".join(f"{g['name']} {g['total_gb']} GB" for g in cards)
                             if cards else "未检测到 NVIDIA 显卡或驱动，仍可打开界面。"))
        installs = scanner.known_installs()
        comfy = [item["path"] for item in installs if item["type"] == "comfyui"]
        runtimes = list(scanner.comfy_runtimes())
        report("[ComfyUI] " + ("、".join(comfy) if comfy else "未找到现有安装。训练器仍可独立工作。"))
        report(f"[复用] 发现 {len(runtimes)} 个 ComfyUI Python 环境和 {len(scanner.model_dirs())} 个模型目录。")
        for engine, pinned in envsetup.pins().items():
            actual = envsetup.head(engine)
            report(f"[引擎] {engine} · " + (actual[:12] if actual == pinned else
                   f"需要安装或同步（实际 {str(actual or '缺失')[:12]}，要求 {pinned[:12]}）"))
        if paths.env_python():
            info = envsetup.status()
            report(f"[独立环境] PyTorch {info.get('torch') or '未完成安装'} · CUDA {info.get('cuda') or '待验证'}")
            if args.check:
                probe = [paths.env_python(), "-c", "import torch; print(torch.__version__, torch.cuda.is_available()); raise SystemExit(not torch.cuda.is_available())"]
                result = subprocess.run(probe, capture_output=True, encoding="utf-8", errors="replace", timeout=45, env=settings.child_env())
                report(result.stdout + result.stderr)
                if result.returncode:
                    report("[提示] CUDA 训练检查未通过。请查看上面的错误或运行 --repair。")
        else:
            report("[独立环境] 尚未安装。可进入设置点「安装训练环境」，或用 --install 安装并保留完整日志。")
        if args.check:
            return 0
        if args.install or args.repair:
            if free < 8 and not paths.env_python():
                raise ValueError("磁盘空间不足：新训练环境建议至少留出 8 GiB。")
            setup = (["--repair"] if args.repair else []) + (["--torch", args.torch] if args.torch else [])
            if code := run("scripts/setup_env.py", setup):
                return code
        return run("app/main.py", forwarded)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        report(f"[失败] {exc}\n{diagnose_exit(str(exc))}")
        report(traceback.format_exc())
        return 1


if __name__ == "__main__":
    sys.exit(main())
