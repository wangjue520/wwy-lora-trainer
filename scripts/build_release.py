# -*- coding: utf-8 -*-
"""构建干净的 Windows 集成版和独立版，允许包含当前工作区中的功能改动。"""
import argparse
import json
from pathlib import Path, PurePosixPath
import shutil
import subprocess
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
ENTRY = "启动LoRA训练器.bat"
DIRECTORIES = {"app", "moss_trainer", "scripts", "web"}
ROOT_FILES = {ENTRY, "version.json", "commit.txt", "README.md", "README-Linux.md", "install.sh", "start.sh", "stop.sh", "run.sh"}
PORTABLE = {"DLLs", "include", "Lib", "libs", "tcl", "LICENSE.txt", "python.exe", "python3.dll",
            "python313.dll", "pythonw.exe", "vcruntime140_1.dll", "vcruntime140.dll"}
BAT = r"""@echo off
setlocal
chcp 65001 >nul
pushd "%~dp0"
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\windows_start.ps1" %*
set "RESULT=%ERRORLEVEL%"
popd
if not "%RESULT%"=="0" if "%~1"=="" pause
exit /b %RESULT%
"""


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args]).decode("utf-8").strip()


def tracked(root, local=False):
    options = ("--cached", "--others", "--exclude-standard", "--", *DIRECTORIES, *ROOT_FILES) if local else ("--cached",)
    return set(subprocess.check_output(["git", "-C", str(root), "ls-files", "-z", *options]).decode("utf-8").split("\0")) - {""}


def put(src, target):
    if not src.is_file() or src.is_symlink():
        raise ValueError(f"发行包源文件不存在或为符号链接：{src}")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, target)


def build(destination, profile, python):
    if destination.exists():
        raise FileExistsError(f"目标已存在：{destination}。请选择另一个目录，避免覆盖部署或用户配置。")
    version = json.loads((ROOT / "version.json").read_text("utf-8"))
    sources = tracked(ROOT, local=True)
    destination.mkdir(parents=True)
    for rel in sorted(sources):
        p = PurePosixPath(rel)
        if rel not in ROOT_FILES and p.parts[0] not in DIRECTORIES:
            continue
        if "__pycache__" not in p.parts and p.suffix not in (".pyc", ".pyo", ".tmp", ".log"):
            put(ROOT / p, destination / p)
    for name, pin in version["engines"].items():
        source = ROOT / "engines" / name
        if git(source, "rev-parse", "HEAD") != pin:
            raise ValueError(f"{name} 当前提交不等于 version.json 中的固定版本")
        target = destination / "engines" / name
        for rel in sorted(tracked(source)):
            put(source / rel, target / rel)
        (target / ".zip_version").write_text(f"release {pin}\n", encoding="utf-8")
    for entry in python.iterdir():
        if entry.name not in PORTABLE:
            continue
        target = destination / "python" / entry.name
        if entry.is_dir():
            shutil.copytree(entry, target, ignore=shutil.ignore_patterns("site-packages", "__pycache__", "*.pyc", "*.pdb"))
        else:
            put(entry, target)
    for required in ("python/python.exe", "python/Lib/ensurepip", "app/main.py", "scripts/setup_env.py", "web/index.html"):
        if not (destination / required).exists():
            raise ValueError(f"缺少发行资源：{required}")
    build_info = {"profile": profile, "version": version["version"], "source_commit": git(ROOT, "rev-parse", "HEAD"),
                  "includes_workspace_changes": True}
    (destination / "release.json").write_text(json.dumps(build_info, ensure_ascii=False, indent=2) + "\n", "utf-8")
    if profile == "standalone":
        (destination / ENTRY).write_bytes(BAT.replace("\n", "\r\n").encode("ascii"))
        ps = destination / "scripts" / "windows_start.ps1"
        ps.write_text(ps.read_text(encoding="utf-8-sig"), encoding="utf-8-sig")
    print(f"{profile}: {destination}")


def archive(directory, output):
    with ZipFile(output, mode="x", compression=ZIP_DEFLATED, compresslevel=5) as z:
        for p in sorted(directory.rglob("*")):
            if p.is_file():
                z.write(p, (Path(directory.name) / p.relative_to(directory)).as_posix())
    print(f"launcher ZIP: {output}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--launcher-dir", type=Path, required=True)
    ap.add_argument("--standalone-dir", type=Path, required=True)
    ap.add_argument("--launcher-zip", type=Path, required=True)
    ap.add_argument("--python", type=Path, default=ROOT / "python")
    args = ap.parse_args()
    for path in (args.launcher_dir, args.standalone_dir, args.launcher_zip):
        if path.exists():
            ap.error(f"目标已存在：{path}")
    build(args.launcher_dir, "launcher", args.python)
    build(args.standalone_dir, "standalone", args.python)
    archive(args.launcher_dir, args.launcher_zip)
