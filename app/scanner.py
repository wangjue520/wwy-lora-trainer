# -*- coding: utf-8 -*-
"""在电脑里找 WebUI / ComfyUI / WWY 启动器共享模型库，列出其中的底模文件并按内容分类。

结果缓存在 data/installs.json（安装位置）和 data/model_cache.json（每个文件的分类，按大小+修改时间失效）。"""
import json
import os
from pathlib import Path
import re
import string
import threading
import time

import paths
import safetensors_meta as stm
import settings

INSTALLS_FILE = os.path.join(paths.DATA, "installs.json")
CACHE_FILE = os.path.join(paths.DATA, "model_cache.json")

SKIP_DIRS = {
    "windows", "program files", "program files (x86)", "programdata", "$recycle.bin", "system volume information",
    "appdata", "node_modules", ".git", "venv", ".venv", "env", "python", "site-packages", "__pycache__",
    "outputs", "output", "steamapps", "recovery", "msocache", "perflogs", "$windows.~ws", "$winreagent",
    "repositories", "extensions", "custom_nodes", "embeddings", "cache", ".cache", "tmp", "temp",
    # Linux 上的系统目录 / Python 发行版，进去只会浪费时间
    "proc", "sys", "dev", "run", "snap", "boot", "usr", "bin", "sbin", "lib", "lib64", "etc", "var", "srv",
    "miniconda3", "anaconda3", "miniforge3", "conda", "pkgs", "docs", "man", "share", "include",
}
MAX_DEPTH = 4

# 各类安装里存放底模的子目录
WEBUI_DIRS = ["models/Stable-diffusion", "models/diffusion_models", "models/unet", "models/text_encoder",
              "models/text_encoders", "models/VAE", "models/vae", "models/clip", "models/MOSS-Image"]
COMFY_DIRS = ["models/checkpoints", "models/diffusion_models", "models/unet", "models/text_encoders",
              "models/clip", "models/vae"]
LIB_DIRS = ["checkpoints", "diffusion_models", "unet", "text_encoders", "clip", "vae", "Stable-diffusion",
            "text_encoder", "VAE", "MOSS-Image"]   # MOSS-Image：sd-forge-moss-image 插件放官方仓库 / 量化单文件的位置

_lock = threading.Lock()
_scan_state = {"running": False, "started": 0, "found": 0, "current": ""}


def _read_json(p, d):
    try:
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return d


_wlock = threading.Lock()


def _write_json(p, d):
    with _wlock:
        tmp = f"{p}.{threading.get_ident()}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(d, f, ensure_ascii=False, indent=1)
        os.replace(tmp, p)


# ---------------- 找安装位置 ----------------
def _sig(path, names):
    try:
        entries = {e.lower() for e in os.listdir(path)}
    except OSError:
        return None
    if ("webui.bat" in entries or "webui.sh" in entries) and "modules" in entries and "models" in entries:
        return "webui"
    if "main.py" in entries and "comfy" in entries and "folder_paths.py" in entries:
        return "comfyui"
    has_cfg = "launcher_config.json" in entries or os.path.isfile(os.path.join(path, "launcher_data", "launcher_config.json"))
    has_code = "webview_api.py" in entries or os.path.isfile(os.path.join(path, "app", "webview_api.py"))
    if (has_cfg and ("webview_api.py" in entries or "app" in entries)) or ("启动wwy启动器.bat" in entries and has_code):
        return "launcher"
    return None


def _walk(root, depth, out):
    if depth > MAX_DEPTH:
        return
    _scan_state["current"] = root
    kind = _sig(root, None)
    if kind:
        out.append({"type": kind, "path": root})
        _scan_state["found"] = len(out)
        if kind in ("webui", "comfyui"):
            # 安装目录里面不用再深找，但 WWY 启动器常被放在 WebUI 文件夹里，看一层子目录
            try:
                with os.scandir(root) as it:
                    for e in it:
                        if e.is_dir(follow_symlinks=False) and _sig(e.path, None) == "launcher":
                            out.append({"type": "launcher", "path": e.path})
            except OSError:
                pass
            return
    try:
        with os.scandir(root) as it:
            subs = [e.path for e in it if e.is_dir(follow_symlinks=False) and e.name.lower() not in SKIP_DIRS
                    and not e.name.startswith(".")]
    except OSError:
        return
    for s in subs:
        _walk(s, depth + 1, out)


def _drives():
    """从哪些目录开始找 WebUI / ComfyUI。Windows 是盘符；Linux 是 home、数据盘这些常见位置。"""
    if os.name == "nt":
        return [f"{d}:\\" for d in string.ascii_uppercase if os.path.isdir(f"{d}:\\")]
    roots = [os.path.expanduser("~"), "/root", "/workspace", "/data", "/mnt", "/opt", "/home"]
    res, seen = [], set()
    for p in roots:
        if not p or not os.path.isdir(p):
            continue
        rp = os.path.realpath(p)
        if rp in seen:
            continue
        seen.add(rp)
        res.append(p)
    for parent in ("/home", "/mnt", "/workspace"):   # 每个用户目录 / 挂载的数据盘
        try:
            for e in os.scandir(parent):
                if e.is_dir(follow_symlinks=False) and os.path.realpath(e.path) not in seen:
                    seen.add(os.path.realpath(e.path))
                    res.append(e.path)
        except OSError:
            pass
    return res


def resolve_launcher_path(base, p):
    """启动器分发模式把实例 / 共享模型库存成相对启动器目录的路径（如 ..\\ComfyUI），按启动器目录换算成绝对路径。"""
    if not isinstance(p, str):
        return ""
    raw = p.strip().strip('"')
    if not raw or "://" in raw:
        return ""
    if os.path.isabs(raw) or re.match(r"^[A-Za-z]:[\\/]", raw) or raw.startswith(("\\\\", "//")):
        return os.path.normpath(raw)
    if re.match(r"^[A-Za-z]:", raw):   # 「C:foo」这种盘符相对路径，不认
        return raw
    return os.path.normpath(os.path.join(base, raw.replace("\\", "/")))


def _parse_launcher(path):
    """WWY 启动器：取各实例根目录和共享模型库路径。"""
    res = []
    for p in (os.path.join(path, "launcher_config.json"), os.path.join(path, "launcher_data", "launcher_config.json")):
        cfg = _read_json(p, None)
        if not cfg:
            continue
        lib = resolve_launcher_path(path, cfg.get("model_library_path"))
        if lib and cfg.get("model_library_enabled", True) and os.path.isdir(lib):
            res.append({"type": "library", "path": lib, "from": path})
        insts = list(cfg.get("instances") or [])
        if cfg.get("webui_root"):
            insts.append(cfg)
        for inst in insts:
            r = resolve_launcher_path(path, inst.get("webui_root"))
            if r and os.path.isdir(r):
                t = "comfyui" if (inst.get("webui_branch") == "comfyui" or os.path.isfile(os.path.join(r, "main.py"))) else "webui"
                res.append({"type": t, "path": r, "from": path})
    return res


def _extra_installs():
    """环境变量、训练器邻近目录、以及用户手动添加的搜索目录里的启动器 / WebUI / ComfyUI（不受全盘扫描深度限制）。"""
    out, seen = [], set()

    def check(p, force_kind=None):
        if not p or not os.path.isdir(p):
            return
        k = os.path.normcase(os.path.abspath(p))
        if k in seen:
            return
        kind = force_kind or _sig(p, None)
        if kind:
            seen.add(k)
            out.append({"type": kind, "path": p})

    ld = launcher_from_env()
    if ld:
        check(ld, "launcher")
    for path in os.environ.get("WWY_COMFYUI_DIR", "").split(os.pathsep):
        check(path.strip().strip('"'))
    if paths.STANDALONE and os.name == "nt":
        for drive in _drives():
            for parent in (drive, os.path.join(drive, "comfyui"), os.path.join(drive, "AI")):
                for child in ("ComfyUI", os.path.join("ComfyUI_windows_portable", "ComfyUI")):
                    check(os.path.join(parent, child))
    parent = os.path.dirname(os.path.abspath(paths.ROOT))
    dirs_to_peek = [parent] if parent and os.path.isdir(parent) else []
    for d in settings.load().get("extra_search_dirs") or []:
        if d and os.path.isdir(d):
            check(d)
            dirs_to_peek.append(d)
    for base in dirs_to_peek:
        try:
            with os.scandir(base) as it:
                for e in it:
                    if e.is_dir(follow_symlinks=False) and not e.name.startswith(".") and e.name.lower() not in SKIP_DIRS:
                        check(e.path)
        except OSError:
            pass
    gp = os.path.dirname(parent) if parent else ""
    if gp and gp != parent and os.path.isdir(gp):
        for name in ("wwy-launcher", "forge-webui-launcher", "WWY启动器", "WWY 启动器"):
            check(os.path.join(gp, name))
    return out


def scan_installs():
    """全盘找一遍（后台线程调用）。"""
    with _lock:
        if _scan_state["running"]:
            return
        _scan_state.update(running=True, started=time.time(), found=0)
    try:
        out = []
        for d in _drives():
            _walk(d, 0, out)
        out.extend(_extra_installs())
        extra = []
        for it in out:
            if it["type"] == "launcher":
                extra += _parse_launcher(it["path"])
        seen, res = set(), []
        for it in out + extra:
            key = os.path.normcase(os.path.abspath(it["path"]))
            if key in seen:
                continue
            seen.add(key)
            res.append(it)
        _write_json(INSTALLS_FILE, {"time": time.time(), "items": res})
    finally:
        _scan_state["running"] = False


def scan_state():
    d = dict(_scan_state)
    d["installs"] = _read_json(INSTALLS_FILE, {}).get("items", [])
    return d


def launcher_from_env():
    """WWY 启动器的「LoRA 训练器」页启动训练器时，用 WWY_LAUNCHER_DIR 告诉训练器启动器在哪。"""
    d = (os.environ.get("WWY_LAUNCHER_DIR") or "").strip()
    return d if d and os.path.isdir(d) else ""


def launcher_unknown():
    """启动我们的启动器还不在上次搜索的结果里（训练器以前单独用过，后来改从启动器启动）。"""
    ld = launcher_from_env()
    if not ld:
        return False
    key = os.path.normcase(os.path.abspath(ld))
    return not any(os.path.normcase(os.path.abspath(it["path"])) == key
                   for it in _read_json(INSTALLS_FILE, {}).get("items", []) if it.get("type") == "launcher")


def start_scan_async():
    threading.Thread(target=scan_installs, daemon=True).start()


# ---------------- 模型目录 ----------------
def _webui_arg_dirs(root):
    """webui-user.bat / webui-user.sh 里 --ckpt-dir(s) / --vae-dir / --text-encoder-dir 指定的目录。"""
    res = []
    for fn in ("webui-user.bat", "webui-user.sh"):
        try:
            txt = open(os.path.join(root, fn), "r", encoding="utf-8", errors="ignore").read()
        except OSError:
            continue
        for m in re.finditer(r'--(?:ckpt-dirs?|vae-dirs?|text-encoder-dirs?|unet-dirs?)\s+("([^"]+)"|(\'([^\']+)\')|(\S+))', txt):
            p = m.group(2) or m.group(4) or m.group(5)
            if p and os.path.isdir(p):
                res.append(p)
    return res


def _comfy_extra_dirs(root):
    """extra_model_paths.yaml（只做够用的简单解析，不依赖 PyYAML）。"""
    res = []
    p = os.path.join(root, "extra_model_paths.yaml")
    if not os.path.isfile(p):
        return res
    base, block, values = root, None, []
    keys = {"checkpoints", "diffusion_models", "unet", "text_encoders", "clip", "vae"}

    def add_section():
        for value in values:
            folder = os.path.abspath(os.path.join(base, value))
            if os.path.isdir(folder):
                res.append(folder)

    try:
        with open(p, encoding="utf-8-sig", errors="replace") as f:
            for line in f:
                s = line.split(" #", 1)[0].rstrip()
                if not s.strip() or s.lstrip().startswith("#"):
                    continue
                indent = len(s) - len(s.lstrip())
                if block is not None and indent > block:
                    values.append(s.strip().strip("'\""))
                    continue
                block = None
                name, sep, raw = s.strip().partition(":")
                if not sep:
                    continue
                value = raw.strip().strip("'\"")
                if indent == 0:
                    add_section()
                    base, values = root, []
                elif name == "base_path" and value:
                    base = os.path.join(root, os.path.expandvars(os.path.expanduser(value)))
                elif name in keys:
                    if value.startswith(("|", ">")):
                        block = indent
                    elif value:
                        values.append(value)
        add_section()
    except OSError:
        return res
    return res


def model_dirs():
    """所有要列文件的目录 [(dir, source_label)]。"""
    items = known_installs()
    res = []
    for it in items:
        r, t = it["path"], it["type"]
        if t == "webui":
            res += [(os.path.join(r, d), f"WebUI · {r}") for d in WEBUI_DIRS]
            res += [(d, f"WebUI 参数目录 · {r}") for d in _webui_arg_dirs(r)]
        elif t == "comfyui":
            res += [(os.path.join(r, d), f"ComfyUI · {r}") for d in COMFY_DIRS]
            res += [(d, f"ComfyUI 额外目录 · {r}") for d in _comfy_extra_dirs(r)]
        elif t == "library":
            res += [(os.path.join(r, d), f"共享模型库 · {r}") for d in LIB_DIRS]
    for d in settings.load().get("extra_search_dirs") or []:
        res.append((d, f"自定义目录 · {d}"))
    res.append((paths.DOWNLOADS, "训练器下载"))
    out, seen = [], set()
    for d, label in res:
        if not os.path.isdir(d):
            continue
        k = os.path.normcase(os.path.realpath(d))
        if k in seen:
            continue
        seen.add(k)
        out.append((d, label))
    return out


def list_models(force=False):
    """列出全部候选底模文件及分类。同一文件（大小相同、文件名相同）在多处出现只保留一个。"""
    cache = {} if force else _read_json(CACHE_FILE, {})
    res, seen_real = [], set()
    for d, label in model_dirs():
        for dirpath, dirnames, files in os.walk(d):
            dirnames[:] = [x for x in dirnames if x.lower() not in ("loras", "lora", "lycoris", "controlnet") and not x.startswith(".")]
            for fn in files:
                if not fn.lower().endswith((".safetensors", ".sft")):
                    continue
                p = os.path.join(dirpath, fn)
                try:
                    st = os.stat(p)
                except OSError:
                    continue
                if st.st_size < 50 * 1024 * 1024:
                    continue
                real = os.path.normcase(os.path.realpath(p))
                # 官方 diffusers 分片（diffusion_pytorch_model-00001-of-00003 等）文件名千篇一律，Base / SFT 两版连大小都一样，
                # 名字带上上两级目录（例如 SFT/transformer/…）才分得清，也不会被当成同一个文件的副本去掉
                shard = bool(re.search(r"-\d{5}-of-\d{5}\.safetensors$", fn, re.I))
                if shard:
                    parts = os.path.normpath(dirpath).split(os.sep)
                    fn_show = "/".join(parts[-2:] + [fn])
                else:
                    fn_show = fn
                same = (fn_show.lower(), st.st_size)   # 同名同大小的副本（WebUI 和 ComfyUI 各放了一份）只列一次
                if real in seen_real or same in seen_real:
                    continue
                seen_real.add(real)
                seen_real.add(same)
                key = real
                c = cache.get(key)
                if not c or c.get("size") != st.st_size or c.get("mtime") != int(st.st_mtime) or c.get("v") != stm.VERSION:
                    info = stm.classify(p)
                    c = {"size": st.st_size, "mtime": int(st.st_mtime), "v": stm.VERSION, **info}
                    cache[key] = c
                res.append({"path": p, "name": fn_show, "size": st.st_size, "source": label,
                            "kind": c["kind"], "quant": c.get("quant", False), "qtype": c.get("qtype", ""), "vpred": c.get("vpred", False),
                            "error": c.get("error"), "qwen_version": c.get("qwen_version", ""), "h3_task": c.get("h3_task", ""),
                            "pruned": c.get("pruned", False)})
    _write_json(CACHE_FILE, cache)
    return res


_side_cache = {}
PREVIEW_EXTS = (".preview.png", ".preview.jpg", ".preview.jpeg", ".preview.webp", ".png", ".jpg", ".jpeg", ".webp")


def sidecar(path):
    """模型旁边的附带信息（WebUI / ComfyUI / WWY 启动器 / Civitai 下载器的约定）：
    预览图 <名字>.preview.png 等；.civitai.info 里的模型名、版本、底模类型。模型多（SDXL 动辄上百个）时靠这些认。"""
    stem = os.path.splitext(path)[0]
    info_p = stem + ".civitai.info"
    try:
        key = (path, os.path.getmtime(info_p) if os.path.exists(info_p) else 0)
    except OSError:
        key = (path, 0)
    if key in _side_cache:
        return _side_cache[key]
    out = {"preview": next((stem + e for e in PREVIEW_EXTS if os.path.isfile(stem + e)), ""),
           "folder": os.path.basename(os.path.dirname(path))}
    if key[1]:
        d = _read_json(info_p, {}) or {}
        out.update(civitai_name=d.get("modelName") or "", civitai_version=d.get("versionName") or "", base_model=d.get("baseModel") or "")
    _side_cache[key] = out
    return out


def _launchers_by_recent():
    """电脑里的 WWY 启动器，最近用过的排前面（按 launcher_config.json 的修改时间）。"""
    res, seen = [], set()
    items = list(_read_json(INSTALLS_FILE, {}).get("items", [])) + _extra_installs()
    for it in items:
        if it.get("type") != "launcher" or not it.get("path") or not os.path.isdir(it["path"]):
            continue
        k = os.path.normcase(os.path.abspath(it["path"]))
        if k in seen:
            continue
        seen.add(k)
        t = 0
        for c in (os.path.join(it["path"], "launcher_config.json"), os.path.join(it["path"], "launcher_data", "launcher_config.json")):
            if os.path.isfile(c):
                t = max(t, os.path.getmtime(c))
        res.append((t, it["path"]))
    res.sort(reverse=True)
    return [p for _, p in res]


def known_installs():
    """当前已知的所有安装项（缓存的全盘扫描结果 + 邻近/自定义目录 + 启动器里登记的实例）。"""
    raw = list(_read_json(INSTALLS_FILE, {}).get("items", [])) + _extra_installs()
    extra = []
    for root in _launchers_by_recent():
        extra.extend(_parse_launcher(root))
    out, seen = [], set()
    for it in raw + extra:
        p = it.get("path")
        if not p or not os.path.isdir(p):
            continue
        k = (it.get("type"), os.path.normcase(os.path.abspath(p)))
        if k in seen:
            continue
        seen.add(k)
        out.append(it)
    return out


def comfy_runtimes():
    for item in known_installs():
        if item["type"] != "comfyui":
            continue
        root = Path(item["path"])
        for py in (root / "python" / "python.exe",
                   root.parent / "python_embeded" / "python.exe", root.parent / "python_embedded" / "python.exe",
                   root / ".venv" / "Scripts" / "python.exe", root / ".venv" / "bin" / "python",
                   root / "venv" / "Scripts" / "python.exe", root / "venv" / "bin" / "python"):
            if py.is_file():
                yield str(root), str(py)


def launcher_wd14_models():
    """WWY 启动器「WD14 反推」已经下载好的模型：{目录名（= HF 仓库名，如 wd-eva02-large-tagger-v3）: 目录}。

    启动器把模型放在 <启动器根目录>/wd_tagger_models/<名字>/{model.onnx, selected_tags.csv}；
    老版本代码平铺在根目录，新版本代码在 app/ 里，两处都看。只复用模型文件，不用启动器的环境。
    多个启动器都有同一个模型时，用最近在用的那个启动器里的。"""
    found = {}
    for root in _launchers_by_recent():
        for base in (root, os.path.join(root, "app")):
            d = os.path.join(base, "wd_tagger_models")
            if not os.path.isdir(d):
                continue
            for name in sorted(os.listdir(d)):
                m = os.path.join(d, name)
                onnx = os.path.join(m, "model.onnx")
                if name not in found and os.path.isfile(onnx) and os.path.isfile(os.path.join(m, "selected_tags.csv"))                         and os.path.getsize(onnx) > 10 * 1024 * 1024:
                    found[name] = m
    return found


def _vlm_complete(d):
    """自然语言模型目录下完了没有：有下载完成标记（训练器 / 启动器的下载器都会写），或者 config.json 和权重分片都在。"""
    if not os.path.isfile(os.path.join(d, "config.json")):
        return False
    # 有完成标记时不看 .incomplete：那是 huggingface_hub 换线路时留下的废文件，模型后来已经下全、校验过了
    marked = os.path.isfile(os.path.join(d, ".lora_complete"))
    bad = (".part",) if marked else (".part", ".incomplete")
    for dp, _, fs in os.walk(d):
        if any(f.endswith(bad) for f in fs):
            return False
    if marked:
        return True
    idx = _read_json(os.path.join(d, "model.safetensors.index.json"), None)
    if idx:
        shards = set((idx.get("weight_map") or {}).values())
        return bool(shards) and all(os.path.isfile(os.path.join(d, s)) for s in shards)
    return any(f.endswith(".safetensors") for f in os.listdir(d))


def launcher_vlm_models():
    """WWY 启动器「图片反推」页下载好的自然语言反推模型：{目录名（作者__仓库名）: 目录}。

    启动器装了训练器时直接下到训练器的 models/taggers；没有训练器时下到 <启动器根目录>/vlm_models/<作者__仓库名>，
    这里把那些找出来，训练器就不用再下一遍。只复用模型文件，推理仍在训练环境里跑。"""
    found = {}
    for root in _launchers_by_recent():
        d = os.path.join(root, "vlm_models")
        if not os.path.isdir(d):
            continue
        for name in sorted(os.listdir(d)):
            m = os.path.join(d, name)
            if name not in found and os.path.isdir(m) and _vlm_complete(m):
                found[name] = m
    return found


def launcher_wd14_root():
    """新下载的 WD 模型存到最近在用的启动器的 wd_tagger_models（两边共用）；没有启动器时返回 None。"""
    roots = [] if paths.STANDALONE else _launchers_by_recent()
    return os.path.join(roots[0], "wd_tagger_models") if roots else None


def check_file(path):
    """单个文件的完整性检查（训练前体检用）。"""
    if not path or not os.path.isfile(path):
        return "文件不存在"
    if path.lower().endswith((".safetensors", ".sft")):
        _, err = stm.read_header(path)
        return err
    return None
