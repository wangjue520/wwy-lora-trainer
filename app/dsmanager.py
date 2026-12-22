# -*- coding: utf-8 -*-
"""训练集管理（云主机用）+ 图片拖拽上传。

云主机上没有资源管理器，训练集又常常不止一套：训练集统一放在 <训练器>/datasets/<名字>，
在网页里新建、上传、改名、复制、删除（先进回收站，可以恢复）、打包下载。

上传（训练集管理页和标签编辑页共用，Windows 上的标签编辑页也能拖）：
  浏览器把每个文件切成小块并行发，这里按偏移写进临时文件，收齐了再放进训练集，中途断开不会留下半张图。
  云平台的端口代理一条连接只有几十 KB/s，浏览器对同一个网址又最多开 6 条连接，
  所以在仙宫云上多开几个只收上传的端口（每个端口一个网址），连接数就能翻几倍。"""
import hashlib
import json
import os
import re
import secrets
import shutil
import threading
import time
import urllib.parse
import zipfile

import captionutil as cu
import paths
import plat

ROOT = os.path.join(paths.ROOT, "datasets")
TRASH = os.path.join(ROOT, ".trash")
STAGE = os.path.join(paths.DATA, "uploads")          # 没收齐的文件先放这里
CAPTION_EXTS = (".txt", ".caption", ".json")
ALLOWED = cu.IMAGE_EXTS + cu.VIDEO_EXTS + CAPTION_EXTS
CHUNK = 256 * 1024
STALE = 6 * 3600                                      # 这么久没动静的上传当作放弃，清掉临时文件

_lock = threading.Lock()
_begin_lock = threading.Lock()   # 清理旧临时文件和登记新上传不能同时做
_sessions = {}
_opened = set()      # 标签编辑页打开过的文件夹：可以往里面传


# ---------------- 名字和路径 ----------------
def safe_name(name):
    """文件夹 / 文件名：去掉路径分隔符、控制字符和两边的空格、点。"""
    return _fit(re.sub(r'[\\/:*?"<>|\x00-\x1f]', "_", str(name or "")).strip().strip(".").strip())


def _fit(s):
    """名字太长就截短（Linux 一个名字最多 255 字节，一个汉字占 3 字节，还要给「(1)」「.part」和回收站前缀留位置）。
    图站下载的图常有一百多个字的名字：扩展名要留住；截短的加几位校验码，不同的长名字不会撞在一起，
    同名的图片和标签文件截完还是同名。"""
    m = re.search(r"\.[A-Za-z0-9]{1,8}$", s)
    stem, e = (s[:m.start()], m.group(0)) if m and m.start() else (s, "")
    b = stem.encode("utf-8")
    if len(b) <= 180:
        return s
    return b[:170].decode("utf-8", "ignore").rstrip(" .") + "_" + hashlib.md5(b).hexdigest()[:8] + e


def safe_rel(rel):
    """上传文件的相对路径：每一层都清洗，不许往上跳。扩展名不认识的返回 ""。"""
    parts = [safe_name(x) for x in re.split(r"[\\/]+", str(rel or "")) if x not in ("", ".", "..")]
    parts = [x for x in parts if x]
    if not parts or not parts[-1].lower().endswith(ALLOWED):
        return ""
    return os.path.join(*parts)


def _inside(p, root):
    p, root = os.path.realpath(p), os.path.realpath(root)
    return p != root and os.path.normcase(p).startswith(os.path.normcase(root) + os.sep)


def _dataset(p):
    """参数里的训练集路径：只认 datasets 下面一层的文件夹。"""
    p = os.path.abspath(p or "")
    if not _inside(p, ROOT) or os.path.dirname(os.path.realpath(p)) != os.path.realpath(ROOT) or not os.path.isdir(p):
        raise ValueError("只能管理训练器 datasets 文件夹里的训练集")
    return p


def _new_path(name):
    n = safe_name(name)
    if not n or n.startswith(("_", ".")):
        raise ValueError("训练集名字不能是空的，也不能用下划线或点开头")
    p = os.path.join(ROOT, n)
    if os.path.exists(p):
        raise ValueError(f"已经有叫「{n}」的训练集了，换个名字")
    return p


def _in_use(d):
    """正在训练 / 排队 / 冻结的任务用着这套训练集时，不让改名和删除；正在往里传文件时也不让。"""
    import tasks
    k = os.path.normcase(os.path.realpath(d))
    for t in tasks.listing():
        if t.get("status") in ("running", "checking", "queued", "paused", "frozen", "blocked"):
            v = (t.get("params") or {}).get("dataset_dir")
            if v and (os.path.normcase(os.path.realpath(v)) + os.sep).startswith(k + os.sep):
                raise ValueError(f"任务「{t.get('name')}」正在用这套训练集，等它结束或从队列里移除再操作")
    for s in list(_sessions.values()):      # 传到一半改名 / 删除，剩下的图会把旧文件夹又建出来
        if time.time() - s["at"] < 60 and (os.path.normcase(os.path.realpath(s["dir"])) + os.sep).startswith(k + os.sep):
            raise ValueError("正在往这套训练集里传文件，等传完或取消了再操作")


def allow(d):
    if d and os.path.isdir(d):
        _opened.add(os.path.normcase(os.path.realpath(d)))


# ---------------- 列表 ----------------
def _info(d, st=None):
    files = cu.list_media(d, True, "both")
    size, newest, cap = 0, os.path.getmtime(d), 0
    for f in files:
        try:
            s = os.stat(f)
            size += s.st_size
            newest = max(newest, s.st_mtime)
        except OSError:
            pass
        if any(os.path.isfile(os.path.splitext(f)[0] + e) for e in CAPTION_EXTS[:2]):
            cap += 1
    return {"name": os.path.basename(d), "path": d, "count": len(files), "captions": cap, "size": size, "mtime": newest,
            "covers": files[:4]}


def listing():
    os.makedirs(ROOT, exist_ok=True)
    items = []
    for e in os.scandir(ROOT):
        if e.is_dir() and not e.name.startswith((".", "_")):
            try:
                items.append(_info(e.path))
            except OSError:
                pass
    items.sort(key=lambda x: -x["mtime"])
    trash = []
    if os.path.isdir(TRASH):
        for e in sorted(os.scandir(TRASH), key=lambda e: e.name, reverse=True):
            m = re.match(r"^(\d{8}-\d{6}(?:-\d+)?)_(.+)$", e.name)
            if e.is_dir() and m:
                i = _info(e.path)
                trash.append({"id": e.name, "name": m.group(2), "count": i["count"], "size": i["size"], "when": m.group(1)})
    free = shutil.disk_usage(ROOT).free
    return {"root": ROOT, "items": items, "trash": trash, "free": free}


# ---------------- 新建 / 改名 / 复制 / 删除 ----------------
def create(name):
    p = _new_path(name)
    os.makedirs(p)
    return p


def _move_records(old, new):
    """触发词记录按文件夹路径存：改名后跟着换过去，不然训练集的触发词就丢了。"""
    try:
        import triggers
        triggers.move(old, new)
    except Exception:
        pass


def rename(d, name):
    d = _dataset(d)
    if safe_name(name) == os.path.basename(d):
        return d
    _in_use(d)
    p = _new_path(name)
    os.rename(d, p)
    _move_records(d, p)
    return p


def copy(d, name):
    d = _dataset(d)
    p = _new_path(name)
    # 训练时生成的缓存（.npz）不带过去：换了设置要重新算
    shutil.copytree(d, p, ignore=shutil.ignore_patterns("*.npz", "*.safetensors"))
    return p


def remove(d):
    """删除 = 移到回收站（datasets/.trash），可以恢复。"""
    d = _dataset(d)
    _in_use(d)
    os.makedirs(TRASH, exist_ok=True)
    stamp, k = time.strftime("%Y%m%d-%H%M%S"), 0
    while True:
        tid = f"{stamp}{'-%d' % k if k else ''}_{os.path.basename(d)}"
        if not os.path.exists(os.path.join(TRASH, tid)):
            break
        k += 1
    os.rename(d, os.path.join(TRASH, tid))
    return tid


def _trash(tid):
    p = os.path.join(TRASH, os.path.basename(str(tid or "")))
    if not tid or not _inside(p, TRASH) or not os.path.isdir(p):
        raise ValueError("回收站里没有这一项了")
    return p


def restore(tid):
    p = _trash(tid)
    name = os.path.basename(p).split("_", 1)[1]
    dst, k = os.path.join(ROOT, name), 1
    while os.path.exists(dst):
        dst = os.path.join(ROOT, f"{name}({k})")
        k += 1
    os.rename(p, dst)
    return dst


def empty_trash():
    n = 0
    if os.path.isdir(TRASH):
        for e in list(os.scandir(TRASH)):
            if e.is_dir():
                shutil.rmtree(e.path, ignore_errors=True)
                n += 1
    return n


def zip_to(d, out):
    """把训练集打包写进 out（不压缩：图片本来就压过）。缓存文件不打进去。"""
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as z:
        for root, dirs, files in os.walk(d):
            dirs[:] = sorted(x for x in dirs if not x.startswith("."))
            for f in sorted(files):
                if f.lower().endswith(ALLOWED):
                    p = os.path.join(root, f)
                    z.write(p, os.path.join(os.path.basename(d), os.path.relpath(p, d)))


# ---------------- 上传 ----------------
def xgc_id():
    """仙宫云实例 ID；不在仙宫云上返回 ""。"""
    v = os.environ.get("XGC_INSTANCE_ID") or ""
    if not v and not plat.IS_WIN:
        try:
            with open("/proc/1/environ", "rb") as f:
                for kv in f.read().split(b"\0"):
                    if kv.startswith(b"XGC_INSTANCE_ID="):
                        v = kv.split(b"=", 1)[1].decode("ascii", "ignore")
        except OSError:
            pass
    return v if re.fullmatch(r"[a-z0-9]{8,32}", v) else ""


def upload_base(port):
    """仙宫云上训练器的公网网址：页面是从启动器通道（127.0.0.1）打开的时候，上传也直接走这里的多条连接。"""
    i = xgc_id()
    return f"https://{i}-{port}.container.x-gpu.com" if i and port else ""


def origin_ok(origin, host):
    """跨网址上传只认训练器自己的页面：同一台实例的网址，或者本机（启动器通道）打开的页面。"""
    if not origin:
        return True
    try:
        h = urllib.parse.urlparse(origin)
    except ValueError:
        return False
    if h.scheme not in ("http", "https") or not h.hostname:
        return False
    if h.netloc == (host or "") or h.hostname in ("127.0.0.1", "localhost", "::1"):
        return True
    i = xgc_id()
    return bool(i) and re.fullmatch(re.escape(i) + r"-\d+\.container\.x-gpu\.com", h.hostname) is not None


def _target(d):
    d = os.path.abspath(d or "")
    if not os.path.isdir(d):
        raise ValueError("训练集文件夹不存在")
    if not (_inside(d, ROOT) or os.path.normcase(os.path.realpath(d)) in _opened):
        raise ValueError("只能传到打开着的训练集里")
    return d


def _free_rel(d, rel, taken):
    """重名时换名：a.png → a(1).png。"""
    stem, e = os.path.splitext(rel)
    k = 1
    while os.path.exists(os.path.join(d, f"{stem}({k}){e}")) or f"{stem}({k}){e}".lower() in taken:
        k += 1
    return f"{stem}({k}){e}"


def check(d, names):
    """哪些文件已经有同名的（上传前问用户怎么办）。"""
    d = _target(d)
    return {"exists": [n for n in names if safe_rel(n) and os.path.exists(os.path.join(d, safe_rel(n)))]}


def begin(d, files, conflict="rename"):
    """登记一次上传。files：[{name, size}]；conflict：overwrite 覆盖 / skip 跳过 / rename 都留着（新的换名，同名标签跟着换）；
    ask：有同名的就先不登记，返回 {exists: [...]} 让网页去问用户（合成一次请求，云上来回一趟要一两秒）。"""
    if conflict == "ask":
        ex = check(d, [f.get("name") for f in files])["exists"]
        if ex:
            return {"exists": ex}
        conflict = "rename"
    with _begin_lock:
        return _begin(d, files, conflict)


def _begin(d, files, conflict):
    d = _target(d)
    _sweep()
    total = sum(int(f.get("size") or 0) for f in files)
    if total > shutil.disk_usage(d).free - 512 * 1024 * 1024 or total > shutil.disk_usage(paths.DATA).free - 512 * 1024 * 1024:
        raise ValueError(f"磁盘空间不够：要传 {total / 1e9:.1f} GB")
    sid = secrets.token_urlsafe(18)
    stage = os.path.join(STAGE, sid)
    os.makedirs(stage)
    plan, stems, taken = [], {}, set()
    # 先排图片再排标签：图片换了名，同名的标签要用同一个新名字
    order = sorted(range(len(files)), key=lambda i: str(files[i].get("name")).lower().endswith(CAPTION_EXTS))
    res = [None] * len(files)
    for i in order:
        rel = safe_rel(files[i].get("name"))
        size = int(files[i].get("size") or 0)
        if not rel or size < 0:
            res[i] = {"skip": "格式不支持"}
            continue
        stem, e = os.path.splitext(rel)
        cap = e.lower() in CAPTION_EXTS
        if cap and stem.lower() in stems:
            rel = stems[stem.lower()] + e
        elif os.path.exists(os.path.join(d, rel)) or rel.lower() in taken:
            if conflict == "skip" and rel.lower() not in taken:
                res[i] = {"skip": "已经有了"}
                continue
            if conflict == "rename" or rel.lower() in taken:
                rel = _free_rel(d, rel, taken)
        if not cap:
            stems[stem.lower()] = os.path.splitext(rel)[0]
        taken.add(rel.lower())
        res[i] = {"rel": rel, "size": size}
    for i, r in enumerate(res):
        plan.append(dict(r, tmp=os.path.join(stage, str(i)), got=set(), done=False, lock=threading.Lock()))
    s = {"id": sid, "dir": d, "stage": stage, "files": plan, "at": time.time()}
    for i, f in enumerate(plan):
        if not f.get("skip"):
            with open(f["tmp"], "wb") as h:
                if f["size"]:
                    h.truncate(f["size"])
            if not f["size"]:
                _finish(s, f)
    with _lock:
        _sessions[sid] = s
    return {"id": sid, "chunk": CHUNK, "files": [{"rel": f.get("rel"), "skip": f.get("skip")} for f in plan]}


def put(sid, idx, off, data):
    """收一块。同一块重复发没关系（网页那边会让空闲的连接抢着补最后几块）。返回这个文件收齐没有。"""
    s = _sessions.get(sid)
    if not s:
        raise ValueError("这次上传已经失效（训练器重启过？），请重新拖一次")
    if not 0 <= idx < len(s["files"]):
        raise ValueError("没有这个文件")
    f = s["files"][idx]
    s["at"] = time.time()
    if f.get("skip"):
        raise ValueError("这个文件不用传")
    if f["done"]:
        return True
    if off < 0 or off % CHUNK or off + len(data) > f["size"] or len(data) != min(CHUNK, f["size"] - off):
        raise ValueError("数据块大小不对")
    with f["lock"]:      # 同一块可能有两条连接在传：先到的写完收齐、挪走临时文件，后到的直接当成功
        if not f["done"]:
            with open(f["tmp"], "r+b") as h:
                h.seek(off)
                h.write(data)
            f["got"].add(off)
            if len(f["got"]) * CHUNK >= f["size"]:
                _finish(s, f)
    return f["done"]


def _finish(s, f):
    dst = os.path.join(s["dir"], f["rel"])
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    part = dst + ".part"
    shutil.move(f["tmp"], part)     # 数据目录和训练集可能不在一个盘：先挪到旁边再改名，不会出现半张图
    os.replace(part, dst)
    f["done"] = True


def end(sid):
    """传完或取消：清掉临时文件，已经收齐的文件留在训练集里。"""
    with _lock:
        s = _sessions.pop(sid, None)
    if not s:
        return {"done": 0, "missing": []}
    shutil.rmtree(s["stage"], ignore_errors=True)
    return {"done": sum(1 for f in s["files"] if f["done"]),
            "missing": [f["rel"] for f in s["files"] if not f["done"] and not f.get("skip")]}


def _sweep():
    now = time.time()
    for sid in [k for k, s in list(_sessions.items()) if now - s["at"] > STALE]:
        end(sid)
    if os.path.isdir(STAGE):     # 训练器重启前没传完的
        for e in list(os.scandir(STAGE)):
            if e.is_dir() and e.name not in _sessions:
                shutil.rmtree(e.path, ignore_errors=True)
