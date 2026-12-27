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
AUDIO_EXTS = (".wav", ".flac", ".mp3", ".m4a", ".aac", ".ogg", ".opus")      # 视频训练集里和视频同名的音频
ALLOWED = cu.IMAGE_EXTS + cu.VIDEO_EXTS + CAPTION_EXTS + AUDIO_EXTS
MEDIA = cu.IMAGE_EXTS + cu.VIDEO_EXTS          # 一个主名只能有一个，标签按主名配
PAIR_DIRS = ("_原图", "_control", "_controls", "_参考")   # 按文件名和目标图配对的素材文件夹
CHUNK = 256 * 1024
STALE = 6 * 3600                                      # 这么久没动静的上传当作放弃，清掉临时文件

_lock = threading.Lock()
_begin_lock = threading.RLock()  # 清理旧临时文件、登记新上传、改名 / 删除训练集不能同时做
_sessions = {}
_opened = set()      # 标签编辑页打开过的文件夹：可以往里面传


# ---------------- 名字和路径 ----------------
def safe_name(name):
    """文件夹 / 文件名：去掉路径分隔符、控制字符和两边的空格、点。"""
    s = re.sub(r'[\\/:*?"<>|\x00-\x1f]', "_", str(name or ""))
    return _fit(re.sub(r"^[\s.]+|[\s.]+$", "", s))      # 空格和点混着来（". . ."）也要去干净，不能剩下「..」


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
    if (not _inside(p, ROOT) or os.path.dirname(os.path.realpath(p)) != os.path.realpath(ROOT) or not os.path.isdir(p)
            or os.path.basename(p).startswith((".", "_"))):       # 回收站这类内部文件夹不算训练集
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


def _under(p, k):
    return (os.path.normcase(os.path.realpath(p)) + os.sep).startswith(k + os.sep)


# 会读写训练集文件的后台作业（开始时把文件夹记在 job.dataset_dir 上）
WORKING = {"tag": "反推标签", "rewrite": "用 AI 改写描述", "crawl": "下载图片", "edit": "造原图", "video": "处理视频",
           "trigger_ai": "整理触发词"}


def _in_use(d):
    """正在训练 / 排队 / 冻结的任务、正在跑的反推用着这套训练集时，不让改名和删除；正在往里传文件时也不让。
    任务里除了训练集，正则化图、原图、参考素材也可能指着这里，所以路径参数全看一遍。"""
    import jobs
    import tasks
    k = os.path.normcase(os.path.realpath(d))
    for t in tasks.listing():
        if t.get("status") in ("running", "checking", "queued", "paused", "frozen", "blocked"):
            for v in (t.get("params") or {}).values():
                if isinstance(v, str) and os.path.isabs(v) and _under(v, k):
                    raise ValueError(f"任务「{t.get('name')}」正在用这套训练集，等它结束或从队列里移除再操作")
    for kind, what in WORKING.items():
        for j in jobs.find_running(kind):
            v = getattr(j, "dataset_dir", None)
            if v and (_under(v, k) or _under(d, os.path.normcase(os.path.realpath(v)))):
                raise ValueError(f"正在给这套训练集{what}，等它结束再操作")
    for sid, s in list(_sessions.items()):      # 传到一半改名 / 删除，剩下的图会把旧文件夹又建出来
        if _under(s["dir"], k):
            if time.time() - s["at"] < 60:
                raise ValueError("正在往这套训练集里传文件，等传完或取消了再操作")
            end(sid)                            # 早就断了的：作废，免得它恢复后又往旧文件夹里写


def allow(d):
    """标签编辑页成功打开的文件夹：可以往里传。训练器自己的程序和数据文件夹不行。"""
    if not d or not os.path.isdir(d):
        return
    k = os.path.normcase(os.path.realpath(d))
    own = [os.path.normcase(os.path.realpath(p)) for p in (paths.DATA, os.path.join(paths.ROOT, "app"), os.path.join(paths.ROOT, "web"))]
    if k == os.path.normcase(os.path.realpath(paths.ROOT)) or any(_under(k, o) for o in own):
        return
    _opened.add(k)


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


_TRASH_ID = re.compile(r"^(\d{8}-\d{6}(?:-\d+)?)_(.+)$")


def listing():
    os.makedirs(ROOT, exist_ok=True)
    with _begin_lock:
        _sweep()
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
            m = _TRASH_ID.match(e.name)
            if e.is_dir(follow_symlinks=False) and m:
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
    """触发词、批量改标签的撤销记录按文件夹路径存：改名 / 进回收站 / 恢复时跟着换过去，
    不然训练集的触发词就丢了，或者以后新建的同名训练集会用上旧的记录。"""
    for mod, fn in (("triggers", "move"), ("dataset", "move_backups"), ("tagging", "move_resume")):
        try:
            getattr(__import__(mod), fn)(old, new)
        except Exception:
            pass


def rename(d, name):
    d = _dataset(d)
    if safe_name(name) == os.path.basename(d):
        return d
    with _begin_lock:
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
    with _begin_lock:
        _in_use(d)
        os.makedirs(TRASH, exist_ok=True)
        stamp, k = time.strftime("%Y%m%d-%H%M%S"), 0
        while True:
            tid = f"{stamp}{'-%d' % k if k else ''}_{os.path.basename(d)}"
            if not os.path.exists(os.path.join(TRASH, tid)):
                break
            k += 1
        os.rename(d, os.path.join(TRASH, tid))
        _move_records(d, os.path.join(TRASH, tid))
    return tid


def _trash(tid):
    p = os.path.join(TRASH, os.path.basename(str(tid or "")))
    if not tid or not _inside(p, TRASH) or not os.path.isdir(p):
        raise ValueError("回收站里没有这一项了")
    return p


def restore(tid):
    with _begin_lock:
        p = _trash(tid)
        name = os.path.basename(p).split("_", 1)[1]
        dst, k = os.path.join(ROOT, name), 1
        while os.path.exists(dst):
            dst = os.path.join(ROOT, f"{name}({k})")
            k += 1
        os.rename(p, dst)
        _move_records(p, dst)
    return dst


def empty_trash(ids=None):
    """只删界面上列出来的那些（训练器自己移进去的），别人手动放在里面的文件夹不动。
    ids：用户确认时看到的那几套。别的页面刚移进来的不能跟着删。"""
    n = 0
    if os.path.isdir(TRASH) and _inside(TRASH, ROOT):
        with _begin_lock:
            for e in list(os.scandir(TRASH)):
                if e.is_dir(follow_symlinks=False) and _TRASH_ID.match(e.name) and (ids is None or e.name in ids):
                    shutil.rmtree(e.path, ignore_errors=True)
                    n += not os.path.exists(e.path)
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


def _netloc(scheme, netloc):
    """小写、去掉默认端口：反向代理会把 Host 写成 example.com:443，浏览器的 Origin 里没有端口"""
    s = (netloc or "").strip().lower()
    return s[:-len(p)] if s.endswith(p := {"https": ":443", "http": ":80"}.get(scheme, ":")) else s


def origin_ok(origin, host, forwarded=""):
    """跨网址上传只认训练器自己的页面：同一台实例的网址，或者本机（启动器通道）打开的页面。
    forwarded：反向代理带来的 X-Forwarded-Host（别的网站的网页没法伪造这个头）。"""
    if not origin:
        return True
    try:
        h = urllib.parse.urlparse(origin)
    except ValueError:
        return False
    if h.scheme not in ("http", "https") or not h.hostname:
        return False
    if (_netloc(h.scheme, h.netloc) in {_netloc(h.scheme, x) for x in [host, *(forwarded or "").split(",")] if x}
            or h.hostname in ("127.0.0.1", "localhost", "::1")):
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


def _reserved(d):
    """别的上传正要写进这套训练集、还没落盘的文件：{规范化的完整路径}。同时拖两批时不能撞名。"""
    root = os.path.realpath(d)
    return {os.path.normcase(os.path.join(os.path.realpath(s["dir"]), f["rel"])) for s in list(_sessions.values())
            if _under(s["dir"], os.path.normcase(root)) or _under(root, os.path.normcase(os.path.realpath(s["dir"])))
            for f in s["files"] if not f.get("skip") and not f["done"]}


class _Names:
    """一次上传里的名字安排：磁盘上有的、别的上传占着的、这一批已经排好的，都不能撞。"""

    def __init__(self, d):
        self.d, self.root = d, os.path.realpath(d)
        self.busy, self.taken = _reserved(d), set()

    def key(self, rel):
        return os.path.normcase(os.path.join(self.root, rel))

    def used(self, rel):                    # 已经有了（盘上的，或者另一批正在传的）
        return os.path.exists(os.path.join(self.d, rel)) or self.key(rel) in self.busy

    def clash(self, rel):                   # 不能直接用这个名字覆盖
        return self.key(rel) in self.taken or self.key(rel) in self.busy

    def twin(self, rel, batch):
        """已经有 001.jpg，又传来一张 001.png：两张会共用 001.txt，也算重名。
        batch：这一批里有哪些文件（001.jpg 也在这一批里的，是用户自己这么放的，不管）。"""
        stem, e = os.path.splitext(rel)
        return e.lower() in MEDIA and any(self.used(stem + x) and self.key(stem + x) not in batch for x in MEDIA if x != e.lower())

    def free(self, stems, exts):
        """→ (k)：这些名字都加上它以后，同名的图片、标签、音频一个都没有，免得新图配上别人的旧标签。
        stems：[(前面, 后面)]，编辑训练集的原图「_原图/a_0」要和目标图「a」一起改。"""
        k = 1
        while any(self.used(f"{a}({k}){b}{e}") or self.key(f"{a}({k}){b}{e}") in self.taken
                  for a, b in stems for e in set(ALLOWED) | set(exts)):
            k += 1
        return f"({k})"

    def free_stem(self, stem, exts):
        return stem + self.free([(stem, "")], exts)


def _inside_rel(d, rel):
    """训练集里的子文件夹可能是指到外面的链接：真正落盘的位置必须还在这套训练集里。"""
    p = os.path.dirname(os.path.join(d, rel))
    while not os.path.isdir(p):
        p = os.path.dirname(p)
    return _under(p, os.path.normcase(os.path.realpath(d)))


def check(d, names):
    """哪些文件已经有同名的（上传前问用户怎么办）。"""
    d = _target(d)
    nm = _Names(d)
    batch = {nm.key(safe_rel(n)) for n in names if safe_rel(n)}
    return {"exists": [n for n in names if safe_rel(n) and (nm.used(safe_rel(n)) or nm.twin(safe_rel(n), batch))]}


def begin(d, files, conflict="rename"):
    """登记一次上传。files：[{name, size, g}]，g 是来自哪个文件夹（一起拖两个文件夹时，同名的图片各配各的标签）；conflict：overwrite 覆盖 / skip 跳过 / rename 都留着（新的换名，同名标签跟着换）；
    ask：有同名的就先不登记，返回 {exists: [...]} 让网页去问用户（合成一次请求，云上来回一趟要一两秒）。"""
    with _begin_lock:
        if conflict == "ask":
            ex = check(d, [f.get("name") for f in files])["exists"]
            if ex:
                return {"exists": ex}
            conflict = "rename"
        return _begin(d, files, conflict)


def _pair_of(stem, g, stems):
    """编辑训练集的原图对应哪张目标图：「_原图/a」「_原图/a_0」→ (目标图的主名, 前面, 后面)；不是配对素材返回自己。"""
    head, name = os.path.split(stem)
    if os.path.basename(head).lower() in PAIR_DIRS:
        top = os.path.dirname(head)
        for base, tail in ((name, ""), *((m[1], m[2]) for m in [re.match(r"^(.*)(_\d{1,4})$", name)] if m)):
            target = os.path.join(top, base)
            if (g, os.path.normcase(target)) in stems:
                return target, os.path.join(head, base), tail
    return stem, stem, ""


def _plan(d, files, conflict):
    """每个文件放到哪。同一个文件夹里同名的图片、标签、音频算一组，改名就整组一起改；编辑训练集的原图跟着目标图走。"""
    nm, res, groups, safe = _Names(d), [None] * len(files), {}, {}
    rels = [safe_rel(f.get("name")) for f in files]
    batch = {nm.key(r) for r in rels if r}
    stems = {(f.get("g") or 0, os.path.normcase(os.path.splitext(r)[0])) for f, r in zip(files, rels) if r}
    for i, f in enumerate(files):
        rel, size = safe_rel(f.get("name")), int(f.get("size") or 0)
        if not rel or size < 0:
            res[i] = {"skip": "格式不支持"}
            continue
        sub = os.path.dirname(rel)
        if sub not in safe:
            safe[sub] = _inside_rel(d, rel)
        if not safe[sub]:
            res[i] = {"skip": "这个子文件夹是指到别处的链接"}
        elif conflict == "skip" and (nm.used(rel) or nm.twin(rel, batch)):
            res[i] = {"skip": "已经有了"}
        else:
            stem, e = os.path.splitext(rel)
            g = f.get("g") or 0
            target, a, b = _pair_of(stem, g, stems)
            groups.setdefault((g, os.path.normcase(target)), []).append((i, a, b, e, size))
    for items in groups.values():
        exts = [e for _i, _a, _b, e, _n in items]
        rename = any(nm.clash(a + b + e) or (conflict != "overwrite" and (nm.used(a + b + e) or nm.twin(a + b + e, batch)))
                     for _i, a, b, e, _n in items)
        new = nm.free(sorted({(a, b) for _i, a, b, _e, _n in items}), exts) if rename else ""
        for i, a, b, e, size in items:
            st = a + new + b
            rel = st + e
            if nm.key(rel) in nm.taken:         # 一组里连扩展名都一样：散着拖的同名文件
                rel = nm.free_stem(st, exts) + e
            nm.taken.add(nm.key(rel))
            res[i] = {"rel": rel, "size": size}
    return res


def _begin(d, files, conflict):
    d = _target(d)
    _sweep()
    res = _plan(d, files, conflict)
    total = sum(r.get("size") or 0 for r in res)
    # 别的上传还没写进去的也要留出来（临时文件是稀疏的，占位不等于真占了空间）
    owed = sum(max(0, f["size"] - len(f["got"]) * CHUNK) for s in list(_sessions.values()) for f in s["files"] if not f.get("skip") and not f["done"])
    if total and total + owed > min(shutil.disk_usage(d).free, shutil.disk_usage(paths.DATA).free) - 512 * 1024 * 1024:
        raise ValueError(f"磁盘空间不够：要传 {total / 1e9:.1f} GB")
    sid = secrets.token_urlsafe(18)
    stage = os.path.join(STAGE, sid)
    os.makedirs(stage)
    plan = [dict(r, tmp=os.path.join(stage, str(i)), got=set(), done=False, lock=threading.Lock()) for i, r in enumerate(res)]
    s = {"id": sid, "dir": d, "stage": stage, "files": plan, "at": time.time(), "keep": conflict != "overwrite", "closed": False}
    try:
        for f in plan:
            if not f.get("skip"):
                with open(f["tmp"], "wb") as h:
                    if f["size"]:
                        h.truncate(f["size"])
                if not f["size"]:
                    _finish(s, f)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    with _lock:
        _sessions[sid] = s
    return {"id": sid, "chunk": CHUNK, "files": [{"rel": f.get("rel"), "skip": f.get("skip")} for f in plan]}


def put(sid, idx, off, data):
    """收一块。同一块重复发没关系（网页那边会让空闲的连接抢着补最后几块）。返回这个文件收齐没有。"""
    gone = "这次上传已经失效（取消了，或者训练器重启过），请重新拖一次"
    s = _sessions.get(sid)
    if not s:
        raise ValueError(gone)
    if not 0 <= idx < len(s["files"]):
        raise ValueError("没有这个文件")
    f = s["files"][idx]
    s["at"] = time.time()
    if f.get("skip"):
        raise ValueError("这个文件不用传")
    if f["done"]:
        return True
    if off < 0 or off % CHUNK or off >= f["size"] or len(data) != min(CHUNK, f["size"] - off):
        raise ValueError("数据块大小不对")
    with f["lock"]:      # 同一块可能有两条连接在传：先到的写完收齐、挪走临时文件，后到的直接当成功
        if not f["done"]:
            if s["closed"]:
                raise ValueError(gone)
            with open(f["tmp"], "r+b") as h:
                h.seek(off)
                h.write(data)
            f["got"].add(off)
            if len(f["got"]) * CHUNK >= f["size"]:
                _finish(s, f)
    return f["done"]


def _finish(s, f):
    if not os.path.isdir(s["dir"]):
        raise ValueError("训练集文件夹已经不在了")
    dst = os.path.join(s["dir"], f["rel"])
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if not _inside_rel(s["dir"], f["rel"]):
        raise ValueError("这个子文件夹是指到别处的链接")
    if s["keep"] and os.path.exists(dst):       # 上传途中别的程序放了一个同名的：不覆盖它
        stem, e = os.path.splitext(f["rel"])
        f["rel"] = _Names(s["dir"]).free_stem(stem, [e]) + e
        dst = os.path.join(s["dir"], f["rel"])
    part = f"{dst}.{s['id'][:8]}.part"
    try:
        shutil.move(f["tmp"], part)     # 数据目录和训练集可能不在一个盘：先挪到旁边再改名，不会出现半张图
        for k in range(6):
            try:
                os.replace(part, dst)
                break
            except PermissionError:     # 要覆盖的旧图正好被缩略图 / 浏览器 / 杀毒软件打开着：等一下就好
                if k == 5:
                    raise
                time.sleep(0.1 * (k + 1))
    except OSError:
        if os.path.exists(part):
            try:
                if not os.path.exists(f["tmp"]):
                    shutil.move(part, f["tmp"])     # 目标文件被占用：数据留着，再发一块就会重试
                else:
                    os.remove(part)
            except OSError:
                pass
        raise
    f["done"] = True


def end(sid):
    """传完或取消：清掉临时文件，已经收齐的文件留在训练集里。"""
    with _lock:
        s = _sessions.pop(sid, None)
    if not s:
        return {"done": 0, "missing": []}
    s["closed"] = True
    for f in s["files"]:        # 正在落盘的那几块先等它写完，再清临时文件、再数数
        with f["lock"]:
            pass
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
