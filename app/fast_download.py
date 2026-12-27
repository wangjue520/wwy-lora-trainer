# -*- coding: utf-8 -*-
"""
大文件分段下载：WWY 启动器和 WWY LoRA 训练器共用的下载引擎。

★ 两个仓库里的 app/fast_download.py 是同一份文件，改了一边要原样复制到另一边（含测试 tests/test_fast_download.py）。
  所以这里不 import 任何一边自己的模块；有 requests 就用 requests（启动器），没有就用标准库 urllib（训练器自带的 Python）。

以前一个文件一条连接从头下到尾，线路只在「出错」时才换：线路没断但只有几十 KB/s 时会一直慢下去。
现在：
  1. 测速：每条线路（HF 镜像、魔搭、HF 官方…）同时各下几秒。连不上、不支持分段、文件大小对不上的剔掉，
     其余按实测速度排序，用最快的那条。
     开着梯子时，每个下载源「直连」和「走梯子」各算一条线路一起测（with_routes），谁快走谁：
     直连连不上、或者比梯子慢，才走梯子。
  2. 分段：文件切成小块，4～8 个连接同时下进同一个 .part；进度（还没下的区间）记在 .part.json，
     断了 / 取消了下次接着下。最后几块谁慢，空着的连接就分走它一半，不会剩一条连接拖尾。
  3. 换线：总速度连续一段时间明显低于测速结果（或低于 1 MB/s），重新测其他线路，明显更快就切过去；
     某条线路连着出错也换下一条。各线路上是同一个文件（大小一致，sha256 在目录里核对过）。
  4. 校验：下完把整个文件算一遍 sha256 和目录里的对比；对不上改名 .broken，不冒充好文件。

训练器老版本的 .part.json（按 64 MB 整块记的）也认，接着下。
老版本单线程下了一半的 .part（没有 .part.json）会被当成「前面这么多字节已下好」接着下；
反过来要退回单线程下载（比如只剩 Civitai 能用）时，先 to_sequential() 把 .part 截到连续下好的部分。
"""
import base64
import hashlib
import json
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from contextlib import contextmanager

try:
    import requests
except ImportError:         # 训练器自带的便携 Python 没装 requests
    requests = None

UA = "WWY-Launcher/1.0"
PIECE = 16 * 1024 * 1024          # 一块多大
STEAL_MIN = 4 * 1024 * 1024       # 剩这么多以上才分一半给空着的连接
PROBE_SECONDS = 3.0               # 测速每条线路下几秒
PROBE_BYTES = 8 * 1024 * 1024
CONNECT_TIMEOUT = 10
READ_TIMEOUT = 30                 # 一条连接 30 秒收不到数据算卡死，这块退回去重下
SLOW_WINDOW = 20.0                # 看最近这么多秒的平均速度
SLOW_FLOOR = 1024 * 1024          # 低于这个算慢（不管测速多少）
SLOW_RATIO = 1 / 3                # 低于当前线路测速结果的三分之一也算慢
RECHECK_COOLDOWN = 60.0           # 测过一次没找到更快的，隔这么久再测
SWITCH_GAIN = 1.5                 # 别的线路要快这么多倍才换
MAX_ERRORS = 5                    # 一条线路连续出错这么多次就不用了
PROGRESS_MIN = 64 * 1024          # 断开之前收到过这么多，说明线路能用：接着下，不算连续出错
SAVE_EVERY = 3.0
SMALL = 8 * 1024 * 1024           # 比这小的文件一条连接直接下，不值得测速
OLD_TRAINER_CHUNK = 64 * 1024 * 1024   # 训练器 0.1.11 及以前的断点按这个大小的整块记
_READ = 64 * 1024                 # 读一次多少：太大的话慢线路上要等很久才轮到检查取消 / 换线
_RANGE_RE = re.compile(r"bytes\s+(\d+)-(\d+)/(\d+|\*)")


# 魔搭上没有原仓库、但别人传了同一份文件的反推模型：{HF 仓库: (魔搭仓库, {路径: (大小, sha256)})}。
# sha256 和 HF 官方逐个核对过（2026-12-25）；用之前还会和这次查到的官方 sha256 再比一次，不一致就不用。
_WD_TAGS = (308468, "298633d94d0031d2081c0893f29c82eab7f0df00b08483ba8f29d1e979441217")
MS_SAME_FILES = {
    "SmilingWolf/wd-eva02-large-tagger-v3": ("fireicewolf/wd-eva02-large-tagger-v3", {
        "model.onnx": (1260435999, "9e768793060c7939b277ccb382783e8670e8a042d29d77aa736be0c8cc898bfc"),
        "selected_tags.csv": _WD_TAGS}),
    "SmilingWolf/wd-vit-tagger-v3": ("fireicewolf/wd-vit-tagger-v3", {
        "model.onnx": (378536310, "35f23693620b668f4d53fd3c62bf65e40af739bc52c7eb0fbc49258b58d065b6"),
        "selected_tags.csv": _WD_TAGS}),
    "SmilingWolf/wd-vit-large-tagger-v3": ("fireicewolf/wd-vit-large-tagger-v3", {
        "model.onnx": (1260645673, "e4c8001b000a6c98f2db10794f7c406daa79873d071d6ca924330fa053fa1845"),
        "selected_tags.csv": _WD_TAGS}),
    "SmilingWolf/wd-swinv2-tagger-v3": ("fireicewolf/wd-swinv2-tagger-v3", {
        "model.onnx": (467460978, "e6774bff34d43bd49f75a47db4ef217dce701c9847b546523eb85ff6dbba1db1"),
        "selected_tags.csv": _WD_TAGS}),
}


class DownloadError(Exception):
    pass


class Cancelled(DownloadError):
    """用户点了取消 / 停止：不是出错，已下载的部分都保留着"""


class Source:
    """一条下载线路。proxy：None = 跟着环境走（环境变量 / 系统代理），"" = 明确直连，"http://…" = 走这个代理"""

    def __init__(self, label, url, headers=None, proxy=None):
        self.label, self.url, self.headers, self.proxy = label, url, dict(headers or {}), proxy
        self.bps = 0.0
        self.errors = 0
        self.dead = False

    def __repr__(self):
        return f"Source({self.label!r})"


def model_sources(repo, path, sha256=None, size=None, hf_first=False, hf_headers=None):
    """HuggingFace 仓库里一个文件能从哪些地方下 → [Source]：HF 镜像、魔搭、HF 官方（顺序只在测不出快慢时有用）。
    魔搭上没有原仓库时，用核对过的同一份文件（MS_SAME_FILES），sha256 / 大小和官方对不上就不用。"""
    q = urllib.parse.quote(path, safe="/")
    ms_repo = repo
    if repo in MS_SAME_FILES:
        ms_repo, known = MS_SAME_FILES[repo]
        k_size, k_sha = known.get(path) or (None, None)
        same = k_sha == sha256.lower() if sha256 and k_sha else bool(k_size) and size in (None, 0, k_size)
        ms_repo = ms_repo if same else None
    mirror = Source("HF 镜像", f"https://hf-mirror.com/{repo}/resolve/main/{q}")
    hf = Source("HF 官方", f"https://huggingface.co/{repo}/resolve/main/{q}", hf_headers)
    ms = [Source("魔搭", f"https://www.modelscope.cn/models/{ms_repo}/resolve/master/{q}")] if ms_repo else []
    return [hf, mirror] + ms if hf_first else [mirror] + ms + [hf]


def env_proxy(url="https://huggingface.co/"):
    """现在环境里生效的代理地址（环境变量，或 Windows / macOS 的系统代理）；没有返回空串"""
    u = urllib.parse.urlparse(url)
    try:
        if urllib.request.proxy_bypass(u.hostname or ""):
            return ""
        ps = urllib.request.getproxies()
    except Exception:
        return ""
    p = (ps.get(u.scheme) or ps.get("all") or "").strip()
    return p if not p or "://" in p else "http://" + p


def with_routes(sources, proxies=None):
    """每个下载源拆成「直连」和「走梯子」几条线路，一起测速，谁快走谁。
    proxies：能用的代理地址列表；None = 用环境里现在生效的那个。没有梯子时原样返回。"""
    if proxies is None:
        p = env_proxy()
        proxies = [p] if p else []
    proxies = [p for p in dict.fromkeys(proxies) if p]
    if not proxies:
        return list(sources)
    out = []
    for s in sources:
        out.append(Source(f"{s.label}·直连", s.url, s.headers, ""))
        for i, p in enumerate(proxies):
            out.append(Source(f"{s.label}·梯子{i + 1 if len(proxies) > 1 else ''}", s.url, s.headers, p))
    return out


# ---------------- 联网（requests / urllib 二选一） ----------------

class _KeepAuthLocal(urllib.request.HTTPRedirectHandler):
    """跳到别的域名（HF → CDN）时不带 Authorization：token 不该给别人，CDN 的签名地址多带一个还会报错"""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and urllib.parse.urlparse(newurl).hostname != urllib.parse.urlparse(req.full_url).hostname:
            new.remove_header("Authorization")
        return new


class _UseProxy(urllib.request.BaseHandler):
    """指定了代理就一定走它（跳转后的地址也一样）。自带的 ProxyHandler 会按 NO_PROXY / 系统的例外名单偷偷改成直连"""
    handler_order = 100

    def __init__(self, proxy):
        u = urllib.parse.urlparse(proxy)
        self.addr, self.auth = u.netloc.rsplit("@", 1)[-1], ""
        if u.username:
            raw = f"{urllib.parse.unquote(u.username)}:{urllib.parse.unquote(u.password or '')}"
            self.auth = "Basic " + base64.b64encode(raw.encode()).decode()

    def http_request(self, req):
        req.set_proxy(self.addr, "http")
        if self.auth:
            req.add_unredirected_header("Proxy-Authorization", self.auth)
        return req

    https_request = http_request


class _Resp:
    def __init__(self, status, headers, chunks):
        self.status, self.headers, self.chunks = status, headers, chunks


class _Client:
    """一个线程用一个。get() 出错直接往外抛（连不上、超时、代理报错……种类很多），由调用方统一接"""

    def __init__(self):
        self._sess = {}

    def close(self):
        for s in self._sess.values():
            s.close()
        self._sess = {}

    @contextmanager
    def get(self, src, headers, connect_timeout, read_timeout):
        # 按字节位置续传、按 Content-Length 比大小：不能让 requests 默认要压缩过的内容
        h = {"User-Agent": UA, "Accept-Encoding": "identity", **src.headers, **headers}
        if requests is not None:
            s = self._sess.get(src.proxy)
            if s is None:
                s = self._sess[src.proxy] = requests.Session()
                if src.proxy is not None:
                    s.trust_env = False    # 指定了直连 / 某个代理：不让它再去读环境变量和系统代理
                    s.verify = os.environ.get("REQUESTS_CA_BUNDLE") or os.environ.get("CURL_CA_BUNDLE") or True
                    s.proxies = {"http": src.proxy, "https": src.proxy} if src.proxy else {}
            with s.get(src.url, headers=h, stream=True, timeout=(connect_timeout, read_timeout),
                       allow_redirects=True) as r:
                yield _Resp(r.status_code, r.headers, r.iter_content(_READ))
            return
        op = self._opener(src.proxy)
        try:
            r = op.open(urllib.request.Request(src.url, headers=h), timeout=read_timeout)
        except urllib.error.HTTPError as e:
            with e:
                yield _Resp(e.code, e.headers, iter(()))
            return
        with r:
            yield _Resp(r.status, r.headers, iter(lambda: r.read1(_READ), b""))

    @staticmethod
    def _opener(proxy):
        hs = [_KeepAuthLocal()]
        if proxy is not None:
            hs.append(urllib.request.ProxyHandler({}))     # 不读环境变量和系统代理
        if proxy:
            hs.append(_UseProxy(proxy))
        return urllib.request.build_opener(*hs)


def fmt_speed(bps):
    if bps >= 1024 * 1024:
        return f"{bps / 1048576:.1f} MB/s"
    return f"{bps / 1024:.0f} KB/s"


def default_threads(size):
    if size >= 1024 ** 3:
        return 8
    if size >= 256 * 1024 ** 2:
        return 6
    return 4


# ---------------- 续传记录 ----------------

def _state_path(part):
    return part + ".json"


def _load_state(part, size, sure=True):
    """→ 还没下的区间 [[起, 止)…]；没有记录 / 对不上就当从头下。sure：下完有 sha256 可以核对"""
    try:
        with open(_state_path(part), encoding="utf-8") as f:
            st = json.load(f)
        if st.get("size") == size and os.path.isfile(part):
            todo = [[int(a), int(b)] for a, b in st.get("todo") or [] if 0 <= int(a) < int(b) <= size]
            return todo
        if st.get("total") == size and "done" in st and os.path.isfile(part):   # 训练器老版本的记录
            done, n = {int(i) for i in st["done"] or []}, OLD_TRAINER_CHUNK
            return [[a, min(size, a + n)] for a in range(0, size, n) if a // n not in done]
    except (OSError, ValueError, TypeError, AttributeError):
        pass
    if os.path.isfile(_state_path(part)):
        _remove(_state_path(part))
        _remove(part)
        return [[0, size]]
    # 老版本单线程留下的 .part：前面这些字节是连续下好的
    try:
        have = os.path.getsize(part)
    except OSError:
        return [[0, size]]
    # 正好是完整大小又没有记录的：可能是老版本先占好位置、还没下完就断了的空文件，核对不了就重新下
    if 0 < have < size or have == size and sure:
        return [[have, size]] if have < size else []
    _remove(part)
    return [[0, size]]


def _save_state(part, size, todo):
    tmp = _state_path(part) + ".tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"size": size, "todo": todo}, f)
        os.replace(tmp, _state_path(part))
        return True
    except OSError:      # 杀毒软件正占着文件之类：不影响下载，下次再记
        return False


def _remove(path):
    try:
        os.remove(path)
    except OSError:
        pass


def partial_bytes(part):
    """.part 里实际下好了多少字节（分段下载时文件大小不等于下好的量）"""
    try:
        with open(_state_path(part), encoding="utf-8") as f:
            st = json.load(f)
        if "done" in st and "total" in st:      # 训练器老版本的记录
            n, total = OLD_TRAINER_CHUNK, int(st["total"])
            return sum(max(0, min(total, (int(i) + 1) * n) - int(i) * n) for i in st["done"] or [])
        return max(0, int(st["size"]) - sum(int(b) - int(a) for a, b in st.get("todo") or []))
    except (OSError, ValueError, TypeError, KeyError):
        pass
    try:
        return os.path.getsize(part)
    except OSError:
        return 0


def to_sequential(part):
    """要改用单线程续传前调用：把分段的 .part 截到从头连续下好的那部分，删掉记录"""
    sp = _state_path(part)
    if not os.path.isfile(sp):
        return
    keep = 0
    try:
        with open(sp, encoding="utf-8") as f:
            st = json.load(f)
        if "done" in st and "total" in st:      # 训练器老版本的记录
            size = int(st["total"])
            todo = _load_state(part, size)
        else:
            size = int(st["size"])
            todo = sorted([int(a), int(b)] for a, b in st.get("todo") or [])
        keep = todo[0][0] if todo else size
    except (OSError, ValueError, TypeError, KeyError):
        keep = 0
    try:
        if keep > 0 and os.path.isfile(part):
            with open(part, "r+b") as f:
                f.truncate(keep)
        else:
            _remove(part)
    except OSError:
        _remove(part)
    _remove(sp)


# ---------------- 测速 ----------------

def _probe_one(src, seconds, out, stop):
    t0 = time.monotonic()
    got, first, total, err = 0, None, None, ""
    client = _Client()
    try:
        with client.get(src, {"Range": f"bytes=0-{PROBE_BYTES - 1}"}, CONNECT_TIMEOUT, 8) as r:
            if r.status != 206:
                err = "不支持分段下载" if r.status == 200 else f"HTTP {r.status}"
            else:
                m = _RANGE_RE.match(r.headers.get("Content-Range", ""))
                if not m or m.group(3) == "*":
                    err = "没给出文件大小"
                else:
                    total = int(m.group(3))
                    for chunk in r.chunks:
                        if first is None:
                            first = time.monotonic()
                        got += len(chunk)
                        if stop() or time.monotonic() - t0 > seconds or got >= PROBE_BYTES:
                            break
                    else:       # 对方提前断开：urllib 不报错，只是读到头了
                        if got < min(PROBE_BYTES, total):
                            err = "连接中断"
    except Exception as e:      # 连不上、超时、证书、代理报错……都算这条线路不能用
        err = type(getattr(e, "reason", None) or e).__name__ if isinstance(e, urllib.error.URLError) else type(e).__name__
    finally:
        client.close()
    if total and got >= PROGRESS_MIN:      # 下了一截才断的线路照样能用（分段下载会从断的地方接着下）
        err = ""
    end = time.monotonic()
    t_from = first if (first and got >= 512 * 1024) else t0
    out[src] = (got / max(end - t_from, 0.05) if not err else 0.0, total, err)


def probe(sources, size=None, seconds=None, cancelled=None):
    """
    同时测每条线路 → (能用的线路按速度从快到慢, 实际文件大小, [(线路, 原因)…] 不能用的)。
    size 已知时只认大小一致的线路；不知道（或没有一条一致）时认多数线路报的大小。
    """
    seconds = PROBE_SECONDS if seconds is None else seconds
    out = {}
    stop = cancelled or (lambda: False)
    ts = [threading.Thread(target=_probe_one, args=(s, seconds, out, stop), daemon=True) for s in sources]
    for t in ts:
        t.start()
    deadline = time.monotonic() + seconds + CONNECT_TIMEOUT + 10
    while any(t.is_alive() for t in ts) and time.monotonic() < deadline and not stop():
        time.sleep(0.05)       # 不死等：点了取消马上返回
    bad, ok = [], []
    for s in sources:
        bps, total, err = out.get(s, (0.0, None, "超时"))
        if err or not total:
            bad.append((s, err or "连不上"))
        else:
            ok.append((s, bps, total))
    sizes = [t for _s, _b, t in ok]
    if size and size in sizes:
        real = size
    elif sizes:
        real = max(set(sizes), key=lambda x: (sizes.count(x), x))
    else:
        real = size
    usable = []
    for s, bps, total in ok:
        if total != real:
            bad.append((s, f"文件大小不一致（{total} 字节）"))
            continue
        s.bps = bps
        usable.append(s)
    usable.sort(key=lambda s: -s.bps)
    return usable, real, bad


# ---------------- 下载 ----------------

class _Piece:
    __slots__ = ("cur", "end")

    def __init__(self, cur, end):
        self.cur, self.end = cur, end


class _Job:
    def __init__(self, part, size, todo, sources, threads, cancel, log):
        self.part, self.size = part, size
        self.queue = []
        for a, b in todo:
            while a < b:
                self.queue.append(_Piece(a, min(b, a + PIECE)))
                a += PIECE
        self.flying = set()
        self.done = size - sum(b - a for a, b in todo)
        self.sources = sources
        self.src = sources[0]
        self.gen = 0
        self.lock = threading.Lock()
        self.stop = False
        self.fatal = None
        self.cancel = cancel
        self.log = log
        # 小文件不开满：每个连接至少分到 STEAL_MIN（最后一块会被空着的连接分走一半，块数少也用得上多连接）
        self.threads = max(1, min(threads, sum(b - a for a, b in todo) // STEAL_MIN))

    def todo(self):
        with self.lock:
            return sorted([p.cur, p.end] for p in list(self.queue) + list(self.flying) if p.cur < p.end)

    def _take(self):
        with self.lock:
            if self.queue:
                p = self.queue.pop(0)
                self.flying.add(p)
                return p
            # 没有整块了：把还在下的里面剩得最多的那块分一半过来
            big = max(self.flying, key=lambda p: p.end - p.cur, default=None)
            if big is None or big.end - big.cur < STEAL_MIN:
                return None
            mid = big.cur + (big.end - big.cur) // 2
            p = _Piece(mid, big.end)
            big.end = mid
            self.flying.add(p)
            return p

    def _give_back(self, p):
        with self.lock:
            self.flying.discard(p)
            if p.cur < p.end:
                self.queue.insert(0, p)

    def _finish(self, p):
        with self.lock:
            self.flying.discard(p)

    def worker(self):
        client = _Client()
        try:
            while not self.stop:
                p = self._take()
                if p is None:
                    with self.lock:
                        if not self.flying and not self.queue:
                            return
                    time.sleep(0.2)     # 别的连接还在下最后几块，等它们（出错退回来的块还要接着下）
                    continue
                src, gen, start = self.src, self.gen, p.cur
                try:
                    ok = self._fetch(client, p, src, gen)
                except Exception as e:      # 一律退回重下：线程要是死在这里，它手上那块就没人下了，会一直卡住
                    ok = False
                    if gen != self.gen or self.stop:
                        pass                    # 已经换了线路 / 正在停：旧连接的结果不算数
                    elif p.cur - start >= PROGRESS_MIN:
                        src.errors = 0
                    else:
                        src.errors += 1
                        if src.errors >= MAX_ERRORS and not src.dead:
                            src.dead = True
                            self.log(f"{src.label} 连续出错（{e}），不再用这条线路")
                        time.sleep(min(5, src.errors))
                if ok:
                    src.errors = 0
                    self._finish(p)
                else:
                    self._give_back(p)
        finally:
            client.close()

    def _fetch(self, client, p, src, gen):
        with client.get(src, {"Range": f"bytes={p.cur}-{p.end - 1}"}, CONNECT_TIMEOUT, READ_TIMEOUT) as r:
            if r.status != 206:
                raise DownloadError(f"{src.label} 返回 HTTP {r.status}")
            m = _RANGE_RE.match(r.headers.get("Content-Range", ""))
            if not m or int(m.group(1)) != p.cur or (m.group(3) != "*" and int(m.group(3)) != self.size):
                raise DownloadError(f"{src.label} 返回的分段对不上")
            with open(self.part, "r+b", buffering=0) as f:
                f.seek(p.cur)
                for chunk in r.chunks:
                    if self.stop or gen != self.gen:
                        return False
                    with self.lock:
                        room = p.end - p.cur
                    if room <= 0:
                        break
                    chunk = chunk[:room]
                    f.write(chunk)
                    with self.lock:
                        p.cur += len(chunk)
                        self.done += len(chunk)
                    if p.cur >= p.end:
                        break
        if p.cur < p.end:       # 没读满就结束了。urllib 遇到断线不报错，不当成出错的话会一直重连下去
            raise DownloadError("连接中断")
        return True

    def alive(self):
        return [s for s in self.sources if not s.dead]


def download(sources, dest_dir, name, size=None, sha256=None, progress_cb=None, cancel_flag=None,
             log_cb=None, threads=None, probed=False):
    """
    分段下载一个文件 → (最终路径, hash_ok)；hash_ok 为 None 表示没有 sha256 可对。
    校验不过时返回 (.broken 路径, False)。下不完抛 DownloadError（.part 和进度保留，下次接着下）。
    取消时抛 Cancelled（DownloadError 的一种）。
    sources：[Source]，同一个文件的不同线路。probed：线路刚测过、已经从快到慢排好（一个仓库好几个大文件时
    不用每个都测一遍），这时必须给 size。
    """
    log = log_cb or (lambda t: None)
    cancelled = cancel_flag or (lambda: False)
    os.makedirs(dest_dir, exist_ok=True)
    final = os.path.join(dest_dir, name)
    part = final + ".part"

    if probed and size:
        usable, real, bad = list(sources), size, []
        for s in usable:
            s.errors, s.dead = 0, False
    else:
        usable, real, bad = probe(sources, size, cancelled=cancelled)
    if cancelled():
        raise Cancelled("下载已取消（已下载的部分保留，下次会接着下）")
    speeds = "、".join([f"{s.label} {fmt_speed(s.bps)}" for s in usable]
                      + [f"{s.label}（{why}）" for s, why in bad])
    if not usable:
        raise DownloadError(f"没有能分段下载的线路：{speeds}")
    if size and real != size:
        if not sha256:       # 没有 sha256 就查不出下错了文件，不能换成别的大小
            raise DownloadError(f"线路上的文件大小（{real}）和要下的（{size}）不一致，没法确认是不是同一个文件：{speeds}")
        log(f"线路报的文件大小（{real}）和目录里记的（{size}）不一样，按线路的下（下完照样校验）")
    size = real

    todo = _load_state(part, size, bool(sha256))
    if not os.path.isfile(part):
        open(part, "wb").close()
        todo = [[0, size]]
    _save_state(part, size, todo)      # 先记断点再下：刚开始就被关掉时，没有记录会把带空洞的文件当成下好了一半
    n = threads or default_threads(size)
    job = _Job(part, size, todo, usable, n, cancelled, log)
    if job.done:
        log(f"接着上次的 {job.done / 1048576:.0f} / {size / 1048576:.0f} MB 续传")
    log(f"测速：{speeds} → 用 {job.src.label}，{job.threads} 个连接分段下载")

    ts = [threading.Thread(target=job.worker, daemon=True, name=f"dl-{i}") for i in range(job.threads)]
    for t in ts:
        t.start()
    samples = [(time.monotonic(), job.done)]
    last_save = last_check = time.monotonic()
    cancelled_now = False
    switched_at = -1          # 上次换线时下了多少字节
    try:
        while any(t.is_alive() for t in ts):
            time.sleep(0.25)
            now = time.monotonic()
            if progress_cb:
                progress_cb(job.done, size)
            if cancelled():
                cancelled_now = True
                job.stop = True
                break
            if now - last_save >= SAVE_EVERY:
                _save_state(part, size, job.todo())
                last_save = now
            samples.append((now, job.done))
            while len(samples) > 2 and samples[1][0] <= now - SLOW_WINDOW:
                samples.pop(0)
            # 当前线路出错太多：换下一条
            if job.src.dead:
                rest = job.alive()
                if not rest:
                    job.stop = True
                    job.fatal = "所有线路都连续出错"
                    break
                with job.lock:
                    job.src = rest[0]
                    job.gen += 1
                log(f"改用 {job.src.label} 接着下")
                samples, last_check, switched_at = [(now, job.done)], now, job.done
                continue
            # 持续低速：测一下别的线路，明显更快就换
            span = now - samples[0][0]
            # 刚换过来的线路还一点数据都没给：先等它（一直不给会超时算出错）。
            # 不等的话，几条都是测速快、真下时要等很久的线路会来回换，永远下不动
            if span >= SLOW_WINDOW * 0.9 and now - last_check >= SLOW_WINDOW and job.done != switched_at:
                bps = (job.done - samples[0][1]) / span
                if bps < SLOW_FLOOR or bps < job.src.bps * SLOW_RATIO:
                    last_check = now + RECHECK_COOLDOWN - SLOW_WINDOW
                    others = [s for s in job.alive() if s is not job.src]
                    if others:
                        better, _real, _bad = probe(others, size, cancelled=cancelled)
                        if better and better[0].bps > bps * SWITCH_GAIN:
                            with job.lock:
                                job.src = better[0]
                                job.gen += 1
                            log(f"最近 {SLOW_WINDOW:.0f} 秒只有 {fmt_speed(bps)}，"
                                f"{job.src.label} 测出来 {fmt_speed(job.src.bps)}，换过去接着下")
                            samples, last_check = [(time.monotonic(), job.done)], time.monotonic()
                            switched_at = job.done
                        else:
                            log(f"最近 {SLOW_WINDOW:.0f} 秒只有 {fmt_speed(bps)}，别的线路也没更快，继续用 {job.src.label}")
    finally:
        job.stop = job.stop or cancelled_now
        for t in ts:
            t.join(READ_TIMEOUT + 5)
        todo = job.todo()
        _save_state(part, size, todo)

    if cancelled_now or cancelled():
        raise Cancelled(f"下载已取消（已下载 {job.done / 1048576:.0f} MB，下次会接着下）")
    if todo:
        raise DownloadError(f"{job.fatal or '没下完'}：已下载 {job.done / 1048576:.0f} / "
                            f"{size / 1048576:.0f} MB，进度已保留，下次接着下")
    if progress_cb:
        progress_cb(size, size)

    hash_ok = None
    if sha256:
        log("下载完了，核对 sha256（大文件要等一会）")
        hash_ok = _sha256(part, cancelled) == sha256.lower()
    elif os.path.getsize(part) != size:
        raise DownloadError("下载完的文件大小不对，已保留，请重新下载")
    out = final
    if hash_ok is False:
        out = final + ".broken"
        _remove(out)
    os.replace(part, out)
    _remove(_state_path(part))       # 改好名才删断点记录：文件正好被占用改不了名时，下次不用重下
    return out, hash_ok


# ---------------- 单连接（小文件，或者没有线路支持分段） ----------------

def _sha256(path, cancelled=lambda: False):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            if cancelled():
                raise Cancelled("已停止，下次会重新核对这个文件")
            b = f.read(8 * 1024 * 1024)
            if not b:
                return h.hexdigest()
            h.update(b)


def download_single(sources, dest_dir, name, size=None, sha256=None, progress_cb=None, cancel_flag=None, log_cb=None):
    """一条连接从头下到尾，按顺序换线路，断了接着下。返回最终路径；都不行抛 DownloadError。"""
    log, cancelled = log_cb or (lambda t: None), cancel_flag or (lambda: False)
    os.makedirs(dest_dir, exist_ok=True)
    final = os.path.join(dest_dir, name)
    part = final + ".part"
    to_sequential(part)
    fails, client = [], _Client()
    try:
        for attempt in range(2):
            for src in sources:
                if cancelled():
                    raise Cancelled("下载已取消（已下载的部分保留，下次会接着下）")
                try:
                    have = os.path.getsize(part) if os.path.isfile(part) else 0
                    if have and (not size or have > size):   # 不知道多大就没法判断是不是同一个文件，从头下
                        _remove(part)
                        have = 0
                    total = size or 0
                    if not have or have < size:              # 正好等于：上次下完了没来得及核对，直接去核对
                        with client.get(src, {"Range": f"bytes={have}-"} if have else {}, CONNECT_TIMEOUT, READ_TIMEOUT) as r:
                            if r.status not in (200, 206):
                                raise DownloadError(f"HTTP {r.status}")
                            if have and r.status == 200:
                                have = 0              # 服务器不认续传，从头来
                            total = have + int(r.headers.get("Content-Length") or 0)
                            with open(part, "ab" if have else "wb") as f:
                                for chunk in r.chunks:
                                    if cancelled():
                                        raise Cancelled(f"下载已取消（已下载 {have / 1048576:.0f} MB，下次会接着下）")
                                    f.write(chunk)
                                    have += len(chunk)
                                    if progress_cb:
                                        progress_cb(have, size or total or have)
                    if size and have > size:
                        _remove(part)
                        raise DownloadError(f"大小不对（{have} / {size} 字节）")
                    if have < (size or total or 0):
                        raise DownloadError(f"连接中断（{have} / {size or total} 字节）")
                    if sha256 and _sha256(part, cancelled) != sha256.lower():
                        _remove(part)
                        raise DownloadError("和官方 sha256 不一致")
                    os.replace(part, final)
                    return final
                except Cancelled:
                    raise
                except Exception as e:
                    fails.append(f"{src.label}：{e if isinstance(e, DownloadError) else type(e).__name__}")
                    log(f"{fails[-1]}，换一条线路")
            if attempt == 0 and not cancelled():
                time.sleep(2)
    finally:
        client.close()
    raise DownloadError("所有线路都没下成：" + "；".join(fails[-6:]))


# ---------------- 一次下好几个文件 ----------------

def _reuse(ranked, sources):
    """刚测过速的线路顺序套到另一个文件上（同一个仓库的文件，哪条线路快都一样）"""
    speed = {s.label: s.bps for s in ranked}
    out = [s for s in sources if s.label in speed]
    for s in out:
        s.bps = speed[s.label]
    return sorted(out, key=lambda s: -s.bps)


def download_many(items, progress_cb=None, cancel_flag=None, log_cb=None):
    """
    下一组文件（一个模型仓库）。items：[(线路 [Source], 保存路径, 大小, sha256)]，大小 / sha256 不知道就给 0 / ""。
    小文件单连接；大文件测速 + 分段，只在第一个大文件时测一次，后面沿用。下完核对 sha256，不对就删掉换线路重下一次。
    progress_cb(这一组已下载字节, 总字节, 正在下的文件名)。下不成抛 DownloadError，取消抛 Cancelled。
    """
    log, cancelled = log_cb or (lambda t: None), cancel_flag or (lambda: False)
    total, base, ranked = sum(i[2] or 0 for i in items), 0, None
    items = sorted(items, key=lambda i: i[2] or 0)
    for k, (sources, dest, size, sha) in enumerate(items):
        if cancelled():
            raise Cancelled("下载已取消（已下载的部分保留，下次会接着下）")
        d, name = os.path.dirname(dest), os.path.basename(dest)
        log(f"[{k + 1}/{len(items)}] {name}" + (f"（{size / 1e6:.1f} MB）" if size else ""))
        cb = (lambda got, all_, base=base, name=name: progress_cb(base + got, total or all_, name)) if progress_cb else None
        kw = dict(progress_cb=cb, cancel_flag=cancel_flag, log_cb=log_cb)
        if size and size < SMALL:
            order = _reuse(ranked, sources) if ranked else []
            download_single(order + [s for s in sources if s not in order], d, name, size, sha, **kw)
            base += size
            continue
        for attempt in range(2):
            order = _reuse(ranked, sources) if ranked else []
            try:
                if not order:
                    order, real, bad = probe(sources, size or None, cancelled=cancelled)
                    if cancelled():
                        raise Cancelled("下载已取消（已下载的部分保留，下次会接着下）")
                    if not order:
                        why = "、".join(f"{s.label}（{w}）" for s, w in bad)
                        log(f"没有能分段下载的线路：{why}；改成一条连接逐条线路试")
                        download_single(sources, d, name, size, sha, **kw)
                        break
                    ranked, size = order, size or real
                    if real != size:       # 线路上的文件和官方列表对不上（刚更新过 / 镜像没同步）
                        raise DownloadError(f"线路上的文件大小（{real}）和官方的（{size}）不一致")
                path, ok = download(order, d, name, size=size, sha256=sha or None, probed=True, **kw)
                if ok is not False:
                    break
                _remove(path)
                if len(sources) > 1:       # 说不准是哪条线路给的坏数据：重下时先不用刚才那条主力
                    sources = [s for s in sources if s.url != order[0].url] or sources
                raise DownloadError("下载完核对不通过（和官方 sha256 不一致），已删掉")
            except Cancelled:
                raise
            except DownloadError as e:
                ranked = None             # 重新测速
                if attempt:
                    raise
                log(f"⚠ {name}：{e}。重新测速再试一次")
        base += size or 0
