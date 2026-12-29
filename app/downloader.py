# -*- coding: utf-8 -*-
"""下载模型文件（单个文件，或整个仓库里需要的文件），下完和官方 sha256 核对。

真正的下载在 fast_download.py——和 WWY 启动器共用的同一份引擎：
  - 线路：HF 镜像 hf-mirror / 魔搭 / HF 官方 × 直连 / 梯子（系统代理、本机代理端口、设置里填的代理），
    下载前一起测速，谁快走谁；直连连不上或者比梯子慢才走梯子。下着下着变慢 / 出错会自动换线路。
  - 多连接分段下载，下到哪里都记着：停止、断网、关掉训练器后再点，从断点接着下；收尾也一直是多连接。
这里只管训练器自己的事：要下哪些文件、存到哪、写「下完了」的标记、把进度和停止接到后台作业上。"""
import json
import os
import time

import captionutil as cu
import fast_download as fdl
import netpick
import paths
import safetensors_meta as stm
import settings


def hf_url(repo, file, endpoint=None):
    return f"{endpoint or settings.hf_endpoint()}/{repo}/resolve/main/{file}"


class Stopped(RuntimeError):
    """用户点了「停止」：不是出错（jobs.py 认 stopped 这个属性，日志里不写成报错）"""
    stopped = True


def _sources(repo, file, sha=None, size=None):
    tok = settings.load().get("hf_token")
    srcs = fdl.model_sources(repo, file, sha, size, hf_first=not settings.is_cn(),
                             hf_headers={"Authorization": f"Bearer {tok}"} if tok else None)
    proxies = [p for _, p in netpick.routes() if p]
    if not proxies:             # 梯子关了、系统代理设置还留着：明确走直连，不然每条线路都会去连那个死代理
        for s in srcs:
            s.proxy = ""
    return fdl.with_routes(srcs, proxies)


def _fetch(job, items):
    """items：[(仓库, 仓库里的路径, 保存路径, 大小, sha256)]，都下好了才返回"""
    prog = {"name": None, "hist": []}

    def progress(got, total, name):
        now = time.time()
        if name != prog["name"]:       # 换了一个文件：它可能是接着上次下的，已有的部分不能算进速度里
            prog.update(name=name, hist=[])
        h = prog["hist"]
        h.append((now, got))
        while len(h) > 2 and h[1][0] < now - 10:     # 显示最近 10 秒的速度：平均速度看不出现在快不快
            h.pop(0)
        speed = max(0, got - h[0][1]) / max(0.001, now - h[0][0]) if len(h) > 1 else 0
        eta = (total - got) / speed if speed > 0 else 0
        left = f"剩余 {int(eta // 60)} 分 {int(eta % 60)} 秒" if speed > 0 else "正在连接"
        job.set_progress(got / total if total else None,
                         f"{got / 1e9:.2f} / {total / 1e9:.2f} GB · {speed / 1e6:.1f} MB/s · {left} · {name}")

    try:
        fdl.download_many([(_sources(r, f, h, s), dest, s, h) for r, f, dest, s, h in items],
                          progress_cb=progress, cancel_flag=lambda: job.stop_flag, log_cb=job.write)
    except fdl.Cancelled:
        raise Stopped("已停止下载，下好的部分已经保存，下次会从这里接着下")
    except fdl.DownloadError as e:
        raise RuntimeError(f"下载没成功：{e}。已下载的部分保留着，重新点下载会接着下。都连不上的话请检查网络；"
                           "挂梯子的确认梯子已连接，或者到「训练器设置 → 网络」填写代理地址。")


def download(job, repo, file, dest_dir=None, dest_name=None):
    dest_dir = dest_dir or paths.DOWNLOADS
    dest = os.path.join(dest_dir, dest_name or os.path.basename(file))
    size, sha = 0, ""
    try:
        size, sha = next(((s, h) for p, s, h in netpick.list_repo_files_sha(repo) if p == file), (0, ""))
    except RuntimeError:     # 查不到文件列表：照样下，只是没有官方 sha256 可以核对
        pass
    _fetch(job, [(repo, file, dest, size, sha)])
    if dest.endswith(".safetensors"):
        _, err = stm.read_header(dest)
        if err:
            os.remove(dest)
            raise RuntimeError("下载的文件校验失败：" + err)
    job.write(f"下载完成：{dest}")
    return dest


MARK = ".lora_complete"
MARK_VERSION = 2   # 1 = 空文件（只比过大小）；2 = 记了每个文件校验过的 sha256


def sha256_file(path, job=None):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            if job is not None and job.stop_flag:
                raise Stopped("已停止，下次会重新核对这个文件")
            b = f.read(16 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def is_verified(local_dir):
    """仓库是否已经下完并校验过 sha256。以前的标记是空文件（只比大小，分块拼错了也认不出来），算没校验。"""
    try:
        with open(os.path.join(local_dir, MARK), encoding="utf-8") as f:
            return int(json.load(f).get("v") or 0) >= MARK_VERSION
    except (OSError, ValueError, AttributeError):
        return False


def drop_hub_leftovers(job, local_dir):
    """删掉 huggingface_hub 留下的半截文件（<目录>/.cache/huggingface/download/*.incomplete）。
    新版的临时文件名每次都不一样，谁也接不上，只会占硬盘（大模型一个就几 GB），还会让模型被当成没下完。"""
    d = os.path.join(local_dir, ".cache", "huggingface", "download")
    size = 0
    for dp, _, fs in os.walk(d):
        for f in fs:
            if f.endswith(".incomplete"):
                fp = os.path.join(dp, f)
                try:
                    n = os.path.getsize(fp)
                    os.remove(fp)
                    size += n
                except OSError:   # 别的程序正在用
                    pass
    if size > 100 << 20:
        job.write(f"清掉了以前没下完、已经接不上的临时文件，腾出 {size / 1e9:.2f} GB")


def weights_complete(d):
    """config.json 在、权重分片齐全（只看文件在不在，不比哈希）。"""
    if not os.path.isfile(os.path.join(d, "config.json")):
        return False
    try:
        with open(os.path.join(d, "model.safetensors.index.json"), encoding="utf-8") as f:
            shards = set((json.load(f).get("weight_map") or {}).values())
        return bool(shards) and all(os.path.isfile(os.path.join(d, s)) for s in shards)
    except FileNotFoundError:
        return any(f.endswith(".safetensors") for f in os.listdir(d))
    except (OSError, ValueError, AttributeError):
        return False


def fetch_wd14(job, repo, models_dir, launcher_models=None, launcher_dir=None):
    """复用完整的 WD14 模型；启动器目录拒绝写入时改用训练器缓存。"""
    files = ["model.onnx", "selected_tags.csv"]
    name = cu.launcher_wd14_name(repo)
    shared = (launcher_models or {}).get(name)
    if shared and all(os.path.isfile(os.path.join(shared, f)) for f in files):
        job.write(f"使用 WWY 启动器已下载的模型：{shared}")
        return shared

    own = os.path.join(models_dir, repo.replace("/", "__"))
    if is_verified(own) and all(os.path.isfile(os.path.join(own, f)) for f in files):
        job.write(f"使用训练器已下载的模型：{own}")
        return own

    if launcher_dir and name:
        shared = os.path.join(launcher_dir, name)
        try:
            if is_verified(shared) and all(os.path.isfile(os.path.join(shared, f)) for f in files):
                return shared
            job.write(f"下载 {repo} 到 WWY 启动器的模型目录：{shared}")
            return download_repo(job, repo, shared, files)
        except PermissionError as e:
            if job.stop_flag:
                raise
            job.write(f"⚠ WWY 启动器模型目录拒绝写入（{e}），改用训练器的模型目录：{own}")
    return download_repo(job, repo, own, files)


def download_repo(job, repo, local_dir, patterns=None):
    """把模型仓库里需要的文件下到 local_dir（反推模型等多文件仓库）。已经下好、大小和 sha256 都对得上的文件跳过。
    小文件先下，第一个大文件测一次线路，后面的沿用；多连接分段下载，出错 / 变慢自动换线路。
    每个文件下完都和官方 sha256 比一遍（分段 + 中途换线路时，拼错一块文件大小照样对，只有哈希能发现）；
    不对就删掉换线路重下。都对了写 .lora_complete 标记，反推进程看到它就不再联网检查。"""
    import fnmatch
    os.makedirs(local_dir, exist_ok=True)
    drop_hub_leftovers(job, local_dir)
    mark = os.path.join(local_dir, MARK)
    files = netpick.list_repo_files_sha(repo)
    files = [f for f in files if not patterns or any(fnmatch.fnmatch(f[0], pt) for pt in patterns)]
    files = [(p, s, h) for p, s, h in files if not p.startswith(".") and not p.endswith((".md", ".gitattributes"))
             and (patterns or not p.lower().endswith((".bin", ".pt", ".pth", ".msgpack", ".h5", ".ckpt"))
                  or not any(q.endswith(".safetensors") for q, _, _ in files))]   # 有 safetensors 时不下重复的旧格式权重
    if not files:
        raise RuntimeError(f"模型仓库 {repo} 里没有找到需要的文件")
    try:
        with open(mark, encoding="utf-8") as f:
            checked = json.load(f).get("sha256") or {}
    except (OSError, ValueError, AttributeError):
        checked = {}
    todo = []
    for p, s, h in files:
        fp = os.path.join(local_dir, p)
        if not os.path.isfile(fp) or (s and os.path.getsize(fp) != s):
            todo.append((p, s, h))
        elif h and checked.get(p) != h:
            job.write(f"校验已下载的 {p}（{s / 1e9:.2f} GB）…")
            if sha256_file(fp, job) == h:
                checked[p] = h
            else:
                job.write(f"⚠ {p} 和官方文件不一致（之前下载时损坏），删掉重下")
                os.remove(fp)
                todo.append((p, s, h))
    total = sum(s for _, s, _ in files)
    if todo:
        job.write(f"下载 {repo}：{len(todo)} 个文件，共 {sum(s for _, s, _ in todo) / 1e9:.2f} GB")
        _fetch(job, [(repo, p, os.path.join(local_dir, p), s, h) for p, s, h in todo])
        checked.update({p: h for p, _, h in todo if h})
    with open(mark, "w", encoding="utf-8") as f:
        json.dump({"v": MARK_VERSION, "repo": repo, "sha256": checked}, f)
    if todo:
        job.write(f"{repo} 下载完成（{total / 1e9:.2f} GB）")
    return local_dir
