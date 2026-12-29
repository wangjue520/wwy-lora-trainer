# -*- coding: utf-8 -*-
"""本地 HTTP 服务：提供界面（web/）和 JSON 接口（POST /api/<名字>）。只用标准库。"""
import email.utils
import gzip
import json
import mimetypes
import os
import re
import string
import subprocess
import sys
import threading
import time
import traceback
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import captionutil as cu
import cfgimport
import dataset
import aiconf
import diag_ai
import dsmanager
import wsup
import diagnose
import envsetup
import fixes
import gpu
import jobs
import models
import paths
import plat
import scanner
import settings
import tagging
import tasks
import thumbs
import updater
from models.base import dataset_subsets, estimate_steps

API = {}


def api(name):
    def deco(fn):
        API[name] = fn
        return fn
    return deco


# ======================= 接口 =======================
@api("boot")
def _boot(_):
    draft = settings.load_draft()
    if draft.get("model_type"):   # 比如 Windows 上草稿里还是 MOSS 专用引擎：换成同一个底模的 sd-scripts 引擎
        draft["model_type"] = models.visible_id(draft["model_type"])
    return {"version": updater.version(), "settings": settings.load(), "specs": [s.to_dict() for s in models.all_specs()],
            "spec_aliases": models.hidden_aliases(),
            "draft": draft, "gpu": gpu.info(), "env": envsetup.status(), "scan": scanner.scan_state(),
            "queue": tasks.queue_state(), "presets": settings.load_presets(),
            "tagger": {"vlm": cu.VLM_MODELS, "wd14": cu.WD14_MODELS, "prompts": cu.PROMPT_PRESETS,
                       "video_prompts": cu.VIDEO_PRESETS, "edit_prompts": cu.EDIT_PRESETS, "omni": cu.OMNI_MODELS,
                       "whisper": cu.WHISPER_MODELS, "rewrite": {k: v[0] for k, v in cu.REWRITE_PRESETS.items()},
                       "api_presets": tagging.API_PRESETS, "last_dir": tagging.last_dataset(),
                       "launcher_wd14": scanner.launcher_wd14_models(), "launcher_wd14_dir": scanner.launcher_wd14_root(),
                       "launcher_vlm": scanner.launcher_vlm_models()},
            "network": "cn" if settings.is_cn() else "global",
            "desktop": plat.has_desktop(), "can_shutdown": plat.can_shutdown(),
            "datasets_page": not plat.IS_WIN, "datasets_root": dsmanager.ROOT, "upload_base": dsmanager.upload_base(_served.get("port"))}


@api("update.check")
def _update_check(a):
    return updater.check(bool(a.get("force")))


@api("settings.save")
def _settings_save(a):
    return settings.save(a.get("patch") or {})


@api("draft.save")
def _draft_save(a):
    settings.save_draft(a.get("draft") or {})
    return True


@api("presets.save")
def _presets_save(a):
    p = settings.load_presets()
    p[a["name"]] = a["draft"]
    settings.save_presets(p)
    return p


@api("presets.delete")
def _presets_delete(a):
    p = settings.load_presets()
    p.pop(a["name"], None)
    settings.save_presets(p)
    return p


@api("presets.import")
def _presets_import(a):
    """把另一台电脑的配置存档文件整份并进来（同名覆盖）。"""
    p = settings.load_presets()
    p.update(a.get("presets") or {})
    settings.save_presets(p)
    return p


@api("config.import")
def _config_import(a):
    """读取别的训练器导出的配置 / 命令行 / LoRA 训练信息，返回换算后的预览（界面上勾选后再应用）。"""
    return cfgimport.parse(a.get("text") or "", a.get("name") or "", a.get("target") or "", a.get("current") or "")


@api("config.export")
def _config_export(a):
    import cfgexport
    return cfgexport.export(a.get("draft") or {})


@api("gpu")
def _gpu(a):
    g = gpu.info(max_age=1)
    if a.get("procs"):
        g = dict(g, procs=gpu.processes(exclude_pids=tasks.running_pids()))
    return g


@api("gpu.kill")
def _gpu_kill(a):
    return gpu.kill([int(p) for p in a.get("pids") or [] if int(p) not in tasks.running_pids()])


@api("net.detect")
def _net_detect(_):
    return settings.detect_network()


@api("net.test")
def _net_test(_):
    """测速所有下载线路（设置页「测速」按钮）。"""
    import netpick
    netpick._cache.clear()
    row = lambda xs: [{"name": x["name"], "speed": x["speed"] / 1e6} for x in xs]
    pip = netpick.rank(
        [(f"{n}（{rn}）", u.rstrip("/") + "/pip/", p) for n, u in netpick.PIP for rn, p in netpick.routes()],
        prefer="清华" if settings.is_cn() else "官方")
    return {"routes": [n for n, _ in netpick.routes()],
            "hf": row(netpick.rank_hf("openai-community/gpt2", "config.json")),
            "github": row(netpick.rank_github("https://github.com/wangjue520/danbooru-zh-dict/raw/main/README.md")),
            "pip": row(pip)}


# ---- 模型搜索 ----
@api("scan.start")
def _scan_start(_):
    scanner.start_scan_async()
    return scanner.scan_state()


@api("scan.state")
def _scan_state(_):
    return scanner.scan_state()


@api("models.list")
def _models_list(a):
    spec = models.get(a.get("model_type"))
    if not spec:
        raise ValueError("未知底模类型")
    items = scanner.list_models(force=bool(a.get("force")))
    res = {}
    for s in spec.slots:
        cands = []
        for item in items:
            status = spec.selection_status(s, item)
            if status not in ("recommended", "experimental"):
                continue
            x = dict(item, **scanner.sidecar(item["path"]))
            cands.append(dict(x, score=spec.score(s.key, x), variant=spec.variant(s.key, x),
                              experimental=status == "experimental"))
        cands.sort(key=lambda x: (x["experimental"], -x["score"], -x["size"]))
        res[s.key] = cands
    broken = [x for x in items if x["kind"] == "broken"]
    return {"slots": res, "broken": broken, "dirs": [{"dir": d, "label": l} for d, l in scanner.model_dirs()]}


@api("models.check")
def _models_check(a):
    import safetensors_meta as stm
    spec = models.get(a.get("model_type"))
    p = a.get("path") or ""
    if not os.path.isfile(p):
        return {"ok": False, "message": "文件不存在"}
    info = stm.classify(p)
    slot = next((s for s in spec.slots if s.key == a.get("slot")), None) if spec else None
    if info.get("error"):
        return {"ok": False, "message": info["error"], "info": info}
    if slot:
        import model_compat
        item = dict(info, name=os.path.basename(p), path=p)
        status = spec.selection_status(slot, item)
        if status == "blocked":
            return {"ok": False, "message": f"该文件与{slot.label}不匹配（识别为：{info['kind']}），或引擎不支持此组件。", "info": info}
        if status in ("experimental", "manual"):
            action, detail, _ = model_compat.assess(spec, slot, item, p)
            if action:
                return {"ok": True, "warning": ("开训检查会拦截此配置。" if action == "error" else "") + detail, "info": info}
            return {"ok": True, "warning": "已允许自定义模型；该精度、版本或结构未经引擎验证，实际能否训练/出图取决于引擎。", "info": info}
    return {"ok": True, "info": info}


# ---- 训练集 ----
@api("dataset.stats")
def _dataset_stats(a):
    p = dict(a.get("params") or {}, _num_gpus=len(settings.gpu_list()))
    spec = models.get(a.get("model_type") or "")
    media = spec.media if spec else "image"
    subs = dataset_subsets(p.get("dataset_dir"), p.get("repeats") or 1, p.get("use_folder_repeats", True), media=media)
    res = {"subsets": subs, "estimate": estimate_steps(p, subs), "num_gpus": p["_num_gpus"], "media": media}
    if spec and spec.control and p.get("dataset_dir"):
        from models.base import control_dir_for, control_pairs
        cd = control_dir_for(p)
        r = control_pairs(p.get("dataset_dir"), cd)
        res["control"] = {"dir": cd, "pairs": len(r["pairs"]), "missing": len(r["missing"]), "orphans": len(r["orphans"])}
    return res


@api("dataset.check")
def _dataset_check(a):
    spec = models.get(a.get("model_type") or "")
    issues, stats = diagnose.check_dataset(a.get("dir"), a.get("ext") or ".txt", spec.media if spec else "image")
    if spec and spec.control and a.get("params"):
        issues += diagnose.check_control(dict(a["params"], dataset_dir=a.get("dir")))
    return {"issues": issues, "stats": stats}


# ---- 训练集管理 / 拖拽上传（见 app/dsmanager.py） ----
@api("ds.list")
def _ds_list(_):
    r = dsmanager.listing()
    thumbs.prepare([c for x in r["items"] for c in x["covers"]])
    return r


@api("ds.create")
def _ds_create(a):
    return dsmanager.create(a.get("name"))


@api("ds.rename")
def _ds_rename(a):
    return dsmanager.rename(a.get("path"), a.get("name"))


@api("ds.copy")
def _ds_copy(a):
    return dsmanager.copy(a.get("path"), a.get("name"))


@api("ds.remove")
def _ds_remove(a):
    return dsmanager.remove(a.get("path"))


@api("ds.restore")
def _ds_restore(a):
    return dsmanager.restore(a.get("id"))


@api("ds.empty_trash")
def _ds_empty_trash(a):
    return dsmanager.empty_trash(a.get("ids"))


@api("upload.check")
def _upload_check(a):
    return dsmanager.check(a.get("dir"), a.get("names") or [])


@api("upload.begin")
def _upload_begin(a):
    return dsmanager.begin(a.get("dir"), a.get("files") or [], a.get("conflict") or "rename")


@api("upload.end")
def _upload_end(a):
    return dsmanager.end(a.get("id"))


@api("dataset.clean")
def _dataset_clean(a):
    return fixes.clean_dataset(a.get("dir"), a.get("files"))


# ---- 文件选择 ----
@api("fs.list")
def _fs_list(a):
    p = a.get("path") or ""
    exts = tuple(str(x).lower() for x in a.get("exts") or ())
    if not p or not os.path.isdir(p):
        if os.name == "nt":
            return {"path": "", "parent": "", "dirs": [{"name": f"{d}:\\", "path": f"{d}:\\"} for d in string.ascii_uppercase
                                                       if os.path.isdir(f"{d}:\\")], "files": []}
        return {"path": "", "parent": "", "dirs": plat.browse_roots(), "files": [], "images": 0}
    dirs, files = [], []
    try:
        for e in sorted(os.scandir(p), key=lambda e: e.name.lower()):
            try:
                if e.is_dir():
                    if not e.name.startswith(("$", ".")):
                        dirs.append({"name": e.name, "path": e.path})
                elif exts and e.name.lower().endswith(exts):
                    files.append({"name": e.name, "path": e.path, "size": e.stat().st_size})
            except OSError:
                pass
    except OSError as e:
        raise ValueError(f"打不开这个文件夹：{e}")
    parent = os.path.dirname(p.rstrip("\\/")) if os.path.dirname(p.rstrip("\\/")) != p.rstrip("\\/") else ""
    if os.name == "nt" and len(p.rstrip("\\/")) <= 2:
        parent = ""
    names = os.listdir(p) if os.path.isdir(p) else []
    imgs = sum(1 for f in names if f.lower().endswith(cu.IMAGE_EXTS))
    vids = sum(1 for f in names if f.lower().endswith(cu.VIDEO_EXTS))
    return {"path": p, "parent": parent, "dirs": dirs, "files": files, "images": imgs, "videos": vids}


@api("fs.open")
def _fs_open(a):
    p = a.get("path")
    if not p or not os.path.exists(p):
        raise ValueError("文件或文件夹不存在")
    if not plat.open_path(p):
        raise ValueError("系统未能打开这个路径")
    return True


@api("fs.mkdir")
def _fs_mkdir(a):
    os.makedirs(a["path"], exist_ok=True)
    return True


# ---- 队列 ----
@api("queue.list")
def _queue_list(_):
    return {"tasks": tasks.listing(), "state": tasks.queue_state(), "restart": restart_needed()}


START_TIME = time.time()
_served = {"port": None, "host": None}
_restart_cache = {"at": 0.0, "value": False}


def restart_needed():
    """训练器后端的代码（app 下的 .py、version.json）在启动之后改过，要重启才生效。
    前端文件刷新页面就生效；app/vendor、app/workers 只给训练 / 反推子进程用，每次都是新进程，不用重启。"""
    now = time.time()
    if now - _restart_cache["at"] < 5:
        return _restart_cache["value"]
    newest = os.path.getmtime(os.path.join(paths.ROOT, "version.json")) if os.path.isfile(os.path.join(paths.ROOT, "version.json")) else 0
    for root, dirs, files in os.walk(paths.APP):
        dirs[:] = [d for d in dirs if d not in ("__pycache__", "vendor", "workers")]
        for f in files:
            if f.endswith(".py"):
                try:
                    newest = max(newest, os.path.getmtime(os.path.join(root, f)))
                except OSError:
                    pass
    _restart_cache.update(at=now, value=newest > START_TIME + 2)
    return _restart_cache["value"]


@api("app.restart")
def _app_restart(_):
    """重启训练器：用启动 bat 再开一个（等这个让出端口），这个随即退出。正在训练 / 有后台作业时不重启。"""
    if any(t["status"] in ("running", "checking") for t in tasks.listing()):
        raise ValueError("正在训练，重启会中断训练；等训练结束或先冻结再重启")
    busy = [j for j in jobs.listing() if j.get("status") == "running"]
    if busy:
        raise ValueError(f"「{busy[0].get('title')}」还在进行，等它结束再重启")
    args = ["--no-browser", "--wait-port"] + (["--port", str(_served["port"])] if _served["port"] else []) \
        + (["--host", str(_served["host"])] if _served.get("host") else [])
    bat = os.path.join(paths.ROOT, "启动LoRA训练器.bat")
    if os.name == "nt" and os.path.isfile(bat):
        subprocess.Popen(["cmd", "/c", "start", "WWY LoRA 训练器", bat] + args, cwd=paths.ROOT, creationflags=0x08000000)
    else:
        subprocess.Popen([sys.executable, "-I", os.path.join(paths.APP, "main.py")] + args, cwd=paths.ROOT,
                         **plat.detach_kwargs())
    threading.Timer(1.0, lambda: os._exit(0)).start()   # 先把这次请求的回复发出去
    return True


@api("queue.add")
def _queue_add(a):
    t = tasks.add(a["draft"], a.get("name"), start=bool(a.get("start")))
    return t


@api("lora.info")
def _lora_info(a):
    import safetensors_meta
    p = a.get("path") or ""
    if not os.path.isfile(p):
        raise ValueError("找不到这个文件")
    return safetensors_meta.lora_info(p)


@api("queue.remove")
def _queue_remove(a):
    return tasks.remove(a["id"])


@api("queue.move")
def _queue_move(a):
    tasks.move(a["id"], int(a.get("delta") or 0))
    return True


@api("queue.requeue")
def _queue_requeue(a):
    t = tasks.requeue(a["id"])
    if a.get("start"):
        tasks.start_queue()
    return t


@api("queue.update")
def _queue_update(a):
    return tasks.update_task(a["id"], a.get("patch") or {})


@api("queue.start")
def _queue_start(_):
    tasks.start_queue()
    return tasks.queue_state()


@api("queue.pause")
def _queue_pause(_):
    tasks.pause_queue()
    return tasks.queue_state()


@api("queue.freeze")
def _queue_freeze(_):
    return tasks.freeze_current()


@api("queue.resume")
def _queue_resume(a):
    return tasks.resume(a["id"])


@api("queue.stop")
def _queue_stop(_):
    tasks.stop_current()
    return True


@api("queue.clear")
def _queue_clear(_):
    tasks.clear_finished()
    return True


@api("queue.log")
def _queue_log(a):
    return tasks.read_log(a["id"], int(a.get("tail") or 400))


@api("queue.task")
def _queue_task(a):
    t = tasks.get(a["id"])
    if t:
        t["outputs"] = tasks.list_outputs(t)
    return t


def _native_metrics(nd):
    """MOSS 专用引擎的 TensorBoard 标签（train/loss、train/learning_rate、train/epoch）换算成界面的几条曲线。"""
    loss = nd.get("train/loss") or []
    if not loss:
        return {}
    ep = dict(nd.get("train/epoch") or [])
    spe = sum(1 for s, _ in loss if ep.get(s, 99) <= 1.0) or 50   # 每轮步数：平均 loss 按一轮的窗口算（和 sd-scripts 一样）
    avg, win, tot = [], [], 0.0
    for s, v in loss:
        win.append(v)
        tot += v
        if len(win) > spe:
            tot -= win.pop(0)
        avg.append([s, tot / len(win)])
    by_ep = {}
    for s, v in loss:
        e = max(1, -int(-ep.get(s, 1) // 1)) if s in ep else 1
        by_ep.setdefault(e, []).append(v)
    return {"loss/average": avg, "loss/current": loss, "lr/unet": nd.get("train/learning_rate") or [],
            "loss/epoch_average": [[e, sum(v) / len(v)] for e, v in sorted(by_ep.items())]}


@api("queue.metrics")
def _queue_metrics(a):
    """训练曲线：读任务目录 logs 里的 TensorBoard 日志；没有日志（旧任务）时退回进度条里解析的平均 loss。"""
    import tbreader
    t = tasks.get(a["id"])
    if not t:
        return None
    td = os.path.join(paths.TASKS, t["id"])
    d = tbreader.read_scalars(os.path.join(td, "logs"), t.get("tb_runs"))
    if not d:
        d = _native_metrics(tbreader.read_scalars(os.path.join(td, "native_out", "tensorboard")))
    if not d and (t.get("progress") or {}).get("loss_hist"):
        d = {"loss/average": t["progress"]["loss_hist"]}
    # Automagic / EmoSens 的实际学习率（引擎日志里的 lr 只是调度器起始值）
    actual = []
    try:
        with open(os.path.join(td, "actual_lr.tsv"), encoding="utf-8") as f:
            for line in f:
                a_, b_ = line.split("	")
                actual.append([int(a_), float(b_)])
    except (OSError, ValueError):
        pass
    if actual:
        d["lr/actual"] = actual
    # 每轮学习率：每一轮结束那一步的学习率（优先用实际学习率）
    src = actual or next((v for k, v in sorted(d.items(), key=lambda kv: len(kv[0])) if k.startswith("lr/") and k != "lr/actual"), None)
    prog = t.get("progress") or {}
    try:
        n_ep = int(str(prog.get("epoch") or "").split("/")[1])
    except (IndexError, ValueError):
        n_ep = len(d.get("loss/epoch_average") or d.get("loss/epoch") or []) or int(t["params"].get("epochs") or 0)
    total = int(prog.get("total") or 0)
    if src and n_ep and total:
        spe = total / n_ep
        per_epoch, j = [], 0
        for e in range(1, n_ep + 1):
            end = round(e * spe)
            if src[-1][0] < end - 1:
                break
            while j + 1 < len(src) and src[j + 1][0] <= end:
                j += 1
            per_epoch.append([e, src[j][1]])
        if per_epoch:
            d["lr/epoch"] = per_epoch
    return {k: tbreader.downsample(v) for k, v in d.items()}


@api("fix.apply")
def _fix_apply(a):
    return fixes.apply(a.get("task"), a["fix"], a.get("data") or {})


# ---- 后台作业 ----
@api("jobs.list")
def _jobs_list(_):
    return jobs.listing()


@api("jobs.get")
def _jobs_get(a):
    j = jobs.get(a["id"])
    return j.to_dict(log_lines=int(a.get("log") or 300)) if j else None


@api("jobs.stop")
def _jobs_stop(a):
    return jobs.stop(a["id"])


@api("download.start")
def _download_start(a):
    import downloader

    def after(job):
        if job.status == "done" and a.get("slot"):
            settings.set_draft_model(a.get("model_type"), a["slot"], job.result)

    j = jobs.start("download", f"下载 {a.get('label') or a['file']}", downloader.download, a["repo"], a["file"], on_done=after)
    return j.id


# ---- 反推 ----
@api("tag.start")
def _tag_start(a):
    return tagging.start(a["cfg"]).id


@api("tag.resume_info")
def _tag_resume_info(_):
    return tagging.resume_info()


@api("tag.resume")
def _tag_resume(_):
    return tagging.resume().id


@api("tag.test_api")
def _tag_test(a):
    return tagging.test_api(a["api"])


# ---- 图片爬取（Danbooru） ----
def _on(d, job):
    """记下这个作业在读写哪个训练集：它结束之前不让改名和删除（见 dsmanager._in_use）。返回作业 id。"""
    job.dataset_dir = d
    return job.id


@api("crawl.start")
def _crawl_start(a):
    import crawler
    if jobs.find_running("crawl"):
        raise ValueError("已经有一个爬取任务在运行")
    cfg = a["cfg"]
    s = settings.load()
    cfg.setdefault("login", s.get("danbooru_login", ""))
    cfg.setdefault("api_key", s.get("danbooru_api_key", ""))

    def work(job):
        try:
            return crawler.run(job, cfg)
        except crawler.CrawlError as e:
            raise RuntimeError(str(e))
    return _on(cfg.get("out_dir"), jobs.start("crawl", f"Danbooru 爬取 · {cfg.get('tags', '')[:30]}", work))


@api("crawl.plan_dir")
def _crawl_plan_dir(a):
    import crawler
    return crawler.plan_dir(a.get("out_dir") or "", a.get("tags") or "")


@api("crawl.account")
def _crawl_account(a):
    import crawler

    class _J:
        stop_flag = False

        def write(self, *_):
            pass
    try:
        c = crawler.Client(_J(), a.get("login", ""), a.get("api_key", ""))
        level, limit = crawler.account_limit(c, a.get("login"))
        return {"ok": True, "level": level, "limit": limit}
    except crawler.CrawlError as e:
        return {"ok": False, "message": str(e)}


@api("crawl.autocomplete")
def _crawl_autocomplete(a):
    import crawler
    s = settings.load()
    try:
        return crawler.autocomplete(a.get("q", ""), s.get("danbooru_login", ""), s.get("danbooru_api_key", ""))
    except Exception:
        return []


# ---- Danbooru 中英字典 ----
@api("dict.status")
def _dict_status(_):
    import tagdict
    threading.Thread(target=tagdict.load, daemon=True).start()   # 后台读入，不卡界面
    return tagdict.status()


@api("dict.download")
def _dict_download(_):
    import tagdict
    if jobs.find_running("dict"):
        raise ValueError("字典正在下载")
    return jobs.start("dict", "下载 Danbooru 中英字典", tagdict.download).id


@api("dict.search")
def _dict_search(a):
    import tagdict
    return tagdict.search(a.get("q", ""), int(a.get("limit") or 12))


@api("dict.zh")
def _dict_zh(a):
    """标签编辑：D 站标签 → 中文和分类（空格 / 下划线写法、大小写、转义括号、别名都认）。
    返回 {"items": {标签: {"zh", "cat"}}, "missing": 字典还没下载}；字典里没有的标签不出现在 items 里。"""
    import tagdict
    if not tagdict.load():
        return {"items": {}, "missing": True}
    out = {}
    for t in a.get("tags") or []:
        k = cu.norm_tag(t)
        if not k:
            continue
        name = tagdict.resolve(k.replace(" ", "_")) or tagdict.resolve(k)
        row = tagdict.info([name]).get(name) if name else None
        if row:
            out[t] = {"zh": row.get("zh") or "", "cat": row.get("category")}
    return {"items": out, "missing": False}


@api("translate.get")
def _translate_get(a):
    import translate
    return translate.get(a.get("texts") or [])


@api("translate.start")
def _translate_start(a):
    import translate
    return translate.start(a.get("texts") or [], a.get("engine") or "local", a.get("model") or "qwen3vl4b",
                           a.get("api"), a.get("quant") or "auto").id


def _suggest(tagdict, t):
    """拼错的标签找最接近的正式写法（hatsunemiku_xyz → hatsune_miku）。"""
    return [x["name"] for x in tagdict.search(t.replace("_", " "), 4)] or tagdict.fuzzy(t, 4)


@api("dict.validate")
def _dict_validate(a):
    """检查一批输入是不是 D 站标签：字典里有的直接通过（别名换成正式名）；字典没有的去 Danbooru 在线确认。"""
    import tagdict
    out, unknown = [], []
    for raw in a.get("tags") or []:
        t = raw.strip().lower().replace(" ", "_").lstrip("-~")
        if not t:
            continue
        if "*" in t or "?" in t:
            out.append({"input": raw, "tag": t, "ok": True, "wild": True})
            continue
        r = tagdict.resolve(t)
        if r:
            info = tagdict.info([r]).get(r, {})
            out.append({"input": raw, "tag": r, "ok": True, "zh": info.get("zh", ""), "count": info.get("count", 0),
                        "category": info.get("category"), "renamed": r != t})
        else:
            out.append({"input": raw, "tag": t, "ok": False})
            unknown.append(t)
    if unknown:   # 字典只收录图数 ≥50 的标签，冷门标签在线确认
        import crawler

        class _J:
            stop_flag = False

            def write(self, *_):
                pass
        s = settings.load()
        try:
            c = crawler.Client(_J(), s.get("danbooru_login", ""), s.get("danbooru_api_key", ""))
            d = c.get("tags.json", {"search[name_comma]": ",".join(unknown), "only": "name,post_count,category", "limit": 100},
                      retries=1, timeout=8)   # 界面在等：连不上 / 很慢（国内）就先按「未确认」放行
            found = {x["name"]: x for x in d} if isinstance(d, list) else {}
            offline = False
        except Exception:
            found, offline = {}, True
        for o in out:
            f = found.get(o["tag"])
            if not o["ok"] and offline:   # 连不上 Danbooru：先放行，开爬前还会再查一次
                o.update(ok=True, unverified=True)
            elif not o["ok"] and f and f.get("post_count"):
                o.update(ok=True, count=f["post_count"], category=f.get("category"), zh="", rare=True)
            elif not o["ok"]:
                o["suggest"] = _suggest(tagdict, o["tag"])
    return out


# ---- 触发词 ----
@api("trigger.analyze")
def _trigger_analyze(a):
    import triggers
    return triggers.analyze(a["dir"], a.get("ext") or ".txt", a.get("mode") or "freq", a.get("typical"), a.get("main"), a.get("hints"),
                            auto=bool(a.get("auto")))


@api("trigger.ai")
def _trigger_ai(a):
    """触发词 · AI 自动整理（后台作业）：结果填进触发词窗口给用户确认，不直接改标签文件。拒答 / 出错的兜底见 app/trigger_ai.py。"""
    import trigger_ai
    d = a.get("dir") or ""
    if not os.path.isdir(d):
        raise ValueError("训练集文件夹不存在")
    training = bool(tasks.running_pids())   # 正在训练时不用本地模型兜底（会抢显存）
    return _on(d, jobs.start("trigger_ai", "AI 整理触发词", trigger_ai.run, d, a.get("ext") or ".txt", a.get("api"), a.get("hints"),
                             allow_local=not training))


@api("trigger.apply")
def _trigger_apply(a):
    import triggers
    return triggers.apply(a["dir"], a.get("main"), a.get("features"), a.get("outfit"), a.get("ext") or ".txt",
                          a.get("prune"), a.get("mode") or "freq", a.get("typical"))


@api("trigger.sync_prompts")
def _trigger_sync_prompts(a):
    import triggers
    prompts, n = triggers.sync_prompts(a.get("dir"), a.get("prompts") or [], bool(a.get("only_with_main")))
    info = triggers.get(a.get("dir")) or {}
    return {"prompts": prompts, "changed": n, "prompt": info.get("prompt") or ""}


@api("sample.defaults")
def _sample_defaults(a):
    spec = models.get(a.get("model_type"))
    if not spec:
        raise ValueError("未知底模类型")
    return spec.sample_defaults_for(a.get("models") or {})


@api("trigger.get")
def _trigger_get(a):
    import triggers
    return triggers.get(a.get("dir"))


@api("trigger.clear")
def _trigger_clear(a):
    import triggers
    return triggers.clear(a["dir"])


# ---- 标签编辑 ----
@api("editor.load")
def _editor_load(a):
    d = dataset.load(a["dir"], a.get("ext") or ".txt", a.get("control_dir") or "")
    dsmanager.allow(a["dir"])   # 打开着的训练集可以往里拖图片
    thumbs.prepare([it["path"] for it in d["items"]] + [c for it in d["items"] for c in it.get("controls") or []])   # 后台先把缩略图都生成好
    return d


@api("editor.save")
def _editor_save(a):
    return dataset.save_one(a["dir"], a["path"], a.get("text") or "", a.get("ext") or ".txt", a.get("base"), known="base" in a)


@api("editor.batch")
def _editor_batch(a):
    kw = dict(a.get("args") or {})
    # files 为空列表 = 当前筛选一张图都没有，不能当成「全部」（以前会把整个训练集都改了）；只有不传 / null 才是全部
    r = dataset.batch(a["dir"], a["op"], a.get("files"), a.get("ext") or ".txt", **kw)
    r["undo"] = bool(dataset._latest_backup(a["dir"]))
    return r


@api("editor.undo")
def _editor_undo(a):
    return dataset.undo(a["dir"], a.get("ext") or ".txt", a.get("id") or None, bool(a.get("dry")))


@api("editor.history")
def _editor_history(a):
    return dataset.history(a["dir"])


@api("editor.lint")
def _editor_lint(a):
    import taglint
    return taglint.run(a["dir"], a.get("ext") or ".txt", a.get("limit") or None, a.get("trigger") or None)


@api("editor.lint_fix")
def _editor_lint_fix(a):
    import taglint
    r = taglint.fix(a["dir"], a["fix"], a.get("data") or {}, a.get("ext") or ".txt")
    r["undo"] = bool(dataset._latest_backup(a["dir"]))
    return r


@api("editor.remove")
def _editor_remove(a):
    return dataset.remove_image(a["dir"], a["path"], a.get("ext") or ".txt")


# ---- 训练中测试 ----
@api("samples.comparison_models")
def _comparison_sample_models(a):
    import post_preview
    return post_preview.candidates(a.get("model_type"))


@api("launcher.send_info")
def _launcher_send_info(a):
    import launcher_send
    t = tasks.get(a["id"])
    if not t:
        return None
    outs = tasks.list_outputs(t)
    path = a.get("path") or (outs[-1]["path"] if outs else "")
    if path and not os.path.isfile(path):   # 最后一轮保存的是不带轮数后缀的最终文件
        fin = os.path.join(t["output_dir"], (t["params"].get("output_name") or "lora") + ".safetensors")
        path = fin if os.path.isfile(fin) else ""
    final = [o for o in outs if not re.search(r"-\d{6}\.safetensors$", o["name"])]
    if not a.get("path") and final:
        path = final[0]["path"]
    d = launcher_send.info(a["id"], path) if path else {"targets": launcher_send.targets()}
    d.update(outputs=outs, path=path)
    return d


@api("launcher.send")
def _launcher_send(a):
    import launcher_send
    return launcher_send.send(a["id"], a["path"], a.get("targets") or [], a.get("type") or "", a.get("trigger") or "",
                              a.get("preview"), bool(a.get("overwrite")))


@api("samples.list")
def _samples_list(a):
    t = tasks.get(a["id"])
    if a.get("with_outputs"):
        return {"samples": tasks.list_samples(t), "outputs": tasks.list_outputs(t)} if t else {"samples": [], "outputs": []}
    if not t:
        return []
    return tasks.list_samples(t)


@api("samples.why")
def _samples_why(a):
    """练完却没有测试图时，说明原因。"""
    t = tasks.get(a["id"])
    return tasks.why_no_samples(t) if t else ""


@api("samples.clear")
def _samples_clear(a):
    t = tasks.get(a["id"])
    if not t:
        raise ValueError("找不到这个任务")
    if t["status"] in ("running", "checking"):
        raise ValueError("训练中不能清空测试图")
    return tasks.clear_samples(t)


@api("samples.update_prompts")
def _samples_update_prompts(a):
    """训练中途改测试提示词（下一次出测试图起生效）。"""
    return tasks.update_sample(a["id"], a.get("prompts") or [])


# ---- 环境 / 更新 ----
@api("env.status")
def _env_status(_):
    return envsetup.status()


@api("editor.rewrite")
def _editor_rewrite(a):
    """AI 批量改写描述：本地 Qwen3-VL（只用文字能力）或 API。改写前先备份（标签编辑页「撤销批量」能还原）。"""
    d = a.get("dir") or ""
    ext = a.get("ext") or ".txt"
    files = a.get("files") or cu.list_media(d, True, "both")
    items = []
    for f in files:
        cap = cu.read_caption(f, ext)
        if (cap or "").strip():
            items.append([f, cap])
    if not items:
        raise ValueError("选中的文件都没有描述，没东西可改写")
    key = a.get("preset") or "shorten"
    ins = (a.get("instruction") or "").strip() if key == "custom" else cu.REWRITE_PRESETS[key][1]
    if not ins:
        raise ValueError("自定义改写要填指令")
    engine = a.get("engine") or "local"
    dataset._backup(d, [x[0] for x in items], ext, "AI 改写描述")
    label = "自定义" if key == "custom" else cu.REWRITE_PRESETS[key][0]

    def write(job, f, text, st):
        text = (text or "").strip()
        if text:
            cu.write_caption(f, text, ext)
            st["ok"] += 1
            job.write(f"{os.path.basename(f)}：{text[:160]}")

    def run(job):
        st = {"ok": 0, "fail": 0}
        if engine == "api":
            api_cfg = a.get("api") or {}
            for i, (f, old) in enumerate(items):
                if job.stop_flag:
                    break
                try:
                    out = tagging._api_call(api_cfg, [], ins + "\n\nOutput only the rewritten caption.\n\nCaption:\n" + old.strip(), 800)
                    write(job, f, out, st)
                except Exception as e:  # noqa: BLE001
                    st["fail"] += 1
                    job.write(f"[失败] {os.path.basename(f)}：{e}")
                job.set_progress((i + 1) / len(items), f"{i + 1} / {len(items)}")
            return dict(st, dataset_dir=d)
        py = paths.env_python()
        if not py:
            raise RuntimeError("本地改写要先安装训练环境；不装可以选 API")
        import scanner
        cf = os.path.join(paths.DATA, f"rw_{job.id}.json")
        json.dump({"files": items, "instruction": ins, "vlm": a.get("vlm") or {"model": "qwen3vl8b", "quant": "auto"},
                   "models_dir": paths.TAGGER_MODELS, "launcher_vlm": scanner.launcher_vlm_models()},
                  open(cf, "w", encoding="utf-8"), ensure_ascii=False)

        def parse(line):
            if not line.startswith("@@"):
                return True
            dd = json.loads(line[2:])
            if "i" in dd:
                job.set_progress(dd["i"] / dd["n"], f"{dd['i']} / {dd['n']}")
                if dd.get("error"):
                    st["fail"] += 1
                    job.write(f"[失败] {os.path.basename(dd['file'])}：{dd['error']}")
                else:
                    write(job, dd["file"], dd.get("text"), st)
            elif dd.get("dl") is not None:   # 模型下载进度（不写日志，只更新进度条）
                job.set_progress(dd["dl"] / dd["total"] if dd.get("total") else None, dd.get("text") or "")
            elif dd.get("text"):
                job.write(dd["text"])
            return False

        try:
            rc = job.run_cmd([py, os.path.join(paths.APP, "workers", "rewrite_worker.py"), cf], cwd=paths.APP,
                             env=settings.child_env(net=True), parse=parse)
        finally:
            try:
                os.remove(cf)
            except OSError:
                pass
        if rc != 0 and not job.stop_flag:
            raise RuntimeError("改写出错，看上面的日志（已改好的可以在标签编辑页「撤销批量」还原）")
        return dict(st, dataset_dir=d)

    return _on(d, jobs.start("rewrite", f"AI 改写描述（{label}）· {len(items)} 条", run))


@api("edit.make_controls")
def _edit_make_controls(a):
    """编辑训练集：从目标图自动造原图（灰度 / 线稿 / 模糊 / 打码 / 降分辨率 / JPEG），存到训练集的 _原图 子文件夹。"""
    d = a.get("dir") or ""
    if not os.path.isdir(d):
        raise ValueError("训练集文件夹不存在")
    files = cu.list_images(d, False)
    if not files:
        raise ValueError("这个文件夹里没有图片")
    mode = a.get("mode") or "gray"
    py = paths.env_python()
    if not py:
        raise ValueError("要先安装训练环境")
    out = (a.get("out_dir") or "").strip() or os.path.join(d, "_原图")
    cfg = {"files": files, "out_dir": out, "mode": mode, "strength": float(a.get("strength") or 0.5),
           "skip_existing": bool(a.get("skip_existing"))}
    names = {"gray": "灰度", "lineart": "线稿", "blur": "模糊", "mosaic": "打码", "lowres": "降分辨率", "jpeg": "JPEG 压缩"}

    def run(job):
        cf = os.path.join(paths.DATA, f"mk_{job.id}.json")
        json.dump(cfg, open(cf, "w", encoding="utf-8"), ensure_ascii=False)
        st = {"made": 0, "failed": 0}

        def parse(line):
            if not line.startswith("@@"):
                return True
            dd = json.loads(line[2:])
            if "i" in dd:
                job.set_progress(dd["i"] / dd["n"], f"{dd['i']} / {dd['n']}")
                if dd.get("error"):
                    st["failed"] += 1
                    job.write(f"[失败] {os.path.basename(dd['file'])}：{dd['error']}")
                elif dd.get("made"):
                    st["made"] += 1
            return False

        try:
            rc = job.run_cmd([py, os.path.join(paths.APP, "workers", "make_controls.py"), cf], cwd=paths.APP, env=settings.child_env(), parse=parse)
        finally:
            try:
                os.remove(cf)
            except OSError:
                pass
        if rc != 0 and not job.stop_flag:
            raise RuntimeError("造原图出错，看上面的日志")
        job.write(f"{names.get(mode, mode)}原图 {st['made']} 张 → {out}")
        return dict(st, out_dir=out)

    return _on(d, jobs.start("edit", f"自动造原图（{names.get(mode, mode)}）· {len(files)} 张", run))


@api("video.tools")
def _video_tools(a):
    """视频训练集工具：check 体检 / fix 统一转 24 fps / split 切片。结果写进作业日志，fix / split 输出到新文件夹。"""
    d = a.get("dir") or ""
    if not os.path.isdir(d):
        raise ValueError("训练集文件夹不存在")
    files = cu.list_media(d, True, "video")
    if not files:
        raise ValueError("这个文件夹里没有视频")
    mode = a.get("mode") or "check"
    py = paths.env_python()
    if not py:
        raise ValueError("视频工具要先安装训练环境")
    out = ""
    if mode == "fix":
        out = d.rstrip("\\/") + "_24fps"
    elif mode == "split":
        out = d.rstrip("\\/") + "_切片"
    cfg = {"mode": mode, "files": files, "out_dir": out, "seconds": float(a.get("seconds") or 5.2), "scene": bool(a.get("scene", True)),
           "ext": a.get("ext") or ".txt"}
    title = {"check": "检查视频", "fix": "视频统一转 24 fps", "split": "视频切片"}[mode] + f" · {len(files)} 个"

    def run(job):
        cf = os.path.join(paths.DATA, f"vt_{job.id}.json")
        json.dump(cfg, open(cf, "w", encoding="utf-8"), ensure_ascii=False)
        res = {"items": [], "out_dir": out, "made": 0, "problems": 0}

        def parse(line):
            if not line.startswith("@@"):
                return True
            dd = json.loads(line[2:])
            if "i" in dd:
                job.set_progress(dd["i"] / dd["n"], f"{dd['i']} / {dd['n']}")
                res["items"].append(dd)
                name = os.path.basename(dd["file"])
                if dd.get("error"):
                    job.write(f"[失败] {name}：{dd['error']}")
                elif "info" in dd:
                    inf = dd["info"]
                    res["problems"] += len(inf.get("problems") or [])
                    job.write(f"{name}：{inf.get('duration', '?')} 秒 · {inf.get('fps', '?')} fps · {inf.get('width')}×{inf.get('height')} · "
                              f"{'有声音' if inf.get('audio') else '无声音'}" + ("；⚠ " + "；".join(inf["problems"]) if inf.get("problems") else " · 没问题"))
                else:
                    res["made"] += len(dd.get("made") or [])
                    job.write(f"{name}：" + (dd.get("note") or f"→ {len(dd.get('made') or [])} 个文件"))
            return False

        try:
            rc = job.run_cmd([py, os.path.join(paths.APP, "workers", "video_tools.py"), cf], cwd=paths.APP, env=settings.child_env(), parse=parse)
        finally:
            try:
                os.remove(cf)
            except OSError:
                pass
        if rc != 0 and not job.stop_flag:
            raise RuntimeError("视频工具出错，看上面的日志")
        if out:
            job.write(f"输出到：{out}（{res['made']} 个视频，标签一起复制了）")
        return res

    return _on(d, jobs.start("video", title, run))


@api("engines.extra")
def _engines_extra(_):
    import extra_engines
    return extra_engines.status()


@api("engines.extra_install")
def _engines_extra_install(a):
    import extra_engines
    name = a.get("name")
    if name not in extra_engines.EXTRA:
        raise ValueError("未知的引擎")
    if jobs.find_running("env"):
        raise ValueError("已经有安装任务在进行")
    lab = extra_engines.EXTRA[name]["label"]
    return jobs.start("env", ("更新 " if a.get("update") else "安装 ") + lab, extra_engines.install, name, update=bool(a.get("update"))).id


@api("env.install")
def _env_install(a):
    if jobs.find_running("env"):
        raise ValueError("已经有安装任务在进行")
    mode = a.get("mode") or "install"
    if mode == "torch":
        j = jobs.start("env", "重装 PyTorch", lambda job: envsetup.install_torch(job, force=True))
    elif mode == "update":
        j = jobs.start("env", "一键更新", updater.update_all)
    elif mode == "self":
        j = jobs.start("env", "只更新训练器", updater.update_trainer_only)
    else:
        j = jobs.start("env", "修复训练环境" if mode == "repair" else "安装训练环境", envsetup.install, repair=mode == "repair")
    return j.id


# ======================= HTTP =======================
class Handler(BaseHTTPRequestHandler):
    server_version = "LoraTrainer/1.0"

    def log_message(self, fmt, *args):
        pass

    def _send(self, code, body, ctype="application/json; charset=utf-8", extra=None):
        if isinstance(body, (dict, list)) or body is None or isinstance(body, (bool, int, float, str)) and ctype.startswith("application/json"):
            body = json.dumps(body, ensure_ascii=False, default=str).encode("utf-8")
        # 文本压缩后再发：云主机的端口代理（仙宫云这类）带宽小，150 KB 的初始化数据不压要好几秒
        gz = len(body) > 2048 and not ctype.startswith("image/") and "gzip" in (self.headers.get("Accept-Encoding") or "")
        if gz:
            body = gzip.compress(body, 5)
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        if gz:
            self.send_header("Content-Encoding", "gzip")
            self.send_header("Vary", "Accept-Encoding")
        self.send_header("Content-Length", str(len(body)))
        if "Cache-Control" not in (extra or {}):
            self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        try:
            self.wfile.write(body)
        except (ConnectionAbortedError, BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        if u.path == "/trainer-health":
            return self._send(200, {"instance": paths.INSTANCE_ID})
        if u.path == "/file":
            return self._file(urllib.parse.parse_qs(u.query).get("path", [""])[0])
        if u.path == "/ws/upload":
            return wsup.handle(self)
        if u.path == "/dataset.zip":
            return self._zip(urllib.parse.parse_qs(u.query).get("dir", [""])[0])
        if u.path == "/thumb":
            src = urllib.parse.parse_qs(u.query).get("path", [""])[0]
            if src.lower().endswith(cu.IMAGE_EXTS + cu.VIDEO_EXTS) and os.path.isfile(src):   # 视频取一帧做缩略图
                t, pending = thumbs.lookup(src)
                if t:
                    with open(t, "rb") as f:
                        return self._send(200, f.read(), "image/jpeg", {"Cache-Control": "max-age=86400"})
                if pending:
                    # 还在生成：马上回 503，界面过一会儿再来取。以前这里最多等 6 秒，几十张缩略图一起等会占满浏览器的连接，
                    # 别的接口请求（批量修改、保存）都要排队，看起来就是「点了没反应」
                    return self._send(503, b"pending", "text/plain", {"Retry-After": "1"})
            return self._file(src)
        rel = u.path.lstrip("/") or "index.html"
        p = os.path.normpath(os.path.join(paths.WEB, rel))
        if not p.startswith(os.path.normpath(paths.WEB)) or not os.path.isfile(p):
            return self._send(404, b"not found", "text/plain")
        ctype = mimetypes.guess_type(p)[0] or "application/octet-stream"
        if ctype.startswith("text/") or ctype in ("application/javascript",):
            ctype += "; charset=utf-8"
        # 界面文件：没改过就回 304 不重传（云平台的端口代理慢，每次打开重下 1.8 MB 要十几秒）；字体基本不变，直接缓存 7 天
        mtime = email.utils.formatdate(int(os.path.getmtime(p)), usegmt=True)
        if self.headers.get("If-Modified-Since") == mtime:
            self.send_response(304)
            self.send_header("Last-Modified", mtime)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        cache = "max-age=604800" if rel.startswith("fonts/") else "no-cache"
        with open(p, "rb") as f:
            self._send(200, f.read(), ctype, {"Cache-Control": cache, "Last-Modified": mtime})

    def _video(self, p):
        """视频文件：支持 Range（浏览器播放器拖动进度条要用）。"""
        size = os.path.getsize(p)
        ctype = {".mp4": "video/mp4", ".m4v": "video/mp4", ".mov": "video/quicktime", ".webm": "video/webm",
                 ".mkv": "video/x-matroska"}.get(os.path.splitext(p)[1].lower(), "application/octet-stream")
        rng = self.headers.get("Range") or ""
        m = re.match(r"bytes=(\d*)-(\d*)", rng)
        start, end = 0, size - 1
        if m and (m.group(1) or m.group(2)):
            if m.group(1):
                start = int(m.group(1))
                end = int(m.group(2)) if m.group(2) else min(size - 1, start + 8 * 1024 * 1024 - 1)
            else:
                start = max(0, size - int(m.group(2)))
        end = min(end, size - 1)
        with open(p, "rb") as f:
            f.seek(start)
            body = f.read(end - start + 1)
        self.send_response(206 if m else 200)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        if m:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (ConnectionAbortedError, BrokenPipeError, ConnectionResetError):
            pass

    def _file(self, p):
        # 只给图片和视频：界面里显示训练集和测试图 / 测试视频用
        if p.lower().endswith(cu.VIDEO_EXTS) and os.path.isfile(p):
            return self._video(p)
        if not p.lower().endswith(cu.IMAGE_EXTS) or not os.path.isfile(p):
            return self._send(404, b"not found", "text/plain")
        ctype = mimetypes.guess_type(p)[0] or "image/png"
        with open(p, "rb") as f:
            self._send(200, f.read(), ctype, {"Cache-Control": "max-age=60"})

    def _zip(self, d):
        """打包下载一套训练集：边打包边发，不在云盘上再存一份。"""
        try:
            d = dsmanager._dataset(d)
        except ValueError:
            return self._send(404, b"not found", "text/plain")
        name = urllib.parse.quote(os.path.basename(d) + ".zip")
        self.send_response(200)
        self.send_header("Content-Type", "application/zip")
        self.send_header("Content-Disposition", f"attachment; filename*=UTF-8''{name}")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            dsmanager.zip_to(d, self.wfile)
        except (ConnectionAbortedError, BrokenPipeError, ConnectionResetError):
            pass
        self.close_connection = True

    def _upload(self, q):
        """收一块上传数据。云平台上主要走 WebSocket（wsup.py），这里是备用和局域网用的。只认训练器自己的页面。"""
        origin = self.headers.get("Origin") or ""
        n = self.headers.get("Content-Length") or "0"
        n = int(n) if n.isdigit() else -1
        if not 0 <= n <= dsmanager.CHUNK or not dsmanager.origin_ok(
                origin, self.headers.get("Host"), self.headers.get("X-Forwarded-Host")):
            self.close_connection = True
            return self._send(403, {"ok": False, "error": "不允许的上传"})
        extra = {"Access-Control-Allow-Origin": origin, "Vary": "Origin"} if origin else {}
        self.connection.settimeout(180)      # 传到一半断网的，别一直占着线程
        try:
            data = self.rfile.read(n)
        except OSError:
            self.close_connection = True
            return
        self.connection.settimeout(None)
        try:
            if len(data) != n:
                raise ValueError("数据没收全")
            done = dsmanager.put(q.get("id", [""])[0], int(q.get("i", ["-1"])[0]), int(q.get("off", ["-1"])[0]), data)
            self._send(200, {"ok": True, "done": done}, extra=extra)
        except (ValueError, OSError) as e:
            self._send(200, {"ok": False, "error": str(e)}, extra=extra)

    def do_POST(self):
        u = urllib.parse.urlparse(self.path)
        if u.path == "/upload":
            return self._upload(urllib.parse.parse_qs(u.query))
        if not u.path.startswith("/api/"):
            return self._send(404, {"ok": False, "error": "not found"})
        name = u.path[5:]
        fn = API.get(name)
        if not fn:
            return self._send(404, {"ok": False, "error": f"没有这个接口：{name}"})
        try:
            n = int(self.headers.get("Content-Length") or 0)
            args = json.loads(self.rfile.read(n).decode("utf-8")) if n else {}
            res = fn(args)
            self._send(200, {"ok": True, "data": res})
        except Exception as e:
            if not isinstance(e, ValueError):
                traceback.print_exc()
                diag_ai.record_error("接口 " + name, traceback.format_exc())   # 兜底：没预料到的异常也要在诊断面板里报出来
            self._send(200, {"ok": False, "error": str(e) or e.__class__.__name__})


# ======================= 诊断面板（规则 + AI，见 app/diag_ai.py；AI 配置和启动器同步，见 app/aiconf.py） =======================
@api("diag.problems")
def _diag_problems(_):
    return {"problems": [{"key": p["key"], "name": p["name"], "time": p["time"], "target": p["target"]} for p in diag_ai.problems()]}


@api("diag.info")
def _diag_info(_):
    return {"targets": diag_ai.targets(), "ai": aiconf.public()}


@api("diag.run")
def _diag_run(a):
    return diag_ai.report(a.get("target"))


@api("diag.fix")
def _diag_fix(a):
    return diag_ai.apply_action(a.get("target"), a.get("aid"), a.get("params") or {}, rule=bool(a.get("rule")))


@api("diag.undo")
def _diag_undo(a):
    return diag_ai.undo(a.get("token"))


@api("diag.ai")
def _diag_ai_start(a):
    return {"job": diag_ai.start_ai(a.get("target"), a.get("note") or "", a.get("followup"), bool(a.get("fix"))).id}


@api("diag.takeover")
def _diag_takeover(a):
    return {"job": diag_ai.start_takeover(a.get("target"), a.get("note") or "").id}


@api("diag.poll")
def _diag_poll(a):
    return diag_ai.poll(a.get("job"), a.get("since"), a.get("tk_since"))


@api("diag.cancel")
def _diag_cancel(a):
    return diag_ai.cancel(a.get("job"))


@api("diag.note_set")
def _diag_note(a):
    return {"note": aiconf.set_note(a.get("target"), a.get("text") or "")}


@api("diag.clear_errors")
def _diag_clear(a):
    diag_ai.clear_errors(a.get("ids"))
    return True


@api("diag.report_error")
def _diag_report(a):
    diag_ai.record_error("界面", str(a.get("text") or "")[:4000])
    return True


@api("diag.config")
def _diag_config(_):
    v = aiconf.sync()
    return dict(aiconf.public(), api_key=v["diag_llm_api_key"])


@api("diag.config_save")
def _diag_config_save(a):
    aiconf.save(a.get("values") or {})
    return dict(aiconf.public(), api_key=aiconf.current()["diag_llm_api_key"])


@api("diag.test")
def _diag_test(a):
    ok, text = diag_ai.ping(dict(aiconf.current(), **(a.get("values") or {})))
    return {"ok": ok, "text": text}


class _Server(ThreadingHTTPServer):
    request_queue_size = 128   # 默认只有 5：浏览器经代理并发加载二十来个文件时会排不上、一直挂着


def serve(host, port, extra=False):
    """extra：再多监听一个端口（同一个训练器，比如云平台的「打开 WebUI」按钮固定开 80 端口）。"""
    if not extra:
        _served["port"] = port
        _served["host"] = host
    httpd = _Server((host, port), Handler)
    httpd.daemon_threads = True
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    return httpd
