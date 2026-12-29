# -*- coding: utf-8 -*-
"""训练任务队列：多个任务排队，按顺序一个接一个训练。

任务状态：queued 排队中 / checking 体检中 / blocked 等用户确认 / running 训练中 /
         paused 已冻结（训练状态已保存、显存已释放，可继续）/ done 完成 / failed 失败 / stopped 已停止
队列状态（data/queue.json）重启训练器后保留；正在训练的任务在重启后标为「已中断」。"""
import copy
import json
import math
import os
import re
import shutil
import subprocess
import threading
import time
import traceback
import uuid

import diagnose
import gpu
import models
from models.base import ParamError
import paths
import plat
import settings
from vendor import sd_resume_fix
from jobs import kill_tree, decode_line, NO_WINDOW

QUEUE_FILE = os.path.join(paths.DATA, "queue.json")

_lock = threading.RLock()
_tasks = []
_state = {"running": False, "paused": False, "current": None, "proc": None, "stop_req": False, "freeze_req": False}
_cond = threading.Condition(_lock)

RE_STEPS = re.compile(r"(?<!Denoising )(?<!Sampling )steps:\s*(\d+)%\|[^|]*\|\s*(\d+)/(\d+)\s*\[([\d:]+)<([\d:?]+)")
RE_SAMPLING = re.compile(r"(?:Denoising|Sampling) steps:\s*\d+%\|[^|]*\|\s*(\d+)/(\d+)")   # 训练中出测试图的进度条
RE_LOSS = re.compile(r"avr_loss=([\d.eE+-]+|nan)")
RE_EPOCH = re.compile(r"\bepoch (\d+)/(\d+)", re.I)


def _hms(s):
    """进度条里的时间「MM:SS」或「H:MM:SS」→ 秒。"""
    try:
        parts = [int(x) for x in s.split(":")]
    except ValueError:
        return None
    sec = 0
    for x in parts:
        sec = sec * 60 + x
    return sec
ANSI = re.compile(r"\[[0-9;?]*[A-Za-z]")
RE_CACHE = re.compile(r"(\d+)%\|[^|]*\|\s*(\d+)/(\d+)")
PAUSE_STATE = "paused_state"   # 冻结时训练状态存在任务目录的这个子文件夹


def _save():
    with _lock:
        data = [{k: v for k, v in t.items() if not k.startswith("_")} for t in _tasks]
    tmp = QUEUE_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    os.replace(tmp, QUEUE_FILE)


def load():
    global _tasks
    try:
        with open(QUEUE_FILE, encoding="utf-8") as fh:
            _tasks = json.load(fh)
    except Exception:
        _tasks = []
    for t in _tasks:
        if t.get("status") in ("running", "checking"):
            t["status"] = "stopped"
            t["message"] = "训练器关闭时任务被中断"
        _migrate(t)
    _save()


def _vram_gb():
    try:
        return float(gpu.info().get("total_gb") or 0)
    except Exception:
        return 0


def _migrate_note(t):
    """先判断要不要换引擎，要换才去查显存（nvidia-smi 慢，不在每次重试时都跑）。"""
    if models.runnable(t.get("model_type")):
        return ""
    return models.migrate_task(t, _vram_gb())


def _migrate(t):
    """本机跑不了的引擎（Windows 上的 MOSS 专用引擎）换成同一底模能用的引擎。
    因为这个原因失败的任务改成「已停止」，点「从头重新训练」就能直接练，不会再报同一个错。"""
    note = _migrate_note(t)
    if not note:
        return ""
    if t.get("status") == "failed":
        t.update(status="stopped", error=None, issues=None, progress=None, resume=None)
    if t.get("status") != "queued":
        t["message"] = note
    return note


def _find(tid):
    for t in _tasks:
        if t["id"] == tid:
            return t
    return None


def task_dir(t):
    d = os.path.join(paths.TASKS, t["id"])
    os.makedirs(d, exist_ok=True)
    return d


def log_path(t):
    return os.path.join(task_dir(t), "train.log")


def listing():
    with _lock:
        out = [{k: v for k, v in t.items() if not k.startswith("_")} for t in _tasks]
    for t in out:   # 停止 / 失败 / 冻结的任务能不能一键续训
        spec = models.get(t["model_type"])
        if spec and spec.resume and t["status"] in ("paused", "stopped", "failed"):
            r = resume_info(t)
            t["can_resume"] = r["label"] if r else ""
    return out


def get(tid):
    with _lock:
        t = _find(tid)
        return copy.deepcopy({k: v for k, v in t.items() if not k.startswith("_")}) if t else None


def read_log(tid, tail=400):
    t = _find(tid)
    if not t:
        return []
    p = log_path(t)
    if not os.path.isfile(p):
        return []
    with open(p, "r", encoding="utf-8", errors="replace") as f:
        lines = f.readlines()
    return [x.rstrip("\n") for x in lines[-tail:]]


# ---------------- 队列操作 ----------------
def _output_dir(draft, name):
    """任务的保存位置：开了「每个任务单独建子文件夹」时是 <保存位置>/<保存名称>。"""
    out_dir = (draft.get("output_dir") or settings.load()["output_dir"]).strip()
    return os.path.join(out_dir, name or "lora") if draft.get("subdir_per_task", True) else out_dir


def _same_path(a, b):
    return bool(a and b) and os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def _name_taken(draft, name):
    """这个保存名称会不会和别人撞上：队列里的任务（完成了也算，它的 LoRA / 测试图还在那里）或保存位置里上次训练留下的结果。
    撞上返回原因，没撞上返回 ""。"""
    d = _output_dir(draft, name)
    with _lock:
        for t in _tasks:
            if _same_path(t.get("output_dir"), d) and (t["params"].get("output_name") or "lora") == name:
                return f"队列里的任务「{t['name']}」用的就是这个名字和位置"
    mine = re.compile(re.escape(name) + r"(-\d{6})?(-state|_comfy)?(\.safetensors)?$")
    try:
        if any(mine.fullmatch(fn) for fn in os.listdir(d)):
            return "保存位置里已经有上次训练的同名 LoRA"
        if any(fn.startswith(name + "_") for fn in os.listdir(os.path.join(d, "sample"))):
            return "保存位置里已经有上次训练的同名测试图"
    except OSError:
        pass
    return ""


def unique_name(draft, name):
    """保存名称撞上了就加「(1)」「(2)」……（像 Windows 复制文件那样），绝不写进别人的文件夹、覆盖别人的 LoRA。"""
    if not _name_taken(draft, name):
        return name
    m = re.fullmatch(r"(.*?)\((\d+)\)", name)
    base, n = (m.group(1), int(m.group(2))) if m else (name, 0)
    for k in range(n + 1, n + 1000):
        cand = f"{base}({k})"
        if not _name_taken(draft, cand):
            return cand
    return f"{base}({time.strftime('%m%d%H%M%S')})"


def add(draft, name=None, start=False):
    spec = models.get(draft.get("model_type"))
    if not spec:
        raise ValueError("请先在「模型设置」选择底模类型")
    conv = None if models.runnable(spec.id) else \
        models.convert(spec.id, dict(spec.defaults(), **(draft.get("params") or {})), draft.get("models"), _vram_gb())
    if conv:   # 本机跑不了的引擎（旧页面 / 旧存档带进来的）：换成同一底模能用的引擎再排队
        spec, cp, cm, _note = conv
        draft = dict(draft, model_type=spec.id, params=cp, models=cm)
    p = dict(spec.defaults())
    p.update(draft.get("params") or {})
    check_weights(spec, p)
    old = (p.get("output_name") or "lora").strip()
    with _lock:   # 查重和加入队列一起做：连点两次「加入队列」也不会撞名
        p["output_name"] = unique_name(draft, old)
        return _add_locked(draft, spec, p, name if name and name != old else None, old, start)


def check_weights(spec, p):
    """「从已有 LoRA 继续训练」选的文件：要存在、是这个底模的 LoRA、是训练引擎能读的格式，否则训练开始后才报错。"""
    w = (p.get("network_weights") or "").strip()
    if not w:
        return
    import safetensors_meta
    if not os.path.isfile(w):
        raise ValueError(f"「从已有 LoRA 继续训练」选的文件不存在：{w}")
    info = safetensors_meta.lora_info(w)
    if info.get("error"):
        raise ValueError(f"「从已有 LoRA 继续训练」选的文件不能用：{info['error']}")
    fam = spec.family or spec.id
    if info["base"] and info["base"] != fam:
        other = models.get(info["base"])
        raise ValueError(f"「从已有 LoRA 继续训练」选的是 {other.label if other else info['base'].lstrip('!')} 的 LoRA，"
                         f"不能接着练 {spec.label}")
    if info["comfy"]:
        raise ValueError("「从已有 LoRA 继续训练」选的是 ComfyUI / diffusers 格式的 LoRA，训练引擎读不了；"
                         "请选训练器原始输出的那个文件（不带 _comfy）")


def _add_locked(draft, spec, p, name, old, start):
    t = {
        "id": time.strftime("%m%d%H%M%S") + "_" + uuid.uuid4().hex[:4],
        "name": name or p.get("output_name") or "lora",
        "renamed_from": old if old != p["output_name"] else "",
        "model_type": spec.id,
        "models": dict(draft.get("models") or {}),
        "params": p,
        "sample": copy.deepcopy(draft.get("sample") or {}),
        "output_dir": _output_dir(draft, p.get("output_name") or "lora"),
        "status": "queued",
        "gpus": settings.gpu_list(),   # 加入队列时用哪几张卡（之后改设置不影响这个任务）
        "created": time.time(),
        "progress": None,
        "message": "",
    }
    _tasks.append(t)
    _save()
    _cond.notify_all()
    if start:
        start_queue()   # _lock 是 RLock，在锁里调没问题
    return t


def remove(tid):
    with _lock:
        t = _find(tid)
        if not t:
            return False
        if t["status"] in ("running", "checking"):
            raise ValueError("正在训练的任务要先停止")
        _tasks.remove(t)
        _save()
    shutil.rmtree(os.path.join(paths.TASKS, tid), ignore_errors=True)
    return True


def move(tid, delta):
    with _lock:
        t = _find(tid)
        if not t:
            return
        i = _tasks.index(t)
        j = max(0, min(len(_tasks) - 1, i + delta))
        _tasks.insert(j, _tasks.pop(i))
        _save()


def requeue(tid, patch_params=None, patch_models=None):
    with _lock:
        t = _find(tid)
        if not t or t["status"] in ("running", "checking"):
            return None
        note = _migrate_note(t)
        if patch_params:
            t["params"].update(patch_params)
        if patch_models:
            t["models"].update(patch_models)
        t.update(status="queued", message=note, error=None, issues=None, progress=None, resume=None, tb_runs=[])
        _save()
        _cond.notify_all()
    return t


def update_task(tid, patch):
    with _lock:
        t = _find(tid)
        if not t or t["status"] in ("running", "checking"):
            return None
        for k in ("name", "params", "models", "sample", "output_dir"):
            if k in patch:
                t[k] = patch[k]
        _save()
        return t


def update_sample(tid, prompts):
    """训练中途改测试提示词：重写任务目录里的提示词文件，训练进程下一次出测试图时读到
    （新写的提示词由 app/vendor/sitecustomize.py 临时加载文本编码器编码）。"""
    import post_preview
    with _lock:
        t = _find(tid)
        if not t:
            raise ValueError("找不到这个任务")
        if not [x for x in prompts if (x.get("prompt") or "").strip()]:
            raise ValueError("至少要有一条提示词")
        prior = t.get("sample") or {}
        config = post_preview.make_config(t, prompts)
        active = t["status"] in ("running", "checking")
        built = t["status"] == "running" or t.get("sample_runtime_ready", False)
        if active and built:
            if config and not t.get("comparison_live"):
                raise ValueError("这个任务未启用按条对照。请在重新开始前启用训练中测试、填好第 1 条提示词；整组加速模式下请先选第 2 条对照底模。")
            if config and t["status"] == "running":
                try:
                    with open(os.path.join(task_dir(t), "commands.txt"), encoding="utf-8", errors="replace") as fh:
                        has_sampling = "--sample_prompts" in fh.read()
                except OSError:
                    has_sampling = False
                if not has_sampling:
                    raise ValueError("这个任务开训时没有测试提示词，请在下次开训前设置")
            # 「每条提示词另选底模（Turbo）」是开训时由启动参数（--turbo_dit）定的，训练中改不了：
            # 开跑时没带 Turbo 权重，中途把某条设成 Turbo 不会生效，直接告诉用户要新排任务。
            rows = [x for x in prompts if (x.get("prompt") or "").strip()]
            wants = [i + 1 for i, x in enumerate(rows) if i > 0 and x.get("model") == "turbo" and not (i == 1 and config)]
            if wants and not (t.get("sample") or {}).get("use_turbo"):
                try:
                    with open(os.path.join(task_dir(t), "commands.txt"), encoding="utf-8", errors="replace") as fh:
                        cmd_txt = fh.read()
                except OSError:
                    cmd_txt = ""
                if "-turbo_dit" not in cmd_txt:
                    raise ValueError("这个任务开训时没有带 Turbo 模型，训练中不能把第 " + "、".join(map(str, wants)) +
                                     " 条改成 Turbo 出图；要按条选 Turbo，请改好后重新加入队列（新任务生效）。")
        sample = dict(prior, prompts=copy.deepcopy(prompts))
        if config:
            sample["use_turbo"] = False
        if active and built:
            spec = models.get(t["model_type"])
            if spec:
                spec.write_sample_prompts(dict(t, sample=sample), task_dir(t))
            if t.get("comparison_live"):
                post_preview.save_config(task_dir(t), config)
        t["sample"] = sample
        _save()
        return t


def clear_samples(t):
    """删掉这个任务保存位置里的测试图（只删训练中测试图格式的文件名，别的文件不动）。返回删掉的张数。"""
    n = 0
    for x in list_samples(t):
        try:
            os.remove(x["file"])
            n += 1
        except OSError:
            pass
    return n


def clear_finished():
    with _lock:
        keep = [t for t in _tasks if t["status"] not in ("done",)]
        _tasks[:] = keep
        _save()


def start_queue():
    with _lock:
        _state["paused"] = False
        if not _state["running"]:
            _state["running"] = True
            threading.Thread(target=_worker, daemon=True).start()
        _cond.notify_all()


def pause_queue():
    """当前任务训完后不再开始下一个。"""
    _state["paused"] = True


def stop_current():
    with _lock:
        _state["stop_req"] = True
        proc = _state.get("proc")
    if proc:
        kill_tree(proc.pid)


# ---------------- 冻结 / 续训 ----------------
def freeze_current():
    """冻结正在训练的任务：训练进程在下一步开始前保存完整训练状态后退出，显存全部释放；队列也停下。
    还没进入训练（体检 / 缓存）时直接停掉，继续时从上次的进度（或从头）开始；已经练完、在做导出这类收尾时让它做完。"""
    with _lock:
        t = _find(_state.get("current") or "")
        if not t or t["status"] not in ("running", "checking"):
            raise ValueError("现在没有正在训练的任务")
        spec = models.get(t["model_type"])
        if not spec or not spec.resume:
            raise ValueError(f"{spec.label if spec else t['model_type']} 暂不支持冻结（训练引擎还不能从中间接着练）")
        _state["freeze_req"] = True
        _state["paused"] = True     # 冻结后不开始下一个任务，把显卡让出来
        training = (t["status"] == "running" and (t.get("progress") or {}).get("step") is not None
                    and _state.get("step_kind") == "train")
        post = _state.get("step_kind") == "post"
        t["message"] = ("正在保存训练进度，这一步跑完就停…" if training else
                        "训练已经练完，收尾做完就停…" if post else "正在停止…")
        proc = _state.get("proc")
    if training:
        open(os.path.join(task_dir(t), "pause.flag"), "w").close()
    elif proc and not post:
        kill_tree(proc.pid)
    return True


def _spe(t):
    """每轮多少步（第一次训练时从进度条记下来）。"""
    p = t.get("progress") or {}
    try:   # 旧任务没记 steps_total / epochs_total 时用最后一次的进度条
        total = int(t.get("steps_total") or p.get("total"))
        ep = int(t.get("epochs_total") or str(p.get("epoch") or "").split("/")[1])
        return total / ep
    except (TypeError, ValueError, IndexError, ZeroDivisionError):
        return 0


def _state_step(d):
    """训练状态文件夹里记的步数，读不出来返回 None。"""
    try:
        with open(os.path.join(d, "train_state.json"), encoding="utf-8") as f:
            return int(json.load(f)["current_step"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def resume_info(t):
    """这个任务能从哪里接着练：冻结保存的状态 > 每轮保存的训练状态 > 每轮保存的 LoRA。都没有返回 None。"""
    spe = _spe(t)
    try:
        total_ep = int(t.get("epochs_total") or str((t.get("progress") or {}).get("epoch") or "").split("/")[1])
    except (ValueError, IndexError):
        total_ep = 0
    if not spe:
        return None
    st = os.path.join(paths.TASKS, t["id"], PAUSE_STATE)
    frozen = None   # 冻结时保存的状态（冻结后续训失败 / 被停止也还能用）
    if os.path.isfile(os.path.join(st, "train_state.json")):
        try:
            with open(os.path.join(st, "train_state.json"), encoding="utf-8") as f:
                step = int(json.load(f)["current_step"])
            frozen = {"mode": "state", "state": st, "base": step, "epoch": int(step // spe), "label": f"从冻结时的第 {step} 步接着练"}
        except (OSError, ValueError, KeyError):
            pass
    if frozen and t.get("status") == "paused":
        return frozen
    name = t["params"].get("output_name") or "lora"
    best = None
    d = t.get("output_dir") or ""
    if os.path.isdir(d):
        for fn in os.listdir(d):
            m = re.fullmatch(re.escape(name) + r"-(\d{6})(-state|\.safetensors)", fn)
            if not m:
                continue
            ep = int(m.group(1))
            if ep >= total_ep:
                continue
            is_state = m.group(2) == "-state"
            if is_state and not os.path.isfile(os.path.join(d, fn, "train_state.json")):
                continue
            key = (ep, is_state)
            if best is None or key > best[0]:
                best = (key, os.path.join(d, fn))
    if not best:
        return frozen
    (ep, is_state), path = best
    base = int(round(ep * spe))
    if is_state and (t["params"].get("steps_mode") or "epochs") != "epochs":
        # 按总步数练：最后一轮练不满，「总步数 ÷ 轮数」比真正的每轮步数小，起点会算少。状态文件里记的步数说得通就用它（引擎也是从那一步接）
        n = _state_step(path)
        if n and base <= n < (ep * spe * total_ep / (total_ep - 1) if total_ep > 1 else base + 1):
            base = n
    if frozen and frozen["base"] >= base:   # 冻结的进度比每轮保存的更新
        return frozen
    if is_state:
        r = {"mode": "state", "state": path, "base": base, "epoch": ep, "label": f"从第 {ep} 轮保存的训练状态接着练"}
        # 续训过的任务，旧版存下的训练状态里步数是从头数的（权重没问题）：按轮数训练时能从文件名算准，明确告诉引擎从哪一步接
        if (t["params"].get("steps_mode") or "epochs") == "epochs" and _state_step(path) != base:
            r["initial_step"] = base
        return r
    return {"mode": "weights", "weights": path, "base": base, "epoch": ep,
            "label": f"从第 {ep} 轮的 LoRA 接着练（没有保存训练状态，优化器会重新开始适应）"}


def resume(tid):
    """一键续训：放到队列最前面并开始。"""
    with _lock:
        t = _find(tid)
        if not t or t["status"] in ("running", "checking"):
            raise ValueError("这个任务正在训练")
        spec = models.get(t["model_type"])
        if not spec or not spec.resume:
            raise ValueError(f"{spec.label if spec else t['model_type']} 暂不支持续训")
        r = resume_info(t)
        if not r:
            raise ValueError("这个任务还没有保存过可以接着练的进度（训练状态或某一轮的 LoRA），只能重新训练")
        t.update(status="queued", message=r["label"], error=None, issues=None, resume=r)
        _tasks.remove(t)
        _tasks.insert(0, t)
        _save()
    start_queue()
    return t


def queue_state():
    return {"running": _state["running"], "paused": _state["paused"], "current": _state["current"]}


def running_pids():
    p = _state.get("proc")
    return [p.pid] if p else []


# ---------------- 执行 ----------------
def _next_task():
    for t in _tasks:
        if t["status"] == "queued":
            return t
    return None


def _worker():
    try:
        while True:
            import jobs
            with _lock:
                t = None if _state["paused"] else _next_task()
            if t and jobs.find_running("env"):   # 训练环境正在安装 / 更新 / 同步：等它做完再开始训练
                t["message"] = "等训练环境同步完成…"
                time.sleep(3)
                continue
            with _lock:
                if _state["paused"]:
                    break
                t = _next_task()
                if not t:
                    break
                _state["current"] = t["id"]
                _state["stop_req"] = False
            _run_task(t)
            with _lock:
                _state["current"] = None
                _state["proc"] = None
        if settings.load().get("shutdown_after_queue") and not _state["paused"] and any(x["status"] == "done" for x in _tasks):
            if not any(x["status"] == "queued" for x in _tasks):
                try:
                    if plat.can_shutdown():
                        plat.shutdown()
                except Exception:
                    pass
    finally:
        _state["running"] = False


def _set(t, **kw):
    with _lock:
        t.update(kw)
        _save()


def _ensure_attn(t, spec, log):
    """「注意力实现」选了 xformers 这类训练环境默认不带的包：开训前先看能不能导入，没有就自动装（xformers），
    装不了的（flash-attn / SageAttention，或者安装失败）拦下来让用户选「重新安装」或改回默认。返回 False 表示已拦下 / 已停止。"""
    import envsetup
    import jobs
    mode = (t.get("params") or {}).get("attn_mode")
    if mode not in envsetup.ATTN_PKGS:
        return True
    name, pip_name, _ = envsetup.ATTN_PKGS[mode]
    _set(t, status="checking", message=f"检查 {name}…")
    err = envsetup.attn_check(mode)
    if not err:
        return True
    log(f"[环境] 注意力实现选了 {name}，但训练环境里用不了（{err}）")
    if pip_name:
        log(f"[环境] 自动安装 {name}…")
        _set(t, message=f"安装 {name}…")
        j = jobs.start("env", f"安装 {name}（注意力实现）", envsetup.install_attn, mode)
        while j.status == "running":
            if _state["stop_req"]:
                j.stop_flag = True
                if j.proc:
                    kill_tree(j.proc.pid)
            time.sleep(0.5)
        for ln in list(j.log):
            log("  " + ln)
        if _state["stop_req"]:
            _set(t, status="stopped", finished=time.time(), message="已手动停止")
            log("===== 已手动停止 =====")
            return False
        if j.status == "done":
            log(f"[环境] {name} 装好了，开始训练")
            return True
        err = j.error or err
    default = diagnose.default_attn(spec)
    fixes = ([diagnose.fix("install_attn", f"重新安装 {name} 后继续", "在训练环境里安装（PyTorch 版本不变），装好后自动继续。", mode=mode)]
             if pip_name else [])
    fixes.append(diagnose.fix("set_params", "改用默认注意力实现后继续", "注意力实现改回 torch SDPA，速度和显存差别不大。",
                              values={"attn_mode": default}))
    issue = {"level": "error", "code": "attn_missing",
             "title": f"{name} " + ("自动安装失败" if pip_name else "没有安装"),
             "reason": (f"安装出错：{err}" if pip_name else
                        f"训练环境里没有 {name}，Windows 上没有官方安装包，没法自动安装。"),
             "fixes": fixes}
    log(f"[检查] {issue['title']}：{issue['reason']}")
    _set(t, status="blocked", issues=[issue], message=issue["title"] + "，需要你确认处理方式")
    return False


def _run_task(t):
    with _lock:
        note = _migrate_note(t)
        if note:
            _save()
    spec = models.get(t["model_type"])
    prepared = None
    try:
        td = task_dir(t)
        logf = open(os.path.join(td, "train.log"), "a", encoding="utf-8")
    except OSError as exc:
        issue = {"level": "error", "code": "task_dir", "title": "无法写入任务日志",
                 "reason": f"请检查 {paths.TASKS} 的写入权限。{exc}", "fixes": []}
        _set(t, status="blocked", issues=[issue], message=issue["title"])
        return

    def log(s):
        logf.write(s.rstrip("\n") + "\n")
        logf.flush()

    if note:
        log(f"[提示] {note}")
    try:
        log(f"===== {time.strftime('%Y-%m-%d %H:%M:%S')} 开始任务：{t['name']}（{spec.label if spec else t['model_type']}）=====")
        import triggers
        trigger_info = triggers.get((t.get("params") or {}).get("dataset_dir")) or {}
        # ---- 体检 ----
        _set(t, status="checking", message="训练前检查…", comparison_live=False, sample_runtime_ready=False, comparison_error="")
        model_result = diagnose.model_checks(t, spec) if spec else ([], {})
        model_issues, conversions = model_result
        issues = (diagnose.preflight(t, model_result)
                  if not spec or not paths.env_python()
                  or (settings.load().get("auto_check_before_train", True) and not t.get("skip_check"))
                  else model_issues)
        ignored = set(t.get("ignored_issues") or [])
        mandatory_codes = {i["code"] for i in model_issues if i["level"] == "error"}
        issues = [i for i in issues if i["code"] in mandatory_codes or i["code"] not in ignored]
        blocking = [i for i in issues if i["level"] == "error"]
        for issue in issues:
            log(f"[检查] {issue['title']}：{issue['reason']}")
        if blocking:
            _set(t, status="blocked", issues=blocking, message=blocking[0]["title"] + "，需要你确认处理方式")
            return
        if not _ensure_attn(t, spec, log):
            return
        os.makedirs(t["output_dir"], exist_ok=True)
        gpus = t.get("gpus") or settings.gpu_list()
        tb = dict(t, params=dict(t["params"], _num_gpus=len(gpus)), models=dict(t.get("models") or {}))
        worker = os.path.join(paths.APP, "workers", "prepare_model.py")
        if conversions:
            needed = sum(size for _, size in conversions.values())
            if shutil.disk_usage(td).free < needed + 512 * 1024 ** 2:
                raise ParamError(f"训练任务所在磁盘需要约 {needed / 1e9:.2f} GB 临时空间来还原 FP8，请清理空间或选用兼容权重。")
            prepared = os.path.join(td, "fp8-" + uuid.uuid4().hex)
            for slot, (source, _) in conversions.items():
                folder = os.path.join(prepared, slot)
                os.makedirs(folder)
                target = os.path.join(folder, os.path.basename(source))
                label = f"还原 FP8 权重 · {os.path.basename(source)}"
                _set(t, message=label)
                rc, tail = _run_step(t, {"name": label, "kind": "compat", "cwd": paths.APP,
                                       "cmd": [worker, "convert", source, target]}, log)
                if _state["stop_req"]:
                    _set(t, status="stopped", finished=time.time(), message="已手动停止")
                    return
                if _state["freeze_req"] and _freeze_done(t, td, None, 0, "", log):
                    return
                if rc:
                    raise ParamError(tail.strip().splitlines()[-1] if tail.strip() else f"{label}失败")
                tb["models"][slot] = target
        import post_preview
        with _lock:
            sample = t.get("sample") or {}
            tb["sample"] = sample
            comparison_file = None
            if sample.get("enabled") and t["model_type"] in post_preview.KINDS:
                prompts = sample.get("prompts") or []
                try:
                    config = post_preview.make_config(t, prompts)
                except ValueError as exc:
                    raise ParamError(str(exc)) from exc
                if config or post_preview.live_ready(t, prompts):
                    comparison_file = post_preview.save_config(td, config)
                if config:
                    if sample.get("use_turbo"):
                        t["sample"] = tb["sample"] = dict(sample, use_turbo=False)
                    tb["models"]["sample_dit"] = ""
            steps = spec.build_steps(tb, td)
            _set(t, comparison_live=bool(comparison_file), sample_runtime_ready=True)
        if comparison_file:
            for step in steps:
                if step["kind"] == "train":
                    step["env"] = dict(step.get("env") or {}, LORA_SAMPLE_COMPARISON=comparison_file)
        prep = prep_step(t["params"])
        if prep:
            steps.insert(0, prep)
        train_step = next((step for step in steps if step["kind"] == "train"), None)
        if train_step:
            fp8 = any("fp8" in arg for arg in train_step["cmd"] if arg.startswith("--"))
            fp8 = fp8 or bool((train_step.get("env") or {}).get("LORA_DS_FP8"))
            steps.insert(0, {"name": "验证显卡与训练精度", "kind": "probe", "cwd": paths.APP,
                             "python": train_step.get("python"), "cmd": [worker, "probe",
                             t["params"].get("mixed_precision") or "bf16", str(int(fp8))]})
        if len(gpus) > 1:
            log(f"[提示] 多卡训练：使用显卡 {', '.join(gpus)}，共 {len(gpus)} 个进程；每张卡各跑「单批数量」张图。")
        with open(os.path.join(td, "commands.txt"), "w", encoding="utf-8") as f:
            for s in steps:
                f.write(s["name"] + ":\n" + plat.quote_cmd([s.get("python") or paths.env_python() or "python"] + s["cmd"]) + "\n\n")
        r = t.get("resume")
        lr_file = os.path.join(td, "actual_lr.tsv")
        if r:   # 续训：训练命令加上续训参数，曲线保留已经练过的部分
            for s in steps:
                if s["kind"] == "train":   # 开练前的对照图第一次已经出过了，续训不再重复出
                    s["cmd"] = [x for x in s["cmd"] if x != "--sample_at_first"] + spec.resume_args(r)
            base = int(r["base"])
            spe = _spe(t)
            ga = max(1, int(t["params"].get("grad_accum") or 1))
            r["step_fix"] = r["mode"] == "state" and any(   # 引擎的步数能改对（训练进程里打补丁），就不用再补差值
                s["kind"] == "train" and sd_resume_fix.can_fix(os.path.join(s["cwd"], "train_network.py")) for s in steps)
            if r["step_fix"]:
                r["tb_offset"] = 0
            elif r["mode"] == "state" and spe:   # 没改的 sd-scripts 续训时内部步数只从「这一轮里第几步」算起，记下差值好把曲线接上
                e = (base * ga) // spe
                r["tb_offset"] = int(round(base - (base * ga - e * spe * ga)))
            else:
                r["tb_offset"] = base
            t["tb_runs"] = (t.get("tb_runs") or []) + [[time.time(), r["tb_offset"]]]
            try:
                with open(lr_file, encoding="utf-8") as f:
                    keep = [ln for ln in f if int(ln.split("\t")[0]) <= base]
                with open(lr_file, "w", encoding="utf-8") as f:
                    f.writelines(keep)
            except (OSError, ValueError):
                pass
            hist = [x for x in ((t.get("progress") or {}).get("loss_hist") or []) if x[0] <= base]
            log(f"[续训] {r['label']}")
        else:
            t["tb_runs"] = []
            try:   # 每次重新开始训练都清空上次记录的实际学习率
                os.remove(lr_file)
            except OSError:
                pass
            hist = []
            if (t.get("sample") or {}).get("enabled") and t["sample"].get("clear_old"):
                n = clear_samples(t)
                if n:
                    log(f"[提示] 已清空上次的 {n} 张测试图")
        try:
            os.remove(os.path.join(td, "pause.flag"))
        except OSError:
            pass
        _set(t, status="running", started=time.time(), finished=None, error=None, issues=None,
             step_names=[s["name"] for s in steps], step_index=0, message="", progress={"loss_hist": hist})
        for i, s in enumerate(steps):
            if _state["freeze_req"] and s["kind"] != "post" and _freeze_done(t, td, None, 0, "", log):   # 体检 / 上一步时就点了冻结
                return
            for n in s.get("notes") or []:
                log("[提示] " + n)
            _set(t, step_index=i, message=s["name"] + "…")
            rc, tail = _run_step(t, s, log)
            froze = _state["freeze_req"]
            if froze and _freeze_done(t, td, s, rc, tail, log):
                return
            if _state["stop_req"]:
                _set(t, status="stopped", finished=time.time(), message="已手动停止")
                log("===== 已手动停止 =====")
                return
            if rc != 0 and s["kind"] == "prep":   # 预处理出问题不挡训练
                log("[提示] 图片预处理没有完成，跳过，继续训练")
                continue
            if rc != 0:
                if s["kind"] == "probe":
                    raise ParamError(tail.strip().splitlines()[-1] if tail.strip() else "显卡或训练精度检查失败")
                d = diagnose.diagnose(tail, t)
                if froze:   # 冻结时训练进程没存下进度就报错退出了（上次冻结 / 每轮保存的进度还在，能接着练）
                    d = dict(d, title="冻结失败：" + d["title"])
                log(f"===== 失败：{d['title']} =====")
                _set(t, status="failed", finished=time.time(), error=d, message=d["title"])
                return
        outputs = list_outputs(t)
        tag_failures = 0
        if trigger_info.get("main") and trigger_info.get("prompt"):
            from lora_tags import apply_to_file
            count = 0
            for output in outputs:
                try:
                    count += apply_to_file(output["path"], trigger_info)
                    output["size"] = os.path.getsize(output["path"])
                except (OSError, ValueError) as exc:
                    tag_failures += 1
                    log(f"[提示] {output['name']} 的推荐标签写入失败：{exc}")
            if count:
                log(f"[标签] 已把「用 LoRA 时写」的选中词写入 {count} 个权重文件")
        message = "训练完成" if not tag_failures else f"训练完成，{tag_failures} 个文件的推荐标签写入失败"
        _set(t, status="done", finished=time.time(), message=message, outputs=outputs, resume=None)
        for x in ("", ".saving", ".old"):
            shutil.rmtree(os.path.join(td, PAUSE_STATE + x), ignore_errors=True)
        log(f"===== {time.strftime('%H:%M:%S')} 训练完成 =====")
    except ParamError as e:   # 底模规格开训前检查出的参数问题（不是程序出错）
        log(f"===== 参数需要调整：{e} =====")
        _set(t, status="failed", finished=time.time(), message=str(e),
             error={"code": "params", "title": "参数需要调整", "reason": str(e), "detail": "", "fixes": []})
    except Exception as e:
        log(traceback.format_exc())
        _set(t, status="failed", finished=time.time(), message=str(e),
             error={"code": "internal", "title": "训练器内部错误", "reason": str(e), "detail": traceback.format_exc(), "fixes": []})
    finally:
        if prepared:
            try:
                shutil.rmtree(prepared)
            except OSError as exc:
                log(f"[提示] 无法清理本次的临时 BF16 权重：{prepared}（{exc}）")
        logf.close()


def prep_step(p):
    """训练前自动把透明底图片改成白底（用透明通道当 loss 遮罩时不改）。"""
    if p.get("alpha_mask"):
        return None
    dirs = [d for d in (p.get("dataset_dir"), p.get("reg_data_dir")) if d and os.path.isdir(d)]
    if not dirs:
        return None
    return {"name": "检查透明底图片", "kind": "prep", "cwd": paths.APP,
            "cmd": prep_cmd(dirs)}


def prep_cmd(dirs):
    cmd = [os.path.join(paths.APP, "workers", "prep_images.py")]
    for d in dirs:
        cmd += ["--dir", d]
    return cmd + ["--backup", os.path.join(paths.DATA, "透明底原图备份"), "--cache", os.path.join(paths.DATA, "alpha_checked.json")]


def _reap_children(pid, proc, wait=20):
    """训练进程冻结退出后，结束它留下的 multiprocessing 子进程（命令行里带 parent_pid=训练进程）。"""
    time.sleep(wait)
    if proc.stdout.closed:
        return
    try:
        for x in plat.pids_with(f"parent_pid={pid},"):
            kill_tree(int(x))
    except Exception:
        pass


def _freeze_done(t, td, s, rc, tail, log):
    """点了冻结之后这一步结束了。训练进程存好进度退出 / 还没开始训练就被结束：标成已冻结，返回 True。
    其余情况返回 False，照实按停止 / 失败 / 完成处理，上次冻结存下的进度不动（失败 / 停止后还能从那里接着练）：
    让训练进程存进度、它却没存就退出了（存的时候报错，或者中途又点了停止），
    或者训练已经练完了（最后一步之后不会再检查冻结；导出这类收尾步骤也照常做完）。"""
    _state["freeze_req"] = False
    flag = os.path.join(td, "pause.flag")
    asked = os.path.exists(flag)   # 点冻结时正在训练：让训练进程在下一步之前自己存进度
    saved = asked and "LORA_PAUSED" in tail
    try:
        os.remove(flag)
    except OSError:
        pass
    if not saved and (asked or (s and s["kind"] == "post")):
        if rc == 0:
            log("[提示] 点冻结时训练已经练完了，按正常结束处理")
        elif not _state["stop_req"]:
            log("[提示] 冻结没有成功：训练进程没存下进度就退出了")
        return False
    if saved:
        info = resume_info(dict(t, status="paused"))
        msg = f"已冻结在第 {info['base']} 步，显存已释放；点「继续」接着练" if info else "已冻结；点「继续」接着练"
    elif t.get("resume"):
        msg = "已冻结（这次还没开始训练），继续时从上次的进度接着练"
    else:
        msg = "已冻结（还没开始训练），继续时从上次保存的进度接着练，没有进度就从头开始"
    _set(t, status="paused", finished=time.time(), message=msg)
    log(f"===== {msg} =====")
    return True


def _run_step(t, s, log):
    py = s.get("python") or paths.env_python()   # 步骤可以指定自己的解释器
    if not py:
        raise RuntimeError("训练环境还没安装")
    gpus = t.get("gpus") or settings.gpu_list()
    p = t.get("params") or {}
    if s["kind"] == "train" and len(gpus) > 1:
        # 多卡：用 accelerate 启动多个进程，每张卡一个（Windows 用 gloo 通信，Linux 用 nccl，引擎内部自动选择）
        cmd = [py, os.path.join(paths.APP, "workers", "ddp_launch.py"), "--num_processes", str(len(gpus)), "--num_machines", "1",
               "--multi_gpu", "--mixed_precision", p.get("mixed_precision") or "bf16",
               "--main_process_port", str(int(p.get("main_process_port") or 29500)),
               "--num_cpu_threads_per_process", str(int(p.get("num_cpu_threads_per_process") or 1)),
               "--dynamo_backend", "no"] + s["cmd"]
        env = settings.child_env({"CUDA_VISIBLE_DEVICES": ",".join(gpus), "LORA_DDP_NO_LIBUV": "1", "USE_LIBUV": "0"})
    else:
        # 单卡训练、缓存、导出：只用第一张卡
        cmd = [py] + s["cmd"]
        env = settings.child_env({"CUDA_VISIBLE_DEVICES": ",".join(gpus) if s["kind"] == "probe" else gpus[0]})
    env.update(s.get("env") or {})   # 步骤自带的环境变量（例如 Krea 2 文本编码器分层卸载 LORA_TE_OFFLOAD）
    if s["kind"] == "train":   # 自适应优化器（Automagic / EmoSens）把每步实际学习率写到这里，训练页画图用
        env["LORA_ACTUAL_LR_FILE"] = os.path.join(task_dir(t), "actual_lr.tsv")
        spec = models.get(t["model_type"])
        if spec and spec.resume:   # 冻结：见 app/vendor/sitecustomize.py
            env["LORA_PAUSE_FILE"] = os.path.join(task_dir(t), "pause.flag")
            env["LORA_PAUSE_STATE"] = os.path.join(task_dir(t), PAUSE_STATE)
        r = t.get("resume")
        if r:
            env["LORA_STEP_OFFSET"] = str(r.get("tb_offset") or 0)
            env["LORA_ACTUAL_LR_BASE"] = str(r.get("base") or 0)
            if r.get("step_fix"):   # 见 app/vendor/sd_resume_fix.py
                env["LORA_RESUME_STEP_FIX"] = "1"
    with _lock:
        _state["step_kind"] = s["kind"]
    if s["kind"] == "train":
        log(gpu.describe(env["CUDA_VISIBLE_DEVICES"].split(",")))
    log("$ " + plat.quote_cmd(cmd))
    proc = subprocess.Popen(cmd, cwd=s["cwd"], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            stdin=subprocess.DEVNULL, **plat.popen_kwargs())
    with _lock:
        _state["proc"] = proc
    tail = []
    buf = b""
    last_prog_log = 0
    loss_hist = (t.get("progress") or {}).get("loss_hist") or []

    def handle(line):
        nonlocal last_prog_log
        if line.startswith("[lora] 第 2 条对照图失败，训练继续："):
            _set(t, comparison_error=line.split("：", 1)[-1])
        elif line.startswith("[lora] 第 2 条对照图已保存") and t.get("comparison_error"):
            _set(t, comparison_error="")
        # MOSS 专用引擎每轮的预览图存在任务目录里：出一张就复制到输出目录的 sample/，「训练中测试」页马上能看到
        if s.get("preview_name") and line.startswith("Saved preview "):
            src = line[len("Saved preview "):].strip()
            m = re.search(r"epoch-(\d+)\.png$", src)
            if m and os.path.isfile(src):
                try:
                    d = os.path.join(t.get("output_dir") or paths.OUTPUT, "sample")
                    os.makedirs(d, exist_ok=True)
                    shutil.copy2(src, os.path.join(d, f"{s['preview_name']}_e{int(m.group(1)):06d}_01_{time.strftime('%Y%m%d%H%M%S')}.png"))
                except OSError:
                    pass
        # MOSS 专用引擎（moss_trainer）每步打一行 JSON：{"step":..,"loss":..,"max_epochs":..,"batches_per_epoch":..}
        if s["kind"] == "train" and line.startswith("{") and '"step"' in line:
            try:
                d = json.loads(line)
            except ValueError:
                d = None
            if d and "loss" in d and "step" in d:
                step = int(d["step"])
                acc = max(1, int((t.get("params") or {}).get("grad_accum") or 1))
                batches = max(1, int(d.get("batches_per_epoch") or 1))
                total = int(d.get("max_epochs") or 0) * max(1, math.ceil(batches / acc))
                if total:
                    t["steps_total"] = total
                prog = dict(t.get("progress") or {})
                el = float(d.get("elapsed_seconds") or 0)
                left = int(el / step * (total - step)) if step and total > step else 0
                prog.update(step=step, total=total or t.get("steps_total") or 0,
                            elapsed=f"{el:.0f}s", eta=f"{left // 3600}:{left % 3600 // 60:02d}:{left % 60:02d}" if left else "",
                            loss=float(d["loss"]), grad_norm=d.get("grad_norm"), lr=d.get("lr"))
                if not loss_hist or loss_hist[-1][0] != step:
                    loss_hist.append([step, float(d["loss"])])
                    if len(loss_hist) > 2000:
                        del loss_hist[::2]
                prog["loss_hist"] = loss_hist
                if d.get("max_epochs"):
                    prog["epoch"] = f"{d.get('epoch')}/{d.get('max_epochs')}"
                prog["vram_gb"] = d.get("peak_reserved_gib")
                with _lock:
                    t["progress"] = prog
                if time.time() - last_prog_log >= 2:
                    last_prog_log = time.time()
                    log(f"step {step}/{total} · loss {d['loss']:.4f} · epoch {prog.get('epoch', '')} · "
                        f"{d.get('elapsed_seconds', 0)}s")
                return
        m = RE_STEPS.search(line)
        if m and s["kind"] == "train":
            step, total = int(m.group(2)), int(m.group(3))
            r = t.get("resume")
            if r:   # 续训：进度条只数这次练的步数，加上之前练过的
                step, total = step + int(r["base"]), int(t.get("steps_total") or total)
            elif t.get("steps_total") != total:
                t["steps_total"] = total
            lm = RE_LOSS.search(line)
            loss = lm.group(1) if lm else None
            prog = dict(t.get("progress") or {})
            eta = m.group(5)
            run_steps = int(m.group(2))
            if r and run_steps > 0:   # 续训：引擎的剩余时间是按「这次的步数 / 全部步数」算的，偏大很多；按这次每步的耗时重算
                el = _hms(m.group(4))
                if el is not None:
                    left = int(el / run_steps * max(0, total - step))
                    eta = f"{left // 3600}:{left % 3600 // 60:02d}:{left % 60:02d}" if left >= 3600 else f"{left // 60:02d}:{left % 60:02d}"
            prog.update(step=step, total=total, elapsed=m.group(4), eta=eta)
            if loss and loss != "nan":
                prog["loss"] = float(loss)
                if not loss_hist or loss_hist[-1][0] != step:
                    loss_hist.append([step, float(loss)])
                    if len(loss_hist) > 2000:
                        del loss_hist[::2]
            prog["loss_hist"] = loss_hist
            em = RE_EPOCH.search(line)
            if em:
                prog["epoch"] = f"{em.group(1)}/{em.group(2)}"
            with _lock:
                t["progress"] = prog
            # 进度行很多，日志里每 2 秒记一次
            if time.time() - last_prog_log < 2:
                return
            last_prog_log = time.time()
        elif s["kind"] == "train" and RE_SAMPLING.search(line):
            ms = RE_SAMPLING.search(line)
            with _lock:
                t["message"] = f"出测试图中（{ms.group(1)}/{ms.group(2)} 步）"
            if time.time() - last_prog_log < 2:
                return
            last_prog_log = time.time()
        elif s["kind"] == "cache":
            m2 = RE_CACHE.search(line)
            if m2:
                with _lock:
                    t["progress"] = dict(t.get("progress") or {}, cache=f"{s['name']} {m2.group(2)}/{m2.group(3)}")
        if line.startswith("LORA_PAUSED"):   # 冻结：兜底清理没退出的数据加载子进程，免得一直等输出管道关闭
            pm = re.search(r"pid=(\d+)", line)
            if pm:
                threading.Thread(target=_reap_children, args=(int(pm.group(1)), proc), daemon=True).start()
        if "READY TO STOP" in line:   # EmoSens 判断 loss 已经收敛时打印的提示
            with _lock:
                pr = dict(t.get("progress") or {})
                pr["ready_stop"] = int(pr.get("ready_stop") or 0) + 1
                pr["ready_stop_step"] = pr.get("step")
                t["progress"] = pr
        em = RE_EPOCH.search(line)
        if em:
            with _lock:
                t["progress"] = dict(t.get("progress") or {}, epoch=f"{em.group(1)}/{em.group(2)}")
                if s["kind"] == "train":
                    t["epochs_total"] = int(em.group(2))
        log(line)
        tail.append(line)
        if len(tail) > 400:
            del tail[:100]

    while True:
        chunk = proc.stdout.read1(4096)
        if not chunk:
            break
        buf += chunk
        while True:
            j = min([x for x in (buf.find(b"\n"), buf.find(b"\r")) if x >= 0], default=-1)
            if j < 0:
                break
            line, buf = buf[:j], buf[j + 1:]
            line = ANSI.sub("", decode_line(line)).rstrip()
            if line.strip():
                handle(line)
    if buf.strip():
        handle(decode_line(buf))
    rc = proc.wait()
    with _lock:
        _state["proc"] = None
        _save()
    return rc, "\n".join(tail)


def _task_window(t):
    """这个任务的文件是在什么时间段里写出来的（加入队列 → 训练结束）。同一个文件夹里别的任务 / 上次训练留下的文件不算它的。"""
    start = float(t.get("created") or 0) - 60
    end = t.get("finished") if t.get("status") in ("done", "failed", "stopped", "paused") and t.get("finished") else None
    return start, (float(end) + 300) if end else time.time() + 3600


def list_outputs(t):
    d = t.get("output_dir")
    name = (t.get("params") or {}).get("output_name") or "lora"
    lo, hi = _task_window(t)
    res = []
    if d and os.path.isdir(d):
        for fn in sorted(os.listdir(d)):
            if fn.endswith(".safetensors") and fn.startswith(name) and lo <= os.path.getmtime(os.path.join(d, fn)) <= hi:
                p = os.path.join(d, fn)
                res.append({"name": fn, "path": p, "size": os.path.getsize(p), "mtime": os.path.getmtime(p)})
    return res


def list_samples(t):
    """训练中测试图：output_dir/sample/{name}_{000500|e000002}_{序号}_{时间}_{种子}.png"""
    d = os.path.join(t.get("output_dir") or "", "sample")
    name = (t.get("params") or {}).get("output_name") or "lora"
    lo, hi = _task_window(t)
    res = []
    if os.path.isdir(d):
        for fn in os.listdir(d):
            if not fn.lower().endswith((".png", ".jpg", ".webp", ".mp4")) or not fn.startswith(name + "_"):   # H3 视频测试出 mp4
                continue
            m = re.match(r"_(e?)(\d{6})_(\d{2})_(\d{14})(?:_(\d+))?", fn[len(name):])     # 从头对：cat 的图不能算上 cat_v2 的
            if not m:
                continue
            # 不在这个任务训练期间的是同名的别的任务 / 上次训练留下的。文件修改时间、文件名里的出图时间有一个对得上就算：
            # 文件名里是引擎进程的本地时间，训练器开着时系统时区变过的话（Windows 程序只在启动时读一次时区），
            # 两边差好几个小时，只看它会把整组图都当成别人的；修改时间不受时区影响，但复制 / 还原过的文件可能会变
            fp = os.path.join(d, fn)
            try:
                mine = lo <= os.path.getmtime(fp) <= hi
            except OSError:
                continue
            try:
                made = time.mktime(time.strptime(m.group(4), "%Y%m%d%H%M%S"))
                # 差一天以上就不是时区的事了：以前的图刚被复制 / 还原回来，修改时间才变新的（清空测试图时会连它一起删）
                mine = made >= lo - 26 * 3600 if mine else lo <= made <= hi
            except (ValueError, OverflowError):
                mine = True
            if not mine:
                continue
            res.append({"file": fp, "name": fn, "epoch": bool(m.group(1)), "num": int(m.group(2)),
                        "prompt": int(m.group(3)), "time": m.group(4), "seed": m.group(5)})
    res.sort(key=lambda x: (x["time"], x["prompt"]))
    return res


def why_no_samples(t):
    """练完了却没有测试图：从任务记录、训练命令、日志和保存位置里找原因，返回一句给用户看的话（找不到返回通用说明）。"""
    def read(p):
        try:
            with open(p, encoding="utf-8", errors="replace") as f:
                return f.read()
        except OSError:
            return ""

    if t.get("status") in ("queued", "checking", "running", "blocked"):
        return ""
    if not [x for x in (t.get("sample") or {}).get("prompts") or [] if (x.get("prompt") or "").strip()]:
        return "这个任务加入队列时测试提示词是空的，所以没有出图。填好提示词后，下一个加入队列的任务会出。"
    out = t.get("output_dir") or ""
    if not os.path.isdir(out):
        return f"保存位置不在了（被移动、改名或删除）：{out}"
    logtxt = read(log_path(t))
    logtxt = logtxt[max(0, logtxt.rfind(" 开始任务：")):]   # 同一个任务重新练过时只看最后一次
    drawn = re.search(r"generating\s+sample", logtxt, re.I)   # 引擎按窗口宽度折行，中间可能不止一个空格
    skipped = re.search(r"新测试提示词编码失败[^\n]*", logtxt)
    if skipped or re.search(r"Cannot\s+encode\s+prompt", logtxt):
        return "训练时测试提示词没能编码，测试图被跳过了。" + (f"日志：{skipped.group(0)}" if skipped else "")
    if drawn:
        name = (t.get("params") or {}).get("output_name") or "lora"
        d = os.path.join(out, "sample")
        same = [f for f in (os.listdir(d) if os.path.isdir(d) else []) if f.startswith(name + "_")]
        if same:
            return f"{d} 里有 {len(same)} 张同名测试图，但出图时间不在这次训练期间，没有算作这个任务的。点「打开文件夹」可以直接看。"
        return f"日志里有出图记录，但 {d} 里已经没有图了，可能被清空、移动或删除。"
    cmd = read(os.path.join(task_dir(t), "commands.txt"))
    if cmd and "--sample_prompts" not in cmd and t.get("model_type") != "moss_native":
        return "这次训练的命令里没有出测试图的参数：这个底模的训练引擎不支持训练中出图，或者加入队列后关掉了测试出图。"
    m = re.search(r"--sample_every_n_(epochs|steps) (\d+)", cmd)
    if m:
        prog = t.get("progress") or {}
        try:
            total = int(t.get("epochs_total") or 0) if m.group(1) == "epochs" else int(t.get("steps_total") or prog.get("total") or 0)
        except (TypeError, ValueError):
            total = 0
        unit = "轮" if m.group(1) == "epochs" else "步"
        if total and int(m.group(2)) > total:
            return f"出图间隔是每 {m.group(2)} {unit}，这次一共只练了 {total} {unit}，没到第一个出图点就结束了。把间隔改小再练。"
    elif cmd and "--sample_at_first" not in cmd:
        return "没有设置出图间隔（每几步、每几轮都是 0），所以没有出图。"
    return "日志里没有出图记录，也没找到明确原因。可以把这个任务的训练日志发给作者看：" + log_path(t)
