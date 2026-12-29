# -*- coding: utf-8 -*-
"""底模类型的统一接口。

以后要支持新的底模（SDXL、Flux、Qwen-Image、Z-Image……）只需要在 app/models/ 下
新建一个文件，写一个继承 ModelSpec 的类并调用 register()，前端会自动出现：
  - 「模型设置」页的底模卡片和各个模型槽位（按 slots 生成，自动搜索按 kinds 过滤）
  - 「高级参数」页的表单（按 params() 生成）
  - 显存预设按钮（vram_presets()）
  - 「训练中测试」的默认出图参数（sample_defaults）
训练命令由 build_steps() 生成，引擎（sd-scripts / musubi-tuner / 以后别的）由 engine 字段区分。
"""
import math
import os
import re
import time
from uuid import uuid4

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
VIDEO_EXTS = (".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v", ".flv", ".wmv", ".mpg", ".mpeg")
AUDIO_EXTS = (".wav", ".flac", ".mp3", ".m4a", ".aac", ".ogg", ".opus")


def media_exts(media="image"):
    """训练集里算作训练样本的文件：image 只算图片，video 只算视频，both 两种都算。"""
    return {"image": IMAGE_EXTS, "video": VIDEO_EXTS, "both": IMAGE_EXTS + VIDEO_EXTS}.get(media or "image", IMAGE_EXTS)


def F(key, label, type="text", default=None, section="adv", group="", **kw):
    """表单字段描述（前端 params.js 按它渲染）。

    type: int / float / text / bool / select / dir / file / textarea
    section: top（最上面）/ basic（基础）/ lr（学习率）/ adv（其他高级设置）
    group:  adv 里的小标题
    show_if: {"key": value 或 [values]} 满足才显示
    """
    d = {"key": key, "label": label, "type": type, "default": default, "section": section, "group": group}
    d.update(kw)
    return d


def write_atomic(path, text):
    """先写临时文件再替换：训练中途改测试提示词时，训练进程随时可能在读这个文件，不能让它读到写了一半的内容。"""
    tmp = os.fspath(path) + f".{uuid4().hex}.tmp"
    try:
        with open(tmp, "x", encoding="utf-8") as f:
            f.write(text)
        for attempt in range(6):
            try:
                os.replace(tmp, path)
                break
            except PermissionError:
                if os.name != "nt" or attempt == 5:
                    raise
                time.sleep(0.02 * (attempt + 1))
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return path


class ParamError(ValueError):
    """开训前检查出的参数问题（build_steps 里抛），任务失败时按「参数需要调整」显示，不当成程序出错。"""


class Slot:
    """一个模型槽位，例如主模型 / 文本编码器 / VAE。"""

    def __init__(self, key, label, kinds, required=True, help="", downloads=None, allow_quant=False, cli=None):
        self.key = key
        self.label = label
        self.kinds = kinds              # 接受哪些分类（safetensors_meta.classify 的 kind）
        self.required = required
        self.help = help
        self.downloads = downloads or []  # [{label, repo, file, size_gb}] 找不到时可以一键下载
        self.allow_quant = allow_quant
        self.cli = cli

    def to_dict(self):
        return {"key": self.key, "label": self.label, "kinds": self.kinds, "required": self.required,
                "help": self.help, "downloads": self.downloads, "allow_quant": self.allow_quant}


class ModelSpec:
    id = ""
    label = ""
    subtitle = ""
    engine = ""            # sd-scripts / musubi-tuner
    caption_style = "tags"  # tags / natural / mixed —— 反推页的默认推荐
    slots = []
    sample_defaults = {}
    # 「测试出图」每条提示词可以另选的底模（第 1 条固定训练底模）。默认空 = 界面不显示这一列选择框。
    # 每项：{"value": 存进提示词的 model 值, "label": 界面文字, "tag": 表格里用的短名, "slot": 取「模型设置」里哪个槽位的文件,
    #        "steps"/"cfg": 切到它时这一条自动填的出图参数（可选）}。各底模在自己的 ModelSpec 里声明，界面和后端按它通用处理。
    sample_model_choices = []
    resume = False          # 支持冻结 / 续训（训练引擎能从保存的训练状态或某一轮的 LoRA 接着练）
    family = ""             # 同一个底模的不同训练引擎填同一个值：界面上合成一张卡片，卡片下面切换引擎
    engine_label = ""       # 切换引擎时显示的名字
    engine_note = ""
    linux_only = False      # 训练引擎只能在 Linux 上跑：Windows 下界面不列出
    switch_label = "训练引擎"  # 同 family 多个规格时切换栏的标题（H3 用来切「视频 / 图像」，叫「训练类型」）
    media = "image"         # 训练集里的样本：image 图片 / video 视频 / both 两种都行
    # 模型设置页左边的分类（可以属于几类）：anime 二次元 / general 通用写实 / edit 图像编辑 / video 视频
    category = ("general",)
    control = ""            # 需要「原图」配对文件夹：""（不需要）/ "edit"（编辑模型：原图 → 目标图）
    # 主模型下拉框的分组：[variant 值, 组名, 选中这一组的模型时显示的提示]
    variant_groups = [
        ["official", "官方底模（推荐，练出来的 LoRA 在各个微调版上都通用）", ""],
        ["finetune", "微调 / 合并版", "用微调版训练：LoRA 在这个微调版上效果最好，换到官方底模或别的微调版上可能会变样；想通用就选官方底模。"],
        ["turbo", "Turbo / 加速蒸馏版（不建议拿来训练）", "⚠ 这是 Turbo / 加速蒸馏版，拿它训练 LoRA 效果通常不好，建议换成官方底模。"],
    ]

    # ---------- 自动选择 ----------
    def accept(self, slot, item):
        """这个文件能不能放进这个槽位（自选项只保留能用的文件）。默认：不接受量化模型。"""
        return item["kind"] in slot.kinds and (slot.allow_quant or not item.get("quant"))

    def selection_status(self, slot, item):
        """底模自由选择：原有 accept 只用于推荐；其他精度和版本交给引擎尝试。"""
        if item.get("error") or item.get("kind") == "broken":
            return "blocked"
        if self.accept(slot, item):
            return "recommended"
        if item.get("kind") in slot.kinds:
            return "experimental"
        # 结构还没录入识别器的主模型可以手选。能明确认出选错组件时给出错误。
        if slot.key in ("dit", "dit_ref", "sample_dit", "turbo") and "lora" not in slot.kinds:
            if item.get("kind") == "unknown":
                return "manual"
        return "blocked"

    def score(self, slot_key, item):
        """候选文件打分，越高越优先。子类按「优先 base 模型」等规则覆盖。"""
        s = 0
        if item.get("quant"):
            s -= 50
        return s

    def variant(self, slot_key, item):
        """主模型下拉框分组用：official 官方底模 / finetune 微调·合并版 / turbo 加速·蒸馏版；其它槽位返回 ""。"""
        if slot_key != "dit":
            return ""
        n = item["name"].lower()
        if re.search(r"turbo|lightning|distill|dmd|lcm|hyper|[-_]\d+steps?\b", n):
            return "turbo"
        return "official" if self.is_official(n) else "finetune"

    def is_official(self, name):
        return False

    def sample_defaults_for(self, models):
        """测试出图的默认提示词（标准正向 + 标准负向）。同一底模不同系列写法不同时（SDXL 的 Illustrious / NoobAI / Pony）按选的主模型返回。"""
        return dict(self.sample_defaults)

    def base_label(self, task):
        """送到 WWY 启动器时的底模分类名（启动器按它分文件夹）。"""
        return self.label

    # ---------- 参数 ----------
    def params(self):
        return []

    def vram_presets(self):
        """[{id, label, min_gb, values:{...}, note}]，按显存从小到大。"""
        return []

    def recommend_preset(self, vram_gb, gpu=None):
        best = None
        for p in self.vram_presets():
            if vram_gb + 0.5 >= p["min_gb"]:
                best = p
        return best or (self.vram_presets() or [None])[0]

    def defaults(self):
        return {f["key"]: f["default"] for f in self.params() if f.get("default") is not None}

    # ---------- 命令 ----------
    def build_steps(self, task, task_dir):
        """返回 [{name, cmd, cwd}]。"""
        raise NotImplementedError

    def resume_args(self, r):
        """续训时追加到训练命令的参数。r = {"mode": "state", "state": 状态文件夹} 或 {"mode": "weights", "weights": LoRA 文件, "epoch": 已练完的轮数}"""
        return []

    def write_sample_prompts(self, task, task_dir):
        """把任务的测试提示词写进任务目录，返回文件路径（没开测试出图返回 None）。训练中途改提示词时也调它重写。"""
        return None

    def sample_line(self, p):
        """把一条测试提示词转成引擎认识的一行（kohya 系格式）。"""
        line = (p.get("prompt") or "").replace("\n", " ").strip()
        if p.get("negative"):
            line += f" --n {p['negative'].strip()}"
        for k, flag in (("width", "w"), ("height", "h"), ("steps", "s"), ("cfg", "l"), ("seed", "d")):
            if p.get(k) not in (None, ""):
                line += f" --{flag} {p[k]}"
        return line

    def sample_interval_args(self, task):
        """测试出图间隔。默认跟随「每几轮保存一次」：每存一个 LoRA 就出一组图，测试图和存下来的文件一一对应。
        间隔比整个训练还长时（例如每 2 轮一次、总步数却不到 2 轮）引擎一张都不出，也不报错，这时改成训练结束出一组。"""
        smp = task.get("sample") or {}
        p = dict(self.defaults())
        p.update(task.get("params") or {})
        if smp.get("follow_save", True):
            n = int(p.get("save_every_n_epochs") or 0)
            if n > 0 and not self._longer_than_training(p, epochs=n):
                return ["--sample_every_n_epochs", str(n)]
            return self._sample_at_end(p)   # 只保存最终结果：只在训练结束时出一组
        ns, ne = int(smp.get("every_n_steps") or 0), int(smp.get("every_n_epochs") or 0)
        # 两个都填时引擎只看轮数
        if (ne > 0 and self._longer_than_training(p, epochs=ne)) or (ne <= 0 < ns and self._longer_than_training(p, steps=ns)):
            return self._sample_at_end(p)
        a = []
        if ns > 0:
            a += ["--sample_every_n_steps", str(ns)]
        if ne > 0:
            a += ["--sample_every_n_epochs", str(ne)]
        return a

    @staticmethod
    def _sample_at_end(p):
        if p.get("steps_mode") == "steps":
            return ["--sample_every_n_steps", str(int(p.get("max_train_steps") or 1))]
        return ["--sample_every_n_epochs", str(int(p.get("epochs") or 1))]

    def _longer_than_training(self, p, epochs=0, steps=0):
        """这个间隔是不是比整个训练还长。每轮步数按训练集估算，估不出来（训练集不在、视频训练集）时算不长，照原样交给引擎。"""
        by_steps = p.get("steps_mode") == "steps"
        if epochs and not by_steps:
            return epochs > int(p.get("epochs") or 1)
        if steps and by_steps:
            return steps > int(p.get("max_train_steps") or 1)
        if self.media != "image":   # 一段视频会切成几段练，按文件数估不准
            return False
        est = estimate_steps(p, dataset_subsets(p.get("dataset_dir"), int(p.get("repeats") or 1), p.get("use_folder_repeats", True)))
        spe = est["steps_per_epoch"]
        return bool(spe) and (epochs * spe if epochs else steps) > est["total_steps"]

    def to_dict(self):
        params = self.params()
        for f in params:   # 「其他高级设置」按用途分页
            if f["section"] == "adv" and f["key"] in ADV_GROUPS:
                f["group"] = ADV_GROUPS[f["key"]]
        return {"id": self.id, "label": self.label, "subtitle": self.subtitle, "engine": self.engine,
                "caption_style": self.caption_style, "slots": [s.to_dict() for s in self.slots],
                "params": params, "presets": self.vram_presets(), "sample_defaults": self.sample_defaults,
                "sample_model_choices": self.sample_model_choices,
                "adv_order": ADV_ORDER, "resume": self.resume, "variant_groups": self.variant_groups,
                "family": self.family or self.id, "engine_label": self.engine_label or self.engine, "engine_note": self.engine_note,
                "switch_label": self.switch_label, "media": self.media, "control": self.control,
                "category": list(self.category)}


ADV_ORDER = ["训练细节", "标签处理", "数据增强", "分桶", "精度与保存", "时间步 / 噪声", "显存 / 速度", "LoRA 结构", "分层学习率",
             "文本编码", "正则化", "验证集", "多卡训练", "日志", "其他"]
ADV_GROUPS = {
    **{k: "标签处理" for k in ("caption_extension", "shuffle_caption", "keep_tokens", "keep_tokens_separator", "caption_dropout_rate",
                            "caption_dropout_every_n_epochs", "caption_tag_dropout_rate", "caption_prefix", "caption_suffix",
                            "secondary_separator", "enable_wildcard")},
    **{k: "数据增强" for k in ("flip_aug", "color_aug", "random_crop", "alpha_mask")},
    **{k: "分桶" for k in ("enable_bucket", "min_bucket_reso", "max_bucket_reso", "bucket_reso_steps", "bucket_no_upscale",
                          "resize_interpolation")},
    **{k: "精度与保存" for k in ("mixed_precision", "save_precision", "full_fp16", "save_model_as", "save_state", "save_last_n",
                            "save_last_n_epochs_state", "save_state_on_train_end", "resume", "export_comfy")},
}


# ---------------- 训练集 ----------------
def dataset_subsets(dataset_dir, repeats, use_folder_repeats=True, media="image"):
    """把训练集拆成子集：根目录里的图片一组；每个含图片的子文件夹一组（media=video 时数视频）。

    子文件夹名是 kohya 习惯的「10_xxx」时，可以沿用前面的数字当重复次数；
    否则（或关闭沿用）一律用界面上设置的重复次数——不用再靠改文件夹名。"""
    subsets = []
    exts = media_exts(media)

    def count(d):
        try:
            return sum(1 for f in os.listdir(d) if f.lower().endswith(exts))
        except OSError:
            return 0

    if not dataset_dir or not os.path.isdir(dataset_dir):
        return subsets
    n = count(dataset_dir)
    if n:
        subsets.append({"dir": dataset_dir, "images": n, "repeats": int(repeats), "from_folder": False})
    for root, dirs, _files in os.walk(dataset_dir):
        dirs[:] = [d for d in dirs if not d.startswith(("_", "."))]
        if root == dataset_dir:
            continue
        n = count(root)
        if not n:
            continue
        r = int(repeats)
        m = re.match(r"^(\d+)_", os.path.basename(root))
        if m and use_folder_repeats:
            r = int(m.group(1))
        subsets.append({"dir": root, "images": n, "repeats": r, "from_folder": bool(m and use_folder_repeats)})
    return subsets


def remove_legacy_latent_cache(params):
    """删掉训练集里 SD / SDXL 旧格式的潜变量缓存「图片名.npz」（文件名不带尺寸）。

    sd-scripts 为了兼容老版本，图片旁边有这种文件就优先用它，而且只要里面有 latents 就当它能用、不核对尺寸。
    以前用别的分辨率 / 老版本 sd-scripts / kohya GUI 等练这批图时留下的旧缓存尺寸和这次的分桶对不上，凑成一批时报
    「stack expects each tensor to be equal size」。只删和图片同名的 .npz（纯缓存），sd-scripts 会按新格式
    「图片名_宽x高_sdxl.npz」重新缓存。返回删掉的个数。"""
    n = 0
    for d in [s["dir"] for s in dataset_subsets(params.get("dataset_dir"), 1)] + \
             [s["dir"] for s in dataset_subsets(params.get("reg_data_dir"), 1)]:
        try:
            names = set(os.listdir(d))
        except OSError:
            continue
        for fn in names:
            stem, ext = os.path.splitext(fn)
            if ext.lower() in IMAGE_EXTS and stem + ".npz" in names:
                try:
                    os.remove(os.path.join(d, stem + ".npz"))
                    n += 1
                except OSError:
                    pass
    return n


def estimate_steps(params, subsets):
    """估算总步数（分桶会让每轮步数略多一点，这里按理想情况算）。多卡时每张卡各跑一批，每轮步数按卡数平分。"""
    bs = max(1, int(params.get("batch_size") or 1)) * max(1, int(params.get("_num_gpus") or 1))
    ga = max(1, int(params.get("grad_accum") or 1))
    total_imgs = sum(s["images"] * s["repeats"] for s in subsets)
    per_epoch = math.ceil(total_imgs / bs / ga) if total_imgs else 0
    if params.get("steps_mode") == "steps":
        total = int(params.get("max_train_steps") or 0)
        epochs = math.ceil(total / per_epoch) if per_epoch else 0
    else:
        epochs = int(params.get("epochs") or 1)
        total = per_epoch * epochs
    return {"images": sum(s["images"] for s in subsets), "samples_per_epoch": total_imgs,
            "steps_per_epoch": per_epoch, "epochs": epochs, "total_steps": total}


def q(v):
    """TOML 字符串转义。"""
    return '"' + str(v).replace("\\", "/").replace('"', '\\"') + '"'


def split_args(s):
    """把「额外参数」文本拆成参数列表（支持引号）。"""
    import shlex
    out = []
    for a in shlex.split(s or "", posix=False):   # posix=False：保留 Windows 路径里的反斜杠
        if len(a) >= 2 and a[0] == a[-1] and a[0] in "\"'":
            a = a[1:-1]
        out.append(a)
    return out


CONTROL_DIR_NAMES = ("_原图", "_control", "_controls")   # 下划线开头：不会被当成训练子集


def control_dir_for(params):
    """编辑模型的原图文件夹：填了就用填的；没填时在训练集里找「_原图」「_control」这类子文件夹。"""
    d = (params.get("control_dir") or "").strip()
    if d:
        return d
    ds = params.get("dataset_dir") or ""
    for n in CONTROL_DIR_NAMES:
        c = os.path.join(ds, n)
        if os.path.isdir(c):
            return c
    return ""


def control_pairs(target_dir, control_dir):
    """按文件名配对：target/a.png ↔ control/a.*、control/a_0.*、control/a_1.*（多张原图）。
    返回 {"pairs": [(目标图, [原图…])], "missing": [没有原图的目标图], "orphans": [没有目标图的原图]}"""
    res = {"pairs": [], "missing": [], "orphans": []}
    try:
        tg = sorted(f for f in os.listdir(target_dir) if f.lower().endswith(IMAGE_EXTS))
        ct = sorted(f for f in os.listdir(control_dir) if f.lower().endswith(IMAGE_EXTS)) if control_dir and os.path.isdir(control_dir) else []
    except OSError:
        return res
    by_stem = {}
    for f in ct:
        stem = os.path.splitext(f)[0]
        m = re.match(r"^(.*)_(\d{1,4})$", stem)
        by_stem.setdefault(stem, []).append((-1, f))
        if m:
            by_stem.setdefault(m.group(1), []).append((int(m.group(2)), f))
    used = set()
    for f in tg:
        stem = os.path.splitext(f)[0]
        cands = by_stem.get(stem) or []
        exact = [x for x in cands if x[0] == -1]
        numbered = sorted(x for x in cands if x[0] >= 0)
        pick = exact[:1] if exact else numbered
        if not pick:
            res["missing"].append(os.path.join(target_dir, f))
            continue
        used.update(x[1] for x in pick)
        res["pairs"].append((os.path.join(target_dir, f), [os.path.join(control_dir, x[1]) for x in pick]))
    res["orphans"] = [os.path.join(control_dir, f) for f in ct if f not in used]
    return res
