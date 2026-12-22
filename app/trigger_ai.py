# -*- coding: utf-8 -*-
"""触发词 · AI 自动整理：把训练集的标签统计交给大模型，判断主触发词、角色特征、服装、建议的标法。

结果只是填进「触发词」窗口给用户确认，不直接改标签文件。
兜底（模型拒答 / 出错 / 回答看不懂时依次往下走）：
  1. 「训练器设置 → AI 设置」的 API（和报错诊断共用一个，和启动器同步）；它拒答 / 出错时再试反推页的 API
  2. 拒答时同一个 API 把露骨的标签遮掉再问一次（判断触发词 / 特征 / 服装用不到这些标签）
  3. 本地 Qwen3-VL-8B abliterated（去审查版，不会拒答；正在训练时跳过，免得抢显存）
  4. 规则整理（按 D 站字典分类和出现比例，就是原来的「自动判断」）
"""
import collections
import json
import os
import re

import captionutil as cu
import dataset
import paths
import settings
import tagging
import triggers

# 露骨 / 成人向的标签：拒答后重问时遮掉（只影响发给 API 的统计，标签文件不动）
NSFW = re.compile(r"(^|[ _])(nude|naked|nipples?|areolae?|breasts? out|pussy|vagina|penis|testicles?|cum|semen|sex|vaginal|anal|oral|"
                  r"fellatio|cunnilingus|paizuri|handjob|footjob|masturbation|orgasm|ejaculation|erection|clitoris|anus|ass grab|"
                  r"groping|rape|bondage|bdsm|tentacles?|after sex|ahegao|pubic hair|cameltoe|nsfw|explicit|hentai|lactation|"
                  r"spread legs|spread pussy|presenting|cleft of venus|uncensored|censored|mosaic censoring|bar censor|"
                  r"pregnant|loli|shota|futanari|condom|dildo|vibrator|sex toy|panties aside|no panties|no bra|topless|bottomless|"
                  r"underwear only|see-through|wet clothes|torn clothes|lingerie)([ _]|$)", re.I)

SYSTEM = ("You organize trigger words for LoRA training datasets (Danbooru-style tags). "
          "Answer with one JSON object only, no explanation outside the JSON.")

PROMPT = """This is the tag statistics of a LoRA training dataset with {n} images.
Each line: tag | images that have it (percent) | Danbooru category | rough type (feature = body trait, outfit = clothing / accessory) | Chinese meaning{co_note}
{hint}
{table}

Decide:
1. "kind": "character" (one character / person, maybe in different outfits), "style" (an art style or artist; many different subjects), or "concept" (a pose, object, effect...).
2. "main": the main trigger word. For a character use the character tag from the list if there is one (most common character tag), otherwise the hint; for style / concept make a short unique token from the hint (e.g. "xyz style"). Keep the dataset's writing style (spaces or underscores).
3. "features": the character's own fixed body traits (hair color, hair style / length, eye color, animal ears, tail, horns, wings, skin color, scars, body marks...).
   - Only traits that really belong to this character and appear in at least about 40% of the images.
   - When tags contradict each other (short hair vs long hair, cat ears vs tiger ears, blue eyes vs purple eyes), keep only the one that clearly dominates; if none dominates (e.g. 50% vs 50%), keep neither.
   - A generic tag and its specific form can both stay if both are common (animal ears + tiger ears).
   - Do NOT include breast size, body type, expressions, poses, actions, camera / framing or background tags.
   Only for "character"; empty otherwise.
4. "outfit": the character's default (most common) outfit: clothes and accessories that are worn TOGETHER in the same images as one set.
   - Use the "with" column: tags of the same outfit appear together with the main clothing item in most of their images.
   - Leave out other outfits that only appear in some images (alternate costumes, swimsuits...).
   - Accessories that are always there (gloves, earrings, hair ornament...) belong here if they appear in at least about 40% of the images.
   Only for "character"; empty otherwise.
5. "reason": one short sentence in Chinese explaining the choice (which character, why these features / this outfit).
Only use tags that exist in the list for "features" and "outfit", copied exactly.

Output format:
{{"kind": "...", "main": "...", "features": ["..."], "outfit": ["..."], "reason": "..."}}"""

CAT_NAME = {0: "general", 1: "artist", 3: "copyright", 4: "character", 5: "meta"}


class NoAnswer(Exception):
    pass


def stats(d, ext=".txt"):
    """训练集的标签统计：[(标签, 张数)]、图片数、{标签: (分类, 中文)}。上次加的主触发词不算在里面。"""
    import tagdict
    items = [it for it in dataset.load(d, ext)["items"] if (it["caption"] or "").strip()]
    n = len(items)
    if not n:
        raise ValueError("这个训练集还没有标签，先去「标签反推」")
    old_main = cu.norm_tag(((triggers.get(d) or {}).get("main") or ""))
    freq, sets = collections.Counter(), []
    for it in items:
        tags = {t for t in cu.parse_caption(it["caption"])[0] if cu.norm_tag(t) != old_main}
        sets.append(tags)
        freq.update(tags)
    info = tagdict.info([triggers._key(t) for t in freq]) if tagdict.load() else {}

    def kind(t):
        cat = (info.get(triggers._key(t)) or {}).get("category")
        return triggers.classify(t) if cat in (0, None) else "other"
    kinds = {t: kind(t) for t in freq}
    # 「同一套衣服」的线索：最常见的那件衣服（anchor）出现的图里，这件衣服 / 饰品占多少
    clothes = [t for t, _ in freq.most_common() if kinds[t] == "outfit"]
    anchor = clothes[0] if clothes else ""
    with_anchor = [s for s in sets if anchor in s]
    meta = {}
    for t in freq:
        co = round(sum(t in s for s in with_anchor) / freq[t] * 100) if anchor and kinds[t] == "outfit" and t != anchor else None
        meta[t] = ((info.get(triggers._key(t)) or {}).get("category"), (info.get(triggers._key(t)) or {}).get("zh", ""), kinds[t], co)
    meta[ANCHOR] = anchor
    return freq.most_common(), n, meta


ANCHOR = "\x00anchor"   # meta 里存「最常见的衣服」用的键（不会和标签重名）


def build_prompt(rows, n, meta, hints, mask=False, limit=160):
    lines, hidden = [], 0
    anchor = meta.get(ANCHOR) or ""
    for t, c in rows:
        if mask and NSFW.search(t):
            hidden += 1
            continue
        if len(lines) >= limit:
            break
        m = meta.get(t, (None, "", "other", None))
        cat, zh = m[0], m[1]
        kind = m[2] if len(m) > 2 else "other"
        co = m[3] if len(m) > 3 else None
        line = f"{t} | {c} ({round(c / n * 100)}%) | {CAT_NAME.get(cat, '?')} | {kind if kind != 'other' else '-'} | {zh or ''}"
        if co is not None:
            line += f" | with {anchor}: {co}%"
        lines.append(line)
    hint = f"Hint from the user (folder trigger / search tags): {', '.join(hints)}" if hints else ""
    co_note = (f" | for clothing: how often it appears in the same image as \"{anchor}\" (the most common clothing item)") if anchor else ""
    return PROMPT.format(n=n, hint=hint, table="\n".join(lines), co_note=co_note), hidden


def parse_answer(text):
    """从回答里抠出 JSON；看不懂就抛 NoAnswer。"""
    t = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    m = re.search(r"\{.*\}", t, re.S)
    if not m:
        raise NoAnswer("回答里没有 JSON：" + t.strip()[:80])
    try:
        d = json.loads(m.group(0))
    except ValueError:
        # 常见的小毛病：结尾多逗号、单引号
        s = re.sub(r",\s*([}\]])", r"\1", m.group(0)).replace("'", '"')
        try:
            d = json.loads(s)
        except ValueError:
            raise NoAnswer("回答的 JSON 格式不对：" + m.group(0)[:80])
    if not isinstance(d, dict) or not str(d.get("main") or "").strip():
        raise NoAnswer("回答里没有主触发词")
    return d


def clean(ans, rows, n, meta):
    """只保留训练集里真有的标签（按归一化写法对照，换回训练集里的原写法）。"""
    have = {cu.norm_tag(t): (t, c) for t, c in rows}

    def pick(lst):
        out, seen = [], set()
        for x in lst or []:
            k = cu.norm_tag(str(x))
            if k in have and k not in seen:
                seen.add(k)
                t, c = have[k]
                out.append({"tag": t, "pct": round(c / n * 100), "zh": meta.get(t, (None, ""))[1]})
        return out
    kind = ans.get("kind") if ans.get("kind") in ("character", "style", "concept") else "character"
    feats, outfit = pick(ans.get("features")), pick(ans.get("outfit"))
    if kind != "character":
        feats, outfit = [], []
    main = str(ans.get("main")).strip()
    hm = have.get(cu.norm_tag(main))
    # 标法默认全标（作者要求）：AI 只负责挑主触发词、特征和服装，删不删标由用户在窗口里自己选
    return {"kind": kind, "main": hm[0] if hm else main, "features": feats, "outfit": outfit,
            "prune": {"features": False, "outfit": False},
            "reason": str(ans.get("reason") or "").strip()[:200]}


# ---------------- 各个模型 ----------------
# 输出长度：推理模型会先「思考」，实测 DeepSeek V4 Flash 思考就用掉 1200 多个 token；给够，不然正文是空的
MAX_OUT = 8192
def ask_api(api, prompt):
    """反推页配的 OpenAI 兼容 API（只发文字）。拒答抛 tagging.Refused。"""
    return tagging._api_call(api, [], SYSTEM + "\n\n" + prompt, MAX_OUT)


def ask_diag(prompt):
    """训练器设置里诊断用的 AI。"""
    import aiconf
    import diag_ai
    conf = aiconf.resolve()
    if not conf:
        raise NoAnswer("没配置")
    fmt, base, model, key = conf
    # 推理模型（DeepSeek V4、Gemini 2.5……）先「思考」再写正文；这个任务上 DeepSeek V4 Flash 默认能想到 8000 多 token
    # 还没写出结果。所以：先用低思考强度问；服务商不认这个参数就去掉重问；思考还是把长度用完了，就关掉思考再问一次
    tries = [{"reasoning_effort": "low"}, {}, {"thinking": {"type": "disabled"}}] if fmt != "anthropic" else [{}]
    last = ""
    for extra in tries:
        chat = diag_ai.Chat(fmt, base, model, key, SYSTEM, [], timeout=240)
        chat.extra = extra
        chat.user(prompt)
        try:
            text, _ = chat.send(max_tokens=MAX_OUT)
        except diag_ai.LlmError as e:
            if extra and re.search(r"400|unknown|unrecognized|not support|invalid|parameter", str(e), re.I):
                last = str(e)
                continue   # 不认这个参数：换下一种
            raise
        finish = str(chat.finish or "").lower()
        if not (text or "").strip() and finish in ("length", "max_tokens"):
            last = "模型思考太长，输出长度用完了还没写出结果"
            continue
        why = tagging.refusal_reason(text, finish)
        if why:
            raise tagging.Refused(why)
        return text
    raise NoAnswer(last or "没有结果")


def ask_local(job, prompt):
    """本地 Qwen3-VL-8B abliterated（复用 AI 改写的 worker，只用文字能力）。"""
    import scanner
    py = paths.env_python()
    if not py:
        raise NoAnswer("没装训练环境")
    cf = os.path.join(paths.DATA, f"trig_ai_{job.id}.json")
    json.dump({"files": [["trigger", ""]], "instruction": prompt, "raw": True, "system": SYSTEM, "max_tokens": 1200,
               "vlm": {"model": "qwen3vl8b", "quant": "auto"}, "models_dir": paths.TAGGER_MODELS, "launcher_vlm": scanner.launcher_vlm_models()},
              open(cf, "w", encoding="utf-8"), ensure_ascii=False)
    got = {}

    def parse(line):
        if not line.startswith("@@"):
            return True
        dd = json.loads(line[2:])
        if dd.get("error"):
            got["error"] = dd["error"]
        elif "i" in dd:
            got["text"] = dd.get("text") or ""
        elif dd.get("dl") is not None:   # 第一次用要下模型：进度条照常走
            job.set_progress(dd["dl"] / dd["total"] if dd.get("total") else None, dd.get("text") or "")
        return False
    try:
        rc = job.run_cmd([py, os.path.join(paths.APP, "workers", "rewrite_worker.py"), cf], cwd=paths.APP,
                         env=settings.child_env(net=True), parse=parse)
    finally:
        try:
            os.remove(cf)
        except OSError:
            pass
    if rc != 0 or "text" not in got:
        raise NoAnswer(got.get("error") or "本地模型运行出错")
    return got["text"]


def run(job, d, ext=".txt", api=None, hints=None, allow_local=True):
    """job 里跑。返回 {kind, main, features, outfit, prune, reason, engine, notes, rule?}。"""
    rows, n, meta = stats(d, ext)
    hints = [h.strip() for h in (hints or []) if h and h.strip()] or triggers.crawl_tags(d)
    notes = []
    api = api or {}
    # 主力是「训练器设置 → AI 设置」的 API（和报错诊断共用、和启动器同步）；反推页的 API 只在它拒答 / 出错时备用
    remotes = []
    try:
        import aiconf
        conf = aiconf.resolve()
    except Exception:  # noqa: BLE001
        conf = None
    if conf:
        remotes.append(("AI 设置的 API（" + conf[2] + "）", ask_diag))
    else:
        notes.append("「训练器设置 → AI 设置」还没填 API Key")
    if api.get("base_url") and api.get("model") and api.get("api_key"):
        remotes.append(("备用：反推页的 API（" + str(api.get("model")) + "）", lambda p: ask_api(api, p)))

    def attempt(name, fn, prompt):
        job.write(f"问 {name}…")
        try:
            out = clean(parse_answer(fn(prompt)), rows, n, meta)
            out.update(engine=name, notes=notes)
            return out
        except tagging.Refused as e:
            notes.append(f"{name} 拒答（{e}）")
        except NoAnswer as e:
            notes.append(f"{name} 没给出能用的结果（{e}）")
        except Exception as e:  # noqa: BLE001
            err = tagging._api_error_zh(e).replace("（模型可能不支持图片输入）", "")   # 这里只发文字，那句提示不适用
            err = re.sub(r"\s+", " ", err)
            notes.append(f"{name} 出错（{err[:120]}{'…' if len(err) > 120 else ''}）")
        job.write("  " + notes[-1])
        return None

    full, _ = build_prompt(rows, n, meta, hints)
    masked, hidden = build_prompt(rows, n, meta, hints, mask=True)
    for name, fn in remotes:
        r = attempt(name, fn, full)
        if r:
            return r
        if hidden and any("拒答" in x for x in notes[-1:]):   # 拒答了：遮掉露骨标签再问一次
            r = attempt(name + "（遮掉 " + str(hidden) + " 个露骨标签）", fn, masked)
            if r:
                return r
    if allow_local:
        r = attempt("本地 Qwen3-VL-8B abliterated", lambda p: ask_local(job, p), full)
        if r:
            return r
    else:
        notes.append("正在训练，没有用本地模型（会抢显存）")
    # 最后的兜底：规则整理
    job.write("用规则整理")
    a = triggers.analyze(d, ext, hints=hints, auto=True)
    style = a["kind"] == "style"
    return {"kind": a["kind"], "main": a["main"], "features": [] if style else a["features"], "outfit": [] if style else a["outfit"],
            "prune": {"features": False, "outfit": False},   # 默认全标
            "reason": "AI 都没给出结果，用的是规则判断（按 D 站字典分类和出现比例）", "engine": "规则整理", "notes": notes, "rule": True}
