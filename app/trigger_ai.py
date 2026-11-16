# -*- coding: utf-8 -*-
"""触发词 · AI 自动整理：把训练集的标签统计交给大模型，判断主触发词、角色特征、服装、建议的标法。

结果只是填进「触发词」窗口给用户确认，不直接改标签文件。
兜底（模型拒答 / 出错 / 回答看不懂时依次往下走）：
  1. 用户配的 API（标签反推页的 API；没配就用训练器设置里诊断用的 AI）
  2. 同一个 API，把露骨的标签遮掉再问一次（判断触发词 / 特征 / 服装用不到这些标签）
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
Each line: tag | images that have it (percent) | Danbooru category | Chinese meaning.
{hint}
{table}

Decide:
1. "kind": "character" (one character / person, maybe in different outfits), "style" (an art style or artist; many different subjects), or "concept" (a pose, object, effect...).
2. "main": the main trigger word. For a character use the character tag from the list if there is one (most common character tag), otherwise the hint; for style / concept make a short unique token from the hint (e.g. "xyz style"). Keep the dataset's writing style (spaces or underscores).
3. "features": the character's own fixed appearance tags that appear in most images (hair color, hair style, eye color, animal ears, tail, horns, skin, body marks...). Only for "character"; empty otherwise.
4. "outfit": the character's default outfit / accessories that appear together in most images. Only for "character"; leave out clothes that only appear in some images.
5. "prune": which groups to delete from the captions so they are learned into the main trigger word. Usually {{"features": true, "outfit": false}} for a character (easy to change clothes later); {{"features": false, "outfit": false}} for style / concept.
6. "reason": one short sentence in Chinese explaining the choice.
Only use tags that exist in the list for "features" and "outfit", copied exactly.

Output format:
{{"kind": "...", "main": "...", "features": ["..."], "outfit": ["..."], "prune": {{"features": true, "outfit": false}}, "reason": "..."}}"""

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
    freq = collections.Counter()
    for it in items:
        tags = [t for t in cu.parse_caption(it["caption"])[0] if cu.norm_tag(t) != old_main]
        freq.update({t: 1 for t in tags})
    info = tagdict.info([triggers._key(t) for t in freq]) if tagdict.load() else {}
    meta = {t: ((info.get(triggers._key(t)) or {}).get("category"), (info.get(triggers._key(t)) or {}).get("zh", "")) for t in freq}
    return freq.most_common(), n, meta


def build_prompt(rows, n, meta, hints, mask=False, limit=160):
    lines, hidden = [], 0
    for t, c in rows:
        if mask and NSFW.search(t):
            hidden += 1
            continue
        if len(lines) >= limit:
            break
        cat, zh = meta.get(t, (None, ""))
        lines.append(f"{t} | {c} ({round(c / n * 100)}%) | {CAT_NAME.get(cat, '?')} | {zh or ''}")
    hint = f"Hint from the user (folder trigger / search tags): {', '.join(hints)}" if hints else ""
    return PROMPT.format(n=n, hint=hint, table="\n".join(lines)), hidden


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
    pr = ans.get("prune") if isinstance(ans.get("prune"), dict) else {}
    main = str(ans.get("main")).strip()
    hm = have.get(cu.norm_tag(main))
    return {"kind": kind, "main": hm[0] if hm else main, "features": feats, "outfit": outfit,
            "prune": {"features": bool(pr.get("features")) and bool(feats), "outfit": bool(pr.get("outfit")) and bool(outfit)},
            "reason": str(ans.get("reason") or "").strip()[:200]}


# ---------------- 各个模型 ----------------
def ask_api(api, prompt):
    """反推页配的 OpenAI 兼容 API（只发文字）。拒答抛 tagging.Refused。"""
    return tagging._api_call(api, [], SYSTEM + "\n\n" + prompt, 1200)


def ask_diag(prompt):
    """训练器设置里诊断用的 AI。"""
    import aiconf
    import diag_ai
    conf = aiconf.resolve()
    if not conf:
        raise NoAnswer("没配置")
    fmt, base, model, key = conf
    chat = diag_ai.Chat(fmt, base, model, key, SYSTEM, [], timeout=120)
    chat.user(prompt)
    text, _ = chat.send(max_tokens=1200)
    why = tagging.refusal_reason(text)
    if why:
        raise tagging.Refused(why)
    return text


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
    remotes = []
    if api.get("base_url") and api.get("model"):
        remotes.append(("反推页的 API（" + str(api.get("model")) + "）", lambda p: ask_api(api, p)))
    try:
        import aiconf
        conf = aiconf.resolve()
    except Exception:  # noqa: BLE001
        conf = None
    if conf:
        remotes.append(("诊断用的 AI（" + conf[2] + "）", ask_diag))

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
    if not remotes:
        notes.append("没有配置 API（标签反推页的 API，或训练器设置里诊断用的 AI）")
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
            "prune": {"features": False, "outfit": False} if style else {"features": True, "outfit": False},
            "reason": "AI 都没给出结果，用的是规则判断（按 D 站字典分类和出现比例）", "engine": "规则整理", "notes": notes, "rule": True}
