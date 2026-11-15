# -*- coding: utf-8 -*-
"""标签 / 描述的拼接规则（界面进程和反推子进程共用，只依赖标准库）。"""
import os
import re

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
VIDEO_EXTS = (".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v", ".flv", ".wmv", ".mpg", ".mpeg")

# 本地自然语言反推模型
VLM_MODELS = {
    "toriigate": {"label": "ToriiGate 0.5（二次元专精，可参考 WD14 标签）", "repo": "Minthy/ToriiGate-0.5", "size_gb": 10},
    "joycaption": {"label": "JoyCaption Beta One（通用，描述细致）", "repo": "fancyfeast/llama-joycaption-beta-one-hf-llava", "size_gb": 17},
    "qwen3vl8b": {"label": "Qwen3-VL-8B abliterated（无审查，写实友好）", "repo": "huihui-ai/Huihui-Qwen3-VL-8B-Instruct-abliterated", "size_gb": 17.5},
    "qwen3vl4b": {"label": "Qwen3-VL-4B abliterated（显存小）", "repo": "huihui-ai/Huihui-Qwen3-VL-4B-Instruct-abliterated", "size_gb": 9},
}

# 能同时看视频、听声音的全模态模型（视频反推「连声音一起描述」用）
OMNI_MODELS = {
    "qwen25omni7b": {"label": "Qwen2.5-Omni-7B（看画面 + 听声音，24 GB 显卡稳定）", "repo": "Qwen/Qwen2.5-Omni-7B", "size_gb": 22.4,
                     "cls": "Qwen2_5OmniThinkerForConditionalGeneration", "proc": "Qwen2_5OmniProcessor"},
    "qwen3omni30b": {"label": "Qwen3-Omni-30B-A3B（效果最好；bf16 约 62 GB，48 GB 以上显卡才快，24 GB 显卡会放到内存里、很慢；下载约 70 GB）", "repo": "Qwen/Qwen3-Omni-30B-A3B-Instruct",
                     "size_gb": 70.5, "cls": "Qwen3OmniMoeThinkerForConditionalGeneration", "proc": "Qwen3OmniMoeProcessor"},
}
# 对白转写（faster-whisper）
WHISPER_MODELS = {
    "large-v3-turbo": {"label": "Whisper large-v3-turbo（快，推荐）", "repo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo"},
    "large-v3": {"label": "Whisper large-v3（最准，慢一些）", "repo": "Systran/faster-whisper-large-v3"},
}

WD14_MODELS = {
    "eva02-large": {"label": "WD EVA02-Large v3（最准，推荐）", "repo": "SmilingWolf/wd-eva02-large-tagger-v3"},
    "vit-large": {"label": "WD ViT-Large v3", "repo": "SmilingWolf/wd-vit-large-tagger-v3"},
    "swinv2": {"label": "WD SwinV2 v3（快）", "repo": "SmilingWolf/wd-swinv2-tagger-v3"},
    "vit": {"label": "WD ViT v3（最快）", "repo": "SmilingWolf/wd-vit-tagger-v3"},
    # PixAI 官方仓库要登录同意协议，和 WWY 启动器一样用 deepghs 转好的 ONNX（匿名可下）；角色更全更新、会带出作品名，没有分级标签
    "pixai": {"label": "PixAI Tagger v0.9（角色更全更新，附带作品名）", "repo": "deepghs/pixai-tagger-v0.9-onnx",
              "launcher": "pixai-tagger-v0.9", "general_threshold": 0.3},
}
# WWY 启动器「图片反推」页认识的模型：仓库名 → 启动器 wd_tagger_models 下的目录名（WD 系列目录名 = 仓库名）
LAUNCHER_WD14 = {"wd-vit-tagger-v3": "wd-vit-tagger-v3", "wd-eva02-large-tagger-v3": "wd-eva02-large-tagger-v3",
                 "pixai-tagger-v0.9-onnx": "pixai-tagger-v0.9"}
for _v in WD14_MODELS.values():
    _v["launcher"] = LAUNCHER_WD14.get(_v["repo"].split("/")[-1], "")


def launcher_wd14_name(repo):
    """这个 WD14 / PixAI 模型在启动器里的目录名；启动器不认识的返回 ""。"""
    return LAUNCHER_WD14.get((repo or "").split("/")[-1], "")

# MOSS 系列预设共用的结尾：官方打标要求（图中文字一字不改 + 描述排版、不写水印）
_MOSS_TAIL = ("Include only information visible in the image. Preserve any visible text exactly as written (do not translate, "
              "paraphrase or romanize it) and describe its layout: line breaks, ordering, relative position, alignment, size, "
              "font style and color. Do not describe watermarks. Use plain natural sentences without markdown or bullet points. "
              "Do not start with phrases like 'This image shows'.")

PROMPT_PRESETS = {
    "detailed": "Write a detailed description of this image for training an image generation model. Describe the subject, "
                "appearance, clothing, pose, expression, composition, background, lighting, colors and art style. "
                "Use plain natural English sentences. Do not use bullet points, markdown or line breaks. "
                "Do not start with phrases like 'This image shows'.",
    "short": "Write a short one or two sentence description of this image for an image generation model. "
             "Mention the main subject, key details and style. Plain English, no line breaks.",
    "style": "Describe this image focusing on the content only (subject, pose, clothing, background). Do NOT describe "
             "the art style, medium, rendering technique or overall color palette (colors of hair, eyes and clothing are fine). "
             "Plain natural English sentences, no line breaks.",
    # 按 MOSS-Image 官方用户指南的打标要求（caption.long）改写成纯文字输出
    "moss": "Write a detailed description of this image for training a text-to-image model. Describe the composition, key "
            "subjects, actions, setting, colors, lighting and artistic style in detail. " + _MOSS_TAIL,
    # MOSS 画风 LoRA：只写内容不写画风，画风留给触发词学（Mika 画风实测就是这样打的标）
    "moss_style": "Write a detailed description of this image for training a text-to-image style LoRA. Describe the composition, "
                  "key subjects, appearance, clothing, pose, expression, actions, setting and lighting in detail. Do NOT describe "
                  "the art style, medium, rendering technique, line work, shading or overall color palette, and do not name any "
                  "artist or style; the colors of individual things such as hair, eyes and clothing are fine. " + _MOSS_TAIL,
    "character": "Describe this image for training a character LoRA. Describe pose, expression, clothing, accessories, "
                 "background and composition, but do NOT describe the character's permanent features (face, hair "
                 "color, eye color, body type). Plain natural English sentences, no line breaks.",
}

# ---- 视频描述（Qwen3-VL 看抽出来的帧 / Omni 连声音一起听） ----
_VIDEO_TAIL = ("Use plain natural sentences without markdown, bullet points or line breaks. Do not start with phrases like "
               "'This video shows'. Only describe what can actually be seen or heard.")
VIDEO_PRESETS = {
    # MiniMax-H3 的描述：画面 + 动作 + 镜头，最后一句 sound: 写声音；对白另由 whisper 转写成 <d>[Language] …</d>
    "h3": "Write a caption of this video clip for training a text-to-video-with-audio model. Describe the subjects and their appearance, "
          "what they do over time in order, facial expressions, the setting, lighting, colors and visual style, and the camera "
          "(shot size, angle and movement). " + _VIDEO_TAIL + " End with one sentence that starts with 'sound:' describing what is heard "
          "(music style and mood, ambient sounds, sound effects, voices; write 'sound: silence' if there is no sound).",
    "detailed": "Write a detailed caption of this video clip for training a text-to-video model. Describe the subjects and their "
                "appearance, the actions and motion in order, the setting, lighting, colors, style and the camera movement. " + _VIDEO_TAIL,
    "short": "Describe this video clip in one or two sentences for a text-to-video model: main subject, action and camera movement. "
             "Plain English, no line breaks.",
    "style": "Describe this video clip focusing only on content and motion (subjects, actions, setting, camera movement). Do NOT describe "
             "the art style, medium or rendering. " + _VIDEO_TAIL,
    "zh": "用中文为这段视频写一段训练文生视频模型用的描述：主体和外貌、按时间顺序的动作、表情、场景、光线、色彩和画风、镜头（景别、角度、运动）。"
          "只写看得到、听得到的内容，不要分点、不要换行。最后一句以「sound:」开头描述声音（音乐风格、环境声、音效、人声；没有声音就写 sound: silence）。",
}
# Omni 能直接听到声音：多要求把声音写细
OMNI_SOUND = (" You can hear the audio track: describe the music (genre, instruments, tempo, mood), ambient sounds, sound effects and "
              "any voices (gender, tone, emotion, language) precisely in the 'sound:' sentence. Do not transcribe the exact words. "
              "Output only the caption itself: no greetings, no questions, no comments.")

# ---- 编辑指令（原图 → 目标图，给 Qwen-Image-Edit 这类编辑模型） ----
EDIT_PRESETS = {
    "short": "The first image is the original and the last image is the edited result. Write the editing instruction that turns the "
             "original into the result, as one short imperative sentence (for example: 'Change her hair to blue and add a red scarf.'). "
             "Only describe what changed. Output only the instruction.",
    "detailed": "The first image is the original and the last image is the edited result. Write a precise editing instruction that turns "
                "the original into the result: list every visible change (objects added or removed, colors, clothing, pose, expression, "
                "background, lighting, style) and say what must stay unchanged. Imperative sentences, no markdown, no line breaks. "
                "Output only the instruction.",
    "zh": "第一张是原图，最后一张是编辑后的结果。写一句把原图改成结果的编辑指令（祈使句，例如「把头发改成蓝色，加一条红围巾」），"
          "只写变化的部分，只输出指令本身。",
    "multi": "The first images are the inputs (Picture 1, Picture 2, ...) and the last image is the result composed from them. Write the "
             "editing instruction that produces the result from the inputs, referring to the inputs as Picture 1, Picture 2 and so on "
             "(for example: 'Put the woman from Picture 1 into the room from Picture 2, sitting on the sofa.'). Output only the instruction.",
}
EDIT_TARGET_TAIL = " After the instruction, add one sentence describing the edited result image."

# ---- AI 批量改写描述 ----
REWRITE_PRESETS = {
    "shorten": ("缩短（保留主体和关键细节）", "Shorten this caption to one or two sentences, keeping the main subject, key details and any trigger word at the start."),
    "no_style": ("去掉画风描述（练画风用）", "Remove every description of art style, medium, rendering technique, line work, shading and overall color palette, "
                                         "and any artist names. Keep the content (subjects, clothing, pose, setting, colors of individual things) unchanged."),
    "tags2text": ("标签 → 自然语言", "Turn these comma-separated tags into fluent natural English sentences describing the image. Keep every piece of "
                                   "information, keep any trigger word at the very start, and do not invent details."),
    "text2tags": ("自然语言 → 标签", "Turn this caption into comma-separated Danbooru-style tags (lowercase, spaces instead of underscores). "
                                   "Keep any trigger word as the first tag."),
    "to_zh": ("翻译成中文", "Translate this caption into natural Simplified Chinese. Keep any trigger word, tags in angle brackets and the "
                         "'sound:' prefix unchanged."),
    "to_en": ("翻译成英文", "Translate this caption into natural English. Keep any trigger word unchanged."),
    "to_h3": ("改成 MiniMax H3 格式", "Rewrite this caption in the MiniMax H3 caption style: plain natural sentences describing subjects, appearance, "
                                    "actions in order, setting, lighting and camera, ending with one sentence that starts with 'sound:'. Keep any "
                                    "<d>[Language] ...</d> dialogue blocks exactly as they are at the end."),
    "fix": ("修正语法和重复", "Fix grammar, remove repeated phrases and contradictions, keep the meaning and length roughly the same."),
}

TORII_FORMATS = {
    "long": "Make a caption for given image with natural text. Use 2 to 5 paragraphs. Make your description long and vivid, mentioning all the details.\n",
    "short": "The caption for image should be quite short without long purple prose and slop. Cover main objects and details.\n",
}
TORII_SYSTEM = "You are image captioning expert. Describe user's picture according to requested format and instructions."


def torii_query(fmt, tags=None, use_names=True):
    q = "# Captioning format:\n" + TORII_FORMATS.get(fmt, TORII_FORMATS["long"]) + "\n"
    if tags:
        q += "# Booru tags for the image\n[" + ", ".join(tags) + "]\n\n"
    if use_names:
        q += "# Characters on picture:\nTry to recognize the characters in the picture and use their names.\n\n"
    else:
        q += "# Characters on picture:\nAvoid to guess names for characters.\n"
    return q


def split_tags(s):
    return [t.strip() for t in re.split(r",|\n", s or "") if t.strip()]


def clean_text(s):
    s = (s or "").strip()
    s = re.sub(r"^(\*\*)?(caption|description)(\*\*)?\s*[:：]\s*", "", s, flags=re.I)
    s = re.sub(r"[#*`]+", "", s)
    s = re.sub(r"\s*\n+\s*", " ", s)
    return s.strip().strip('"').strip()


def compose(existing, tags=None, text=None, opts=None):
    """拼出最终写入 .txt 的内容。

    opts: trigger 触发词（可逗号分隔多个）/ existing: overwrite 覆盖、append 追加、skip 跳过已有
    混合模式：「触发词, 标签…」后面接自然语言句子。"""
    opts = opts or {}
    triggers = split_tags(opts.get("trigger") or "")
    mode = opts.get("existing") or "overwrite"
    if mode == "skip" and (existing or "").strip():
        return None
    parts = []
    tag_list = list(tags or [])
    if mode == "append" and (existing or "").strip():
        old = existing.strip()
        if text and not tag_list:
            return _with_trigger(old + " " + clean_text(text), triggers)
        tag_list = split_tags(old) + [t for t in tag_list if t not in split_tags(old)]
    tag_list = [t for t in tag_list if t not in triggers]
    head = triggers + tag_list
    if head:
        parts.append(", ".join(head))
    if text:
        t = clean_text(text)
        if t:
            parts.append(t)
    if not parts:
        return ", ".join(triggers) if triggers else ""
    if len(parts) == 2:
        # 只有触发词时用逗号接句子（「k2, A cat …」）；有标签时用句号把标签和句子分开
        return parts[0] + (", " if not tag_list else ". ") + parts[1]
    return parts[0]


def _with_trigger(s, triggers):
    if not triggers:
        return s
    for t in reversed(triggers):
        if not s.lower().startswith(t.lower()):
            s = t + ", " + s
    return s


def list_images(d, recursive=True):
    res = []
    if not d or not os.path.isdir(d):
        return res
    for root, dirs, files in os.walk(d):
        dirs[:] = sorted(x for x in dirs if not x.startswith(("_", ".")))
        for fn in sorted(files):
            if fn.lower().endswith(IMAGE_EXTS):
                res.append(os.path.join(root, fn))
        if not recursive:
            break
    return res


def list_media(d, recursive=True, kind="image"):
    """kind：image 图片 / video 视频 / both 两种都要（标签编辑页）。"""
    if kind == "image":
        return list_images(d, recursive)
    exts = VIDEO_EXTS if kind == "video" else IMAGE_EXTS + VIDEO_EXTS
    res = []
    if not d or not os.path.isdir(d):
        return res
    for root, dirs, files in os.walk(d):
        dirs[:] = sorted(x for x in dirs if not x.startswith(("_", ".")))
        for fn in sorted(files):
            if fn.lower().endswith(exts):
                res.append(os.path.join(root, fn))
        if not recursive:
            break
    return res


def control_images_for(target, control_dir):
    """编辑配对：目标图对应的原图（同名，或 名字_0 / 名字_1 … 多张）。"""
    if not control_dir or not os.path.isdir(control_dir):
        return []
    stem = os.path.splitext(os.path.basename(target))[0]
    names = sorted(os.listdir(control_dir))
    exact = [f for f in names if os.path.splitext(f)[0] == stem and f.lower().endswith(IMAGE_EXTS)]
    if exact:
        return [os.path.join(control_dir, exact[0])]
    num = []
    for f in names:
        s, e = os.path.splitext(f)
        m = re.match(r"^(.*)_(\d{1,4})$", s)
        if m and m.group(1) == stem and e.lower() in IMAGE_EXTS:
            num.append((int(m.group(2)), os.path.join(control_dir, f)))
    return [x[1] for x in sorted(num)]


def h3_dialogue(segments):
    """whisper 转写结果 → H3 官方对白写法 <d>[Language] …</d>。segments: [(语言名, 文字)]"""
    out = []
    for lang, text in segments:
        text = (text or "").strip()
        if text:
            out.append(f"<d>[{lang}] {text}</d>")
    return " ".join(out)


LANG_NAMES = {"en": "English", "zh": "Chinese", "ja": "Japanese", "ko": "Korean", "fr": "French", "de": "German", "es": "Spanish",
              "ru": "Russian", "it": "Italian", "pt": "Portuguese", "yue": "Cantonese", "th": "Thai", "vi": "Vietnamese"}


def caption_path(img, ext=".txt"):
    return os.path.splitext(img)[0] + ext


def read_caption(img, ext=".txt"):
    p = caption_path(img, ext)
    try:
        with open(p, "r", encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return None


def write_caption(img, text, ext=".txt"):
    with open(caption_path(img, ext), "w", encoding="utf-8") as f:
        f.write((text or "").strip() + "\n" if text else "")
