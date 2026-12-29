# -*- coding: utf-8 -*-
"""导出训练集确认过的「用 LoRA 时写」标签。"""
import json
import os
import shutil
import struct
from uuid import uuid4

from captionutil import norm_tag
from safetensors_meta import read_header


def selected_metadata(metadata, info):
    main = (info.get("main") or "").strip()
    prompt = (info.get("prompt") or "").strip()
    if not main or not prompt:
        return None
    main_keys = {norm_tag(word) for word in main.split(",")}
    selected = {}
    for word in prompt.split(","):
        word = word.strip()
        if word:
            selected.setdefault(norm_tag(word), word)

    result = dict(metadata, **{
        "modelspec.description": prompt,
        "modelspec.trigger_phrase": main,
        "wwy_tag_groups": json.dumps([{
            "name": "默认", "trigger": main,
            "tags": [word for key, word in selected.items() if key not in main_keys],
        }], ensure_ascii=False),
    })
    if "ss_tag_frequency" in metadata:
        try:
            frequency = json.loads(metadata["ss_tag_frequency"])
        except (ValueError, TypeError):
            frequency = {}
        filtered = {}
        if isinstance(frequency, dict):
            for subset, words in frequency.items():
                if not isinstance(words, dict):
                    continue
                counts = {}
                for word, count in words.items():
                    key = norm_tag(word)
                    if key in selected and type(count) is int:
                        counts[key] = counts.get(key, 0) + count
                if counts:
                    filtered[subset] = {word: counts[key] for key, word in selected.items() if key in counts}
        result["ss_tag_frequency"] = json.dumps(filtered, ensure_ascii=False)
    return result


def apply_to_file(path, info):
    """只替换文件头中的标签元数据，原样复制张量区。"""
    header, error = read_header(path)
    if error:
        raise ValueError(error)
    before = header.get("__metadata__", {})
    metadata = selected_metadata(before, info)
    if metadata is None or metadata == before:
        return False

    header["__metadata__"] = metadata
    raw = json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    temp = os.fspath(path) + f".{uuid4().hex}.tmp"
    st = os.stat(path)
    try:
        with open(path, "rb") as src, open(temp, "xb") as dst:
            original_size = struct.unpack("<Q", src.read(8))[0]
            src.seek(8 + original_size)
            size = max(original_size, len(raw) + (-len(raw) % 8))
            dst.write(struct.pack("<Q", size))
            dst.write(raw.ljust(size, b" "))
            shutil.copyfileobj(src, dst, length=8 * 1024 * 1024)
        shutil.copymode(path, temp)
        os.utime(temp, ns=(st.st_atime_ns, st.st_mtime_ns))
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)
    return True
