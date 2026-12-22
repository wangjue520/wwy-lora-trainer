# -*- coding: utf-8 -*-
"""视频 / 编辑配对反推用到的读取与模型（在训练环境里运行，由 tag_worker 调用）。

- 视频抽帧、取音轨：PyAV（训练环境自带），不依赖系统 ffmpeg
- 对白转写：faster-whisper
- 看画面 + 听声音：Qwen2.5-Omni / Qwen3-Omni（4bit 加载）"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import captionutil as cu   # noqa: E402

MAX_FRAME_PIXELS = 448 * 448     # 每帧缩到这个面积以内：Qwen-VL 系按像素切视觉 token，帧多了显存涨得很快


def probe(path):
    """{duration, fps, frames, width, height, audio}，读不出来抛异常。"""
    import av
    with av.open(path) as c:
        v = next((s for s in c.streams if s.type == "video"), None)
        a = next((s for s in c.streams if s.type == "audio"), None)
        if v is None:
            raise RuntimeError("文件里没有视频流")
        dur = float(c.duration / 1e6) if c.duration else (float(v.duration * v.time_base) if v.duration else 0.0)
        fps = float(v.average_rate or v.guessed_rate or 0) or 24.0
        return {"duration": dur, "fps": fps, "frames": int(v.frames or round(dur * fps)), "width": v.codec_context.width,
                "height": v.codec_context.height, "audio": a is not None}


def frames(path, fps=2.0, max_frames=32, max_pixels=MAX_FRAME_PIXELS):
    """按 fps 均匀抽帧（最多 max_frames 帧，超出就把间隔拉大），返回 (PIL 帧列表, 实际抽帧 fps, 时长)。"""
    import av
    from PIL import Image
    info = probe(path)
    dur = max(0.1, info["duration"])
    n = max(2, min(max_frames, int(round(dur * fps))))
    want = [dur * (i + 0.5) / n for i in range(n)]
    out, k = [], 0
    with av.open(path) as c:
        v = c.streams.video[0]
        v.thread_type = "AUTO"
        for fr in c.decode(v):
            if fr.time is None:
                continue
            while k < n and fr.time >= want[k]:
                img = fr.to_image().convert("RGB")
                if img.width * img.height > max_pixels:
                    s = (max_pixels / (img.width * img.height)) ** 0.5
                    img = img.resize((max(28, int(img.width * s)) // 28 * 28, max(28, int(img.height * s)) // 28 * 28), Image.BICUBIC)
                out.append(img)
                k += 1
            if k >= n:
                break
    if not out:
        raise RuntimeError("视频解码不出画面")
    return out, n / dur, dur


def audio(path, sr=16000, max_sec=None):
    """视频的音轨（或同名 wav 等）→ 单声道 float32；没有声音返回 None。"""
    import av
    stem = os.path.splitext(path)[0]
    src = next((stem + e for e in (".wav", ".flac", ".mp3", ".m4a", ".aac", ".ogg", ".opus") if os.path.isfile(stem + e)), path)
    try:
        with av.open(src) as c:
            a = next((s for s in c.streams if s.type == "audio"), None)
            if a is None:
                return None
            rs = av.AudioResampler(format="flt", layout="mono", rate=sr)
            chunks = []
            for fr in c.decode(a):
                for o in rs.resample(fr):
                    chunks.append(o.to_ndarray().reshape(-1))
            for o in rs.resample(None):
                chunks.append(o.to_ndarray().reshape(-1))
    except Exception:  # noqa: BLE001
        return None
    if not chunks:
        return None
    x = np.concatenate(chunks).astype(np.float32)
    if max_sec:
        x = x[: int(sr * max_sec)]
    return x if np.abs(x).max() > 1e-4 else None   # 整段静音当没有声音


class Whisper:
    """对白转写：返回 [(语言名, 文字)]。只要人声，静音 / 纯音乐返回空。"""

    def __init__(self, cfg, models_dir, fetch):
        info = cu.WHISPER_MODELS.get(cfg.get("whisper_model") or "large-v3-turbo") or cu.WHISPER_MODELS["large-v3-turbo"]
        d = fetch(info["repo"], models_dir)
        import torch   # noqa: F401  先导入 torch：ctranslate2 用它带的 cuBLAS / cuDNN
        from faster_whisper import WhisperModel
        try:
            self.m = WhisperModel(d, device="cuda", compute_type="float16")
        except Exception:  # noqa: BLE001
            self.m = WhisperModel(d, device="cpu", compute_type="int8")
        self.lang = (cfg.get("whisper_lang") or "").strip() or None

    def __call__(self, wav):
        if wav is None:
            return []
        segs, info = self.m.transcribe(wav, language=self.lang, vad_filter=True, beam_size=5, condition_on_previous_text=False)
        text = " ".join(s.text.strip() for s in segs if s.no_speech_prob < 0.6 and s.avg_logprob > -1.0).strip()
        if not text or info.language_probability < 0.5 and not self.lang:
            return []
        return [(cu.LANG_NAMES.get(info.language, info.language.capitalize()), text)]

    def close(self):
        del self.m


class Omni:
    """Qwen2.5-Omni / Qwen3-Omni：一次看完画面、听完声音写描述。用 4bit 加载（bitsandbytes），24 GB 显卡放得下。"""

    def __init__(self, cfg, models_dir, fetch, emit, log):
        import torch
        import transformers
        key = cfg.get("omni_model") or "qwen25omni7b"
        info = cu.OMNI_MODELS[key]
        self.key = key
        d = fetch(info["repo"], models_dir)
        emit(stage="load", text="加载全模态模型到显卡（4bit）…")
        q = cfg.get("quant") or "auto"
        kw = {"dtype": torch.bfloat16, "device_map": "cuda"}
        if key == "qwen3omni30b":
            # Qwen3-Omni 的 MoE 专家是融合参数（nn.Parameter），bitsandbytes 量化不了：bf16 约 62 GB，
            # 显存放不下的部分自动放到内存（device_map=auto），24 GB 显卡能跑但很慢
            free = torch.cuda.mem_get_info()[0] / 2 ** 30
            kw = {"dtype": torch.bfloat16, "device_map": "auto",
                  "max_memory": {0: f"{max(4, int(free - 5))}GiB", "cpu": "60GiB"}}
            if free < 60:
                log(f"显存只有 {free:.0f} GB，Qwen3-Omni（bf16 约 62 GB）放不下的部分会放到内存里，速度会慢很多")
        elif q == "auto" and torch.cuda.mem_get_info()[0] / 2 ** 30 >= 20:
            pass   # 7B bf16 约 16 GB：显存够就不量化（实测 4bit 听不清人声，会说「没有声音」）
        elif q in ("auto", "4bit"):
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type="nf4",
                                                           llm_int8_skip_modules=["audio_tower", "visual", "lm_head", "talker", "token2wav", "code2wav"])
        elif q == "8bit":
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True, llm_int8_skip_modules=["audio_tower", "visual", "lm_head"])
        cls = getattr(transformers, info["cls"])
        # 只加载 thinker（听 / 看 + 写字），不要说话的 talker / token2wav（也就不需要 spk_dict.pt）
        self.model = cls.from_pretrained(d, **kw).eval()
        self.proc = getattr(transformers, info["proc"]).from_pretrained(d)
        self.torch = torch
        self.cfg = cfg
        self.log = log
        log(f"全模态模型已加载：{info['repo']}")

    def __call__(self, path, prompt, max_tokens=512):
        torch = self.torch
        fr, fps, dur = frames(path, fps=float(self.cfg.get("video_fps") or 2.0), max_frames=int(self.cfg.get("max_frames") or 32))
        wav = audio(path)
        system = ("You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of perceiving auditory and visual inputs, "
                  "as well as generating text and speech.") if self.key == "qwen25omni7b" else "You are a helpful video captioner."
        content = [{"type": "video", "video": "x"}]
        if wav is not None:
            content.append({"type": "audio", "audio": "x"})
        content.append({"type": "text", "text": prompt + ("" if wav is not None else " (This clip has no audio track: write 'sound: silence'.)")})
        msgs = [{"role": "system", "content": [{"type": "text", "text": system}]}, {"role": "user", "content": content}]
        text = self.proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        vid = np.stack([np.asarray(f) for f in fr]).transpose(0, 3, 1, 2)   # T,C,H,W
        kw = dict(text=[text], videos=[vid], return_tensors="pt", padding=True)
        if wav is not None:
            kw["audio"] = [wav]
        try:
            inputs = self.proc(**kw, fps=float(fps), do_sample_frames=False)
        except Exception as e:  # noqa: BLE001  不同版本的处理器参数不一样：退回默认（按 2 fps 算时间）
            self.log(f"（处理器不接受 fps 参数，用默认值：{str(e)[:120]}）")
            inputs = self.proc(**kw)
        inputs = inputs.to(self.model.device)
        for k, v in list(inputs.items()):
            if hasattr(v, "dtype") and v.dtype == torch.float32 and k not in ("input_features",):
                inputs[k] = v.to(torch.bfloat16)
        if "input_features" in inputs:
            inputs["input_features"] = inputs["input_features"].to(torch.bfloat16)
        with torch.no_grad():
            tok = getattr(self.proc, "tokenizer", self.proc)
            eos = [i for i in (tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>"), tok.eos_token_id)
                   if isinstance(i, int) and i >= 0]
            gk = dict(max_new_tokens=max_tokens, do_sample=False, repetition_penalty=1.05, eos_token_id=sorted(set(eos)))
            out = self.model.generate(**inputs, **gk)
        seq = out.sequences if hasattr(out, "sequences") else (out[0] if isinstance(out, tuple) else out)
        res = self.proc.batch_decode(seq[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        del inputs
        torch.cuda.empty_cache()
        res = (res.split("</think>", 1)[1] if "</think>" in res else res).strip()
        # 聊天模型爱在最后反问一句（「你觉得这段舞怎么样？」）：去掉结尾的问句
        import re as _re
        parts = _re.split(r"(?<=[.!?。！？])\s+", res)
        while len(parts) > 1 and parts[-1].rstrip().endswith(("?", "？")):
            parts.pop()
        return " ".join(parts).strip()
