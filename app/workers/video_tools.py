# -*- coding: utf-8 -*-
"""视频训练集工具（在训练环境里运行）：

  check  检查每个视频：时长、帧率、分辨率、有没有音轨、时间戳乱不乱、音画起点差多少
  fix    统一转成 24 fps 恒定帧率（H3 按 24 fps 训练），修音频时间戳（aresample async），标签一起复制
  split  切片：按镜头切换切，或者按固定时长切（片段帧数对齐到 17n+5，H3 要求），每段复制一份标签

用法：python video_tools.py <cfg.json>   cfg = {mode, files, out_dir, seconds, scene, min_seconds, ext}
每处理完一个视频输出一行 @@{json}，界面进程据此更新进度。ffmpeg 用 imageio-ffmpeg 带的（训练环境里装），没有再找系统的。"""
import json
import os
import re
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
NO_WINDOW = 0x08000000 if os.name == "nt" else 0


def emit(**kw):
    print("@@" + json.dumps(kw, ensure_ascii=False), flush=True)


def ffmpeg():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:  # noqa: BLE001
        return shutil.which("ffmpeg")


def check(path):
    """返回 {duration, fps, width, height, audio, problems: [中文说明]}。"""
    import av
    res = {"problems": []}
    with av.open(path) as c:
        v = next((s for s in c.streams if s.type == "video"), None)
        a = next((s for s in c.streams if s.type == "audio"), None)
        if v is None:
            return {"problems": ["没有视频画面"]}
        res["duration"] = round(float(c.duration / 1e6), 2) if c.duration else 0
        res["fps"] = round(float(v.average_rate or 0), 3)
        res["width"], res["height"] = v.codec_context.width, v.codec_context.height
        res["audio"] = a is not None
        # 时间戳：抽前 300 帧看是否单调、间隔是否均匀（可变帧率）
        ts, back = [], 0
        for i, fr in enumerate(c.decode(v)):
            if fr.time is not None:
                if ts and fr.time + 1e-6 < ts[-1]:
                    back += 1
                ts.append(fr.time)
            if i >= 300:
                break
        if back:
            res["problems"].append(f"画面时间戳有 {back} 处倒退（拼接过的视频），训练时可能报错")
        if len(ts) > 10:
            d = [b - a2 for a2, b in zip(ts, ts[1:]) if b > a2]
            if d and max(d) > 2.5 * (sum(d) / len(d)):
                res["problems"].append("可变帧率（帧间隔不均匀）")
        v0 = v.start_time * v.time_base if v.start_time is not None else 0
        if a is not None and a.start_time is not None:
            off = float(a.start_time * a.time_base - v0)
            res["av_offset"] = round(off, 3)
            if abs(off) > 0.025:
                res["problems"].append(f"音频比画面{'晚' if off > 0 else '早'} {abs(off) * 1000:.0f} ms 开始")
    if res["fps"] and abs(res["fps"] - 24) > 0.01:
        res["problems"].append(f"帧率 {res['fps']:g}，不是 24 fps（训练时会按时间戳换算，建议先统一转换）")
    if res.get("duration", 0) < 124 / 24 - 0.02:
        res["problems"].append(f"只有 {res.get('duration', 0)} 秒，比 H3 最短的 5.17 秒（124 帧）还短")
    if res["width"] % 32 or res["height"] % 32:
        res["problems"].append("宽高不是 32 的倍数（训练时会自动裁剪，不影响）")
    return res


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", creationflags=NO_WINDOW)
    if r.returncode != 0:
        raise RuntimeError((r.stderr or r.stdout or "")[-600:])
    return r


def scene_cuts(ff, path, thr=0.3):
    """用 ffmpeg 的 scdet 找镜头切换的时间点。"""
    r = subprocess.run([ff, "-hide_banner", "-i", path, "-vf", f"scdet=threshold={thr * 100:g}", "-an", "-f", "null", "-"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace", creationflags=NO_WINDOW)
    return sorted({float(m.group(1)) for m in re.finditer(r"lavfi\.scd\.time:\s*([\d.]+)", r.stderr or "")})


def copy_caption(src, dst, ext):
    c = os.path.splitext(src)[0] + ext
    if os.path.isfile(c):
        shutil.copy2(c, os.path.splitext(dst)[0] + ext)


def main():
    cfg = json.load(open(sys.argv[1], encoding="utf-8"))
    mode, files, out = cfg["mode"], cfg["files"], cfg.get("out_dir") or ""
    ext = cfg.get("ext") or ".txt"
    ff = ffmpeg() if mode != "check" else None
    if mode != "check" and not ff:
        raise SystemExit("找不到 ffmpeg（训练环境里没有 imageio-ffmpeg，系统里也没装 ffmpeg）")
    if out:
        os.makedirs(out, exist_ok=True)
    n = len(files)
    for i, f in enumerate(files):
        name = os.path.splitext(os.path.basename(f))[0]
        try:
            if mode == "check":
                emit(i=i + 1, n=n, file=f, info=check(f))
                continue
            enc = ["-c:v", "libx264", "-crf", "16", "-preset", "medium", "-pix_fmt", "yuv420p",
                   "-c:a", "aac", "-b:a", "192k", "-af", "aresample=async=1:min_hard_comp=0.001", "-fps_mode", "cfr"]
            if mode == "fix":
                dst = os.path.join(out, name + ".mp4")
                run([ff, "-v", "error", "-y", "-i", f, "-vf", "fps=24"] + enc + [dst])
                copy_caption(f, dst, ext)
                emit(i=i + 1, n=n, file=f, made=[dst])
            elif mode == "split":
                info = check(f)
                dur = info.get("duration") or 0
                seg = float(cfg.get("seconds") or 5.2)
                frames = max(124, int(round(seg * 24 - 5) / 17) * 17 + 5)   # 对齐到 17n+5
                seg = frames / 24
                min_s = float(cfg.get("min_seconds") or seg)
                starts = []
                if cfg.get("scene"):
                    cuts = [0.0] + scene_cuts(ff, f, float(cfg.get("scene_threshold") or 0.3)) + [dur]
                    for a2, b in zip(cuts, cuts[1:]):   # 每个镜头里按段长切，不够长的镜头丢掉
                        t = a2
                        while b - t >= min_s - 1e-3:
                            starts.append(t)
                            t += seg
                else:
                    t = 0.0
                    while dur - t >= min_s - 1e-3:
                        starts.append(t)
                        t += seg
                made = []
                for k, s in enumerate(starts):
                    dst = os.path.join(out, f"{name}_{k:03d}.mp4")
                    run([ff, "-v", "error", "-y", "-ss", f"{s:.3f}", "-i", f, "-t", f"{seg + 0.05:.3f}", "-vf", "fps=24"] + enc + [dst])
                    copy_caption(f, dst, ext)
                    made.append(dst)
                emit(i=i + 1, n=n, file=f, made=made, note=f"{len(made)} 段，每段 {frames} 帧（{seg:.2f} 秒）")
        except Exception as e:  # noqa: BLE001
            emit(i=i + 1, n=n, file=f, error=str(e)[-400:])
    emit(stage="done")


if __name__ == "__main__":
    main()
