"""反推主流程（读图线程 → 生成 → 写标签文件）：模型用假的，四种情况都要真的跑完。
0.1.8 删 import threading 时漏了这里，所有本地反推一开始就 NameError，当时没有测试走到这一步。"""
import contextlib
import io
import json
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (os.path.join(ROOT, "app"), os.path.join(ROOT, "app", "workers")):
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    from PIL import Image
except ImportError:
    Image = None

import captionutil as cu  # noqa: E402
import tagging  # noqa: E402
import tag_worker as tw   # noqa: E402


class FakeWD:
    def __init__(self, cfg, models_dir):
        pass

    def __call__(self, img):
        return ["1girl", "solo"]


class FakeVLM:
    bs = 2

    def __init__(self, cfg, models_dir):
        pass

    def prep(self, img):
        return img.size

    def batch(self, imgs, tags):
        return ["A girl stands."] * len(imgs)


@unittest.skipIf(Image is None, "没有 Pillow")
class TagFlow(unittest.TestCase):
    def run_mode(self, mode, broken=False):
        with tempfile.TemporaryDirectory() as d:
            files = []
            for i in range(3):
                f = os.path.join(d, f"{i}.png")
                Image.new("RGB", (32, 32)).save(f)
                files.append(f)
            if broken:
                with open(files[1], "wb") as f:
                    f.write(b"not an image")
            cf = os.path.join(d, "cfg.json")
            with open(cf, "w", encoding="utf-8") as f:
                json.dump({"files": files, "mode": mode, "models_dir": d, "out": {"ext": ".txt"}}, f)
            torch = types.SimpleNamespace(cuda=types.SimpleNamespace(OutOfMemoryError=MemoryError, empty_cache=lambda: None))
            buf = io.StringIO()
            with mock.patch.object(tw, "WD14", FakeWD), mock.patch.object(tw, "VLM", FakeVLM), \
                    mock.patch.object(tw, "apply_vram_limit", lambda: None), mock.patch.dict(sys.modules, torch=torch), \
                    mock.patch.object(sys, "argv", ["tag_worker.py", cf]), contextlib.redirect_stdout(buf):
                tw.main()
            events = [json.loads(x[2:]) for x in buf.getvalue().splitlines() if x.startswith("@@")]
            return events, [cu.read_caption(f, ".txt") for f in files]

    def test_all_modes_write_captions(self):
        for mode, want in (("wd14", ["1girl"]), ("vlm", ["A girl stands"]), ("hybrid", ["1girl", "A girl stands"])):
            with self.subTest(mode=mode):
                events, caps = self.run_mode(mode)
                self.assertEqual((events[-1]["stage"], events[-1]["done"]), ("done", 3))
                for c in caps:
                    for w in want:
                        self.assertIn(w, c or "")

    def test_broken_image_does_not_stop_the_rest(self):
        events, caps = self.run_mode("wd14", broken=True)
        self.assertEqual(events[-1]["done"], 2)
        self.assertTrue(caps[0] and caps[2] and not caps[1])

    def test_permission_error_leaves_image_available_for_resume(self):
        with tempfile.TemporaryDirectory() as d:
            ok, denied = [os.path.join(d, name) for name in ("ok.png", "denied.png")]
            cfg = {"dataset_dir": d, "mode": "wd14", "out": {"ext": ".txt"}}
            job = mock.Mock(id="permission-check", stop_flag=False, status="failed")

            def run_cmd(cmd, *, cwd, env, parse):
                outcomes = [{"file": ok, "caption": "solo"},
                            {"file": denied, "error": "无权写入 denied.txt", "permission_denied": True}]
                for i, outcome in enumerate(outcomes, 1):
                    parse("@@" + json.dumps(dict(outcome, i=i, n=2)))
                return 0

            job.run_cmd.side_effect = run_cmd
            handled = set()
            with mock.patch.object(tagging.paths, "DATA", d), \
                    mock.patch.object(tagging.paths, "env_python", return_value="python"), \
                    mock.patch.object(tagging, "RESUME", os.path.join(d, "resume.json")), \
                    mock.patch.object(tagging, "_prefetch"):
                with self.assertRaisesRegex(RuntimeError, "1 个文件.*权限"):
                    tagging._run_local(job, cfg, [ok, denied], handled, 0)
                tagging._save_resume(job, cfg, [ok, denied], handled, 0)
                resume = tagging.resume_info(full=True)
                self.assertEqual(resume["files"], [denied])
                self.assertEqual(resume["base"], 1)


if __name__ == "__main__":
    unittest.main()
