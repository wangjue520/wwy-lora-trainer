# -*- coding: utf-8 -*-
"""反推 / 改写 / 翻译子进程下模型：断了接着下、不重复下，进度不超过 100%，清掉 huggingface_hub 留下的半截文件。

用本机 HTTP 服务器，不联网。运行：python -m unittest discover -s tests"""
import hashlib
import http.server
import json
import os
import re
import shutil
import sys
import tempfile
import threading
import unittest
from unittest import mock

APP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app")
sys.path.insert(0, APP)
sys.path.insert(0, os.path.join(APP, "workers"))

import downloader  # noqa: E402
import fast_download as fdl  # noqa: E402
import jobs  # noqa: E402
import netpick  # noqa: E402
import scanner  # noqa: E402
import tag_worker as tw  # noqa: E402

MB = 1 << 20
BIG = bytes(range(256)) * 4096 * 12          # 12 MB
FILES = {"config.json": b"{}", "model.bin": BIG}
REPO = "someone/Some-Model"
LEFT = os.path.join(".cache", "huggingface", "download", "x.8a163161.incomplete")


class Server(http.server.ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self):
        super().__init__(("127.0.0.1", 0), Handler)
        self.sent = 0            # 一共发出去的正文字节
        self.delay = 0           # 每 64 KB 停多久（模拟慢线路）
        self.budget = None       # 还能发多少字节，用完就断开（模拟断线）
        self.lock = threading.Lock()


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        data = FILES[self.path.rsplit("/", 1)[1]]
        m = re.match(r"bytes=(\d+)-(\d*)", self.headers.get("Range") or "")
        a, b = (int(m.group(1)), int(m.group(2) or len(data) - 1)) if m else (0, len(data) - 1)
        self.send_response(206 if m else 200)
        if m:
            self.send_header("Content-Range", f"bytes {a}-{b}/{len(data)}")
        self.send_header("Content-Length", str(b - a + 1))
        self.end_headers()
        s = self.server
        for i in range(a, b + 1, 65536):
            part = data[i:min(b + 1, i + 65536)]
            with s.lock:
                if s.budget is not None:
                    if s.budget <= 0:
                        self.close_connection = True
                        return
                    s.budget -= len(part)
                s.sent += len(part)
            if s.delay:
                threading.Event().wait(s.delay)
            try:
                self.wfile.write(part)
            except OSError:
                return


class Fetch(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.srv = Server()
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.addCleanup(self.srv.server_close)
        self.addCleanup(self.srv.shutdown)
        self.local = os.path.join(self.tmp, REPO.replace("/", "__"))
        self.events, self.logs = [], []
        base = f"http://127.0.0.1:{self.srv.server_address[1]}"
        listing = [(n, len(d), hashlib.sha256(d).hexdigest()) for n, d in FILES.items()]
        for p in (mock.patch.object(netpick, "list_repo_files_sha", return_value=listing),
                  mock.patch.object(downloader, "_sources", side_effect=lambda r, f, h, s: [fdl.Source("本机", f"{base}/{f}", proxy="")]),
                  mock.patch.object(fdl, "PIECE", MB), mock.patch.object(fdl, "SMALL", MB),
                  mock.patch.object(fdl, "PROBE_BYTES", MB), mock.patch.object(fdl, "MAX_ERRORS", 2),
                  mock.patch.object(tw, "emit", side_effect=lambda **k: self.events.append(k)),
                  mock.patch.object(tw, "log", side_effect=lambda *a: self.logs.append(" ".join(map(str, a))))):
            p.start()
            self.addCleanup(p.stop)

    def put(self, rel, data=b"x"):
        p = os.path.join(self.local, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "wb") as f:
            f.write(data)
        return p

    def test_resumes_instead_of_starting_over(self):
        self.srv.budget = 7 * MB
        with self.assertRaises(RuntimeError):
            tw.fetch(REPO, self.tmp)
        self.assertTrue(os.path.isfile(os.path.join(self.local, "model.bin.part")))
        first, self.srv.budget = self.srv.sent, None
        self.assertEqual(tw.fetch(REPO, self.tmp), self.local)
        with open(os.path.join(self.local, "model.bin"), "rb") as f:
            self.assertEqual(f.read(), BIG)
        self.assertLess(self.srv.sent - first, len(BIG))   # 第二次只下剩下的
        self.assertTrue(any("续传" in x for x in self.logs), self.logs)
        self.assertTrue(downloader.is_verified(self.local))

    def test_stop_keeps_progress_and_is_not_an_error(self):
        """下到一半点停止：断点留着，日志里不出现「出错」；再开接着下（以前卡在 99%，停一次白下一次）"""
        def run(job):
            return downloader.download_repo(job, REPO, self.local)

        def wait(job):
            for _ in range(200):
                if job.status != "running":
                    return
                threading.Event().wait(0.05)
            self.fail("作业没有结束")
        self.srv.delay = 0.05
        job = jobs.start("tag", "t", run)
        part = os.path.join(self.local, "model.bin.part")
        for _ in range(200):
            if fdl.partial_bytes(part) > 2 * MB:
                break
            threading.Event().wait(0.02)
        jobs.stop(job.id)
        wait(job)
        text = "\n".join(job.log)
        self.assertEqual(job.status, "stopped")
        self.assertIn("下次会从这里接着下", text)
        self.assertNotRegex(text, "出错|失败|Error")     # 界面按这几个词标红
        have = fdl.partial_bytes(part)
        self.assertGreater(have, 0)
        self.srv.delay, first = 0, self.srv.sent
        job = jobs.start("tag", "t", run)
        wait(job)
        self.assertEqual(job.status, "done", "\n".join(job.log))
        self.assertLessEqual(self.srv.sent - first, len(BIG) - have + 3 * MB)

    def test_program_stop_still_shows_the_reason(self):
        """API Key 不对时程序自己停下来：原因照样要显示"""
        def run(job):
            job.stop_flag = True
            raise RuntimeError("API Key 不对")
        job = jobs.start("tag", "t", run)
        for _ in range(100):
            if job.status != "running":
                break
            threading.Event().wait(0.02)
        self.assertEqual(job.error, "API Key 不对")
        self.assertTrue(any("出错：API Key 不对" in x for x in job.log))

    def test_progress_never_over_100(self):
        self.put(LEFT, b"0" * (3 * MB))   # 以前留下的半截文件不能算进进度
        with mock.patch.object(tw._DlJob, "set_progress", autospec=True,
                               side_effect=lambda s, p, text="": self.events.append({"dl": p, "text": text})):
            tw.fetch(REPO, self.tmp)
        ps = [e["dl"] for e in self.events if "dl" in e]
        self.assertTrue(ps)
        self.assertLessEqual(max(ps), 1.0)
        self.assertFalse(os.path.exists(os.path.join(self.local, LEFT)))

    def test_finished_model_needs_no_network(self):
        tw.fetch(REPO, self.tmp)
        n = self.srv.sent
        netpick.list_repo_files_sha.side_effect = AssertionError("不该联网")
        self.assertEqual(tw.fetch(REPO, self.tmp), self.local)
        self.assertEqual(self.srv.sent, n)

    def test_offline_uses_complete_files_without_mark(self):
        netpick.list_repo_files_sha.side_effect = RuntimeError("断网")
        self.put("config.json", b"{}")
        with self.assertRaises(RuntimeError):
            tw.fetch(REPO, self.tmp)
        self.put("model.safetensors.index.json", json.dumps({"weight_map": {"a": "m1.safetensors", "b": "m2.safetensors"}}).encode())
        self.put("m1.safetensors")
        with self.assertRaises(RuntimeError):
            tw.fetch(REPO, self.tmp)
        self.put("m2.safetensors")
        self.assertEqual(tw.fetch(REPO, self.tmp), self.local)

    def test_scanner_ignores_leftovers_only_when_marked(self):
        self.put("config.json", b"{}")
        self.put("model.safetensors")
        self.put(LEFT)
        self.assertFalse(scanner._vlm_complete(self.local))
        self.put(downloader.MARK, b"{}")
        self.assertTrue(scanner._vlm_complete(self.local))
        self.put("model.safetensors.part")
        self.assertFalse(scanner._vlm_complete(self.local))


class Routes(unittest.TestCase):
    def test_dead_system_proxy_is_not_followed(self):
        """梯子关了、系统代理设置还留着：没有能用的代理时明确走直连"""
        with mock.patch.object(netpick, "routes", lambda: [("直连", None)]):
            self.assertEqual({s.proxy for s in downloader._sources("a/b", "c.bin")}, {""})
        with mock.patch.object(netpick, "routes", lambda: [("直连", None), ("x", "http://127.0.0.1:7890")]):
            self.assertIn("http://127.0.0.1:7890", {s.proxy for s in downloader._sources("a/b", "c.bin")})

    def test_upper_case_caption_ext(self):
        import server
        with tempfile.TemporaryDirectory() as d:
            open(os.path.join(d, "1.txt"), "w").close()
            self.assertEqual(len(server._fs_list({"path": d, "exts": [".TXT"]})["files"]), 1)


class WD14Cache(unittest.TestCase):
    repo = "SmilingWolf/wd-eva02-large-tagger-v3"
    name = "wd-eva02-large-tagger-v3"
    files = ["model.onnx", "selected_tags.csv"]

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)
        self.shared = os.path.join(self.tmp, "launcher", self.name)
        self.models = os.path.join(self.tmp, "taggers")
        self.own = os.path.join(self.models, self.repo.replace("/", "__"))
        self.job = mock.Mock(stop_flag=False)

    def put_model(self, directory):
        os.makedirs(directory)
        for f in self.files:
            with open(os.path.join(directory, f), "wb") as stream:
                stream.write(b"test")

    def test_permission_error_falls_back_and_reuses_verified_local_model(self):
        def download(job, repo, directory, files):
            if directory == self.shared:
                raise PermissionError(13, "拒绝访问", directory)
            self.put_model(directory)
            with open(os.path.join(directory, downloader.MARK), "w", encoding="utf-8") as stream:
                json.dump({"v": downloader.MARK_VERSION}, stream)
            return directory

        with mock.patch.object(downloader, "download_repo", side_effect=download) as fetch:
            for _ in range(2):
                self.assertEqual(downloader.fetch_wd14(self.job, self.repo, self.models,
                                                      launcher_dir=os.path.dirname(self.shared)), self.own)
        self.assertEqual(fetch.call_args_list, [mock.call(self.job, self.repo, d, self.files)
                                                for d in (self.shared, self.own)])

    def test_reuses_complete_launcher_model_without_downloading(self):
        self.put_model(self.shared)
        with mock.patch.object(downloader, "download_repo") as fetch:
            self.assertEqual(downloader.fetch_wd14(self.job, self.repo, self.models, {self.name: self.shared}), self.shared)
            fetch.assert_not_called()

    def test_network_failure_does_not_change_download_directory(self):
        with mock.patch.object(downloader, "download_repo", side_effect=RuntimeError("断网")) as fetch:
            with self.assertRaisesRegex(RuntimeError, "断网"):
                downloader.fetch_wd14(self.job, self.repo, self.models, launcher_dir=os.path.dirname(self.shared))
            fetch.assert_called_once_with(self.job, self.repo, self.shared, self.files)


if __name__ == "__main__":
    unittest.main()
