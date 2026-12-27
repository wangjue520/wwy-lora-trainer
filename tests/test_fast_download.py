"""
（和 app/fast_download.py 一样，启动器、训练器两个仓库里是同一份，改了一边要复制到另一边）
分段下载：挑最快的线路、多连接、续传、低速换线、线路出错换线、校验。
用本机起的小 HTTP 服务模拟各条线路（支持 Range，可以限速 / 出错 / 给不一样的文件）。
运行：python -m unittest discover -s tests -p "test_fast_download.py"
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "app"))
import hashlib
import json
import os
import random
import re
import shutil
import tempfile
import threading
import time
import unittest
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

import fast_download as fdl  # noqa: E402

DATA = random.Random(7).randbytes(3 * 1024 * 1024 + 12345)
MB = 1024 * 1024
SHA = hashlib.sha256(DATA).hexdigest()


class _Server:
    """每条线路一个路径：/<名字>。routes[名字] = {"bps": 限速, "data": 内容, "range": 支持分段, "fail": 出错次数, "slow_after": 下了多少字节后变慢,
    "drop": 每条连接发这么多字节就断开, "late": 不是从头下时等几秒才给数据}"""

    def __init__(self):
        self.routes = {}
        self.hits = {}
        self.proxied = 0
        self.auth = {}
        srv = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                name = self.path.strip("/")
                if "://" in self.path:      # 当代理用时收到的是完整地址
                    srv.proxied += 1
                    name = self.path.rsplit("/", 1)[1]
                r = srv.routes.get(name)
                srv.auth[name] = self.headers.get("Authorization")
                if r and r.get("to"):
                    self.send_response(302)
                    self.send_header("Location", r["to"])
                    self.end_headers()
                    return
                srv.hits[name] = srv.hits.get(name, 0) + 1
                if r is None:
                    self.send_error(404)
                    return
                if r.get("fail", 0) > 0:
                    r["fail"] -= 1
                    self.send_error(503)
                    return
                data = r.get("data", DATA)
                m = re.match(r"bytes=(\d+)-(\d*)", self.headers.get("Range", ""))
                if m and r.get("range", True):
                    a = int(m.group(1))
                    b = min(int(m.group(2)) if m.group(2) else len(data) - 1, len(data) - 1)
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {a}-{b}/{len(data)}")
                else:
                    a, b = 0, len(data) - 1
                    self.send_response(200)
                if r.get("cut"):          # 说好发这么多，发一半就断
                    b = a + (b - a) // 2
                    self.send_header("Content-Length", str((b - a) * 2))
                else:
                    self.send_header("Content-Length", str(b - a + 1))
                self.end_headers()
                pos = a
                try:
                    if a and r.get("late"):
                        time.sleep(r["late"])
                    end = b if r.get("drop") is None else min(b, a + r["drop"] - 1)
                    while pos <= end:
                        n = min(32 * 1024, end - pos + 1)
                        self.wfile.write(data[pos:pos + n])
                        pos += n
                        bps = r.get("bps")
                        total = srv.served(name, n)
                        if r.get("slow_after") is not None and total > r["slow_after"]:
                            bps = r.get("slow_bps", 64 * 1024)
                        if bps:
                            time.sleep(n / bps)
                except (ConnectionError, OSError):
                    pass

        self.counts = {}
        self.lock = threading.Lock()
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.httpd.daemon_threads = True
        self.port = self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def served(self, name, n):
        with self.lock:
            self.counts[name] = self.counts.get(name, 0) + n
            return self.counts[name]

    def src(self, name):
        return fdl.Source(name, f"http://127.0.0.1:{self.port}/{name}")

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


class FastDownloadTest(unittest.TestCase):
    def setUp(self):
        self.srv = _Server()
        self.addCleanup(self.srv.close)
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.logs = []
        self.real_progress_min = fdl.PROGRESS_MIN
        for k, v in {"PIECE": 256 * 1024, "STEAL_MIN": 128 * 1024, "PROBE_SECONDS": 0.4,
                     "PROBE_BYTES": 512 * 1024, "READ_TIMEOUT": 3, "SAVE_EVERY": 0.2,
                     "PROGRESS_MIN": 64 * 1024, "SLOW_WINDOW": 1.5, "RECHECK_COOLDOWN": 3.0, "SLOW_FLOOR": 0}.items():
            p = mock.patch.object(fdl, k, v)
            p.start()
            self.addCleanup(p.stop)

    def run_dl(self, names, **kw):
        kw.setdefault("size", len(DATA))
        kw.setdefault("sha256", SHA)
        return fdl.download([self.srv.src(n) for n in names], self.dir, "model.safetensors",
                            log_cb=self.logs.append, **kw)

    def read(self, path):
        with open(path, "rb") as f:
            return f.read()

    def test_picks_fastest_and_verifies(self):
        self.srv.routes = {"slow": {"bps": 300 * 1024}, "fast": {"bps": 8 * 1024 * 1024}}
        path, ok = self.run_dl(["slow", "fast"])
        self.assertTrue(ok)
        self.assertEqual(self.read(path), DATA)
        self.assertIn("用 fast", "\n".join(self.logs))
        self.assertFalse(os.path.exists(path + ".part"))
        self.assertFalse(os.path.exists(path + ".part.json"))

    def test_uses_several_connections(self):
        self.srv.routes = {"a": {"bps": 2 * 1024 * 1024}}
        self.run_dl(["a"], threads=6)
        # 1 次测速 + 13 块（3MB / 256KB），多连接并行
        self.assertGreaterEqual(self.srv.hits["a"], 13)
        self.assertIn("6 个连接", "\n".join(self.logs))

    def test_skips_sources_without_range_or_wrong_size(self):
        other = DATA[:-1] + b"x" + b"y"
        self.srv.routes = {"norange": {"range": False}, "wrong": {"data": other}, "good": {}}
        path, ok = self.run_dl(["norange", "wrong", "good"])
        self.assertTrue(ok)
        text = "\n".join(self.logs)
        self.assertIn("norange（不支持分段下载）", text)
        self.assertIn("wrong（文件大小不一致", text)

    def test_no_usable_source_raises(self):
        self.srv.routes = {"norange": {"range": False}}
        with self.assertRaises(fdl.DownloadError):
            self.run_dl(["norange", "missing"])

    def test_hash_mismatch_goes_broken(self):
        self.srv.routes = {"a": {}}
        path, ok = self.run_dl(["a"], sha256="0" * 64)
        self.assertFalse(ok)
        self.assertTrue(path.endswith(".broken"))
        self.assertFalse(os.path.exists(os.path.join(self.dir, "model.safetensors")))

    def test_no_sha_still_checks_size(self):
        self.srv.routes = {"a": {}}
        path, ok = self.run_dl(["a"], sha256=None)
        self.assertIsNone(ok)
        self.assertEqual(self.read(path), DATA)

    def test_resume_from_saved_state(self):
        """取消后 .part + 进度记录留着；再下只下没下完的部分"""
        self.srv.routes = {"a": {"bps": 256 * 1024}}
        stop = threading.Event()
        threading.Timer(1.5, stop.set).start()
        with self.assertRaises(fdl.DownloadError) as cm:
            self.run_dl(["a"], cancel_flag=stop.is_set, threads=4)
        self.assertIn("取消", str(cm.exception))
        part = os.path.join(self.dir, "model.safetensors.part")
        have = fdl.partial_bytes(part)
        self.assertGreater(have, 0)
        self.assertLess(have, len(DATA))
        self.srv.routes = {"a": {}}
        before = self.srv.counts.get("a", 0)
        path, ok = self.run_dl(["a"])
        self.assertTrue(ok)
        self.assertEqual(self.read(path), DATA)
        fetched = self.srv.counts["a"] - before - fdl.PROBE_BYTES
        self.assertLess(fetched, len(DATA) - have + 4 * fdl.PIECE)

    def test_resume_old_single_thread_part(self):
        """老版本单线程下了一半的 .part：前面的字节直接用"""
        part = os.path.join(self.dir, "model.safetensors.part")
        with open(part, "wb") as f:
            f.write(DATA[:2 * 1024 * 1024])
        self.assertEqual(fdl.partial_bytes(part), 2 * 1024 * 1024)
        self.srv.routes = {"a": {}}
        path, ok = self.run_dl(["a"])
        self.assertTrue(ok)
        # 多留半兆：服务器数的是发出去的，测速停下时缓冲区里还会多发一截（电脑忙时更多）
        self.assertLess(self.srv.counts["a"], len(DATA) - 2 * MB + fdl.PROBE_BYTES + fdl.PIECE + MB // 2)

    def test_full_size_part_without_record_is_not_trusted(self):
        """老版本先占好位置再下：断了会留下一个大小正好、里面是空的文件。没有 sha256 核对不出来，就重新下"""
        part = os.path.join(self.dir, "model.safetensors.part")
        with open(part, "wb") as f:
            f.write(bytes(len(DATA)))
        self.srv.routes = {"a": {}}
        path, _ = self.run_dl(["a"], sha256=None)
        self.assertTrue(self.read(path) == DATA)

    def test_locked_target_keeps_the_record(self):
        """下完改名时旧文件正被占用：断点记录留着，下次不用重下"""
        self.srv.routes = {"a": {}}
        real, part = os.replace, os.path.join(self.dir, "model.safetensors.part")

        def locked(a, b):
            if a == part:
                raise PermissionError("被占用")
            return real(a, b)
        with mock.patch.object(fdl.os, "replace", locked), self.assertRaises((OSError, fdl.DownloadError)):
            self.run_dl(["a"], sha256=None)
        before = self.srv.counts["a"]
        path, _ = self.run_dl(["a"], sha256=None)
        self.assertTrue(self.read(path) == DATA)
        self.assertLess(self.srv.counts["a"] - before, len(DATA) // 2)

    def test_never_asks_for_compressed_content(self):
        seen = []
        src = fdl.Source("a", "http://127.0.0.1:9/x", proxy="")
        c = fdl._Client()
        if fdl.requests is None:
            with mock.patch.object(fdl.urllib.request, "Request", side_effect=lambda u, headers: seen.append(headers) or 1 / 0):
                with self.assertRaises(ZeroDivisionError), c.get(src, {}, 1, 1):
                    pass
        else:
            with mock.patch.object(fdl.requests.Session, "get", side_effect=lambda u, headers, **k: seen.append(headers) or 1 / 0):
                with self.assertRaises(ZeroDivisionError), c.get(src, {}, 1, 1):
                    pass
        self.assertEqual(seen[0]["Accept-Encoding"], "identity")

    def test_to_sequential_keeps_contiguous_prefix(self):
        part = os.path.join(self.dir, "x.part")
        with open(part, "wb") as f:
            f.write(b"a" * 1000)
        with open(part + ".json", "w", encoding="utf-8") as f:
            json.dump({"size": 1000, "todo": [[600, 700], [300, 400]]}, f)
        self.assertEqual(fdl.partial_bytes(part), 800)
        fdl.to_sequential(part)
        self.assertEqual(os.path.getsize(part), 300)
        self.assertFalse(os.path.exists(part + ".json"))

    def test_switches_when_source_keeps_failing(self):
        self.srv.routes = {"flaky": {"bps": 8 * 1024 * 1024}, "backup": {"bps": 1024 * 1024}}
        # 测速过了以后开始一直出错
        orig = fdl.probe

        def probe_then_break(*a, **kw):
            res = orig(*a, **kw)
            self.srv.routes["flaky"]["fail"] = 10 ** 6
            return res

        real_sleep = time.sleep
        with mock.patch.object(fdl, "probe", side_effect=probe_then_break), \
                mock.patch.object(fdl.time, "sleep", side_effect=lambda s: real_sleep(min(s, 0.25))):
            path, ok = self.run_dl(["flaky", "backup"])
        self.assertTrue(ok)
        text = "\n".join(self.logs)
        self.assertIn("flaky 连续出错", text)
        self.assertIn("改用 backup", text)

    def test_switches_on_sustained_slowness(self):
        """测速时快、下着下着变慢：测别的线路，明显更快就换"""
        self.srv.routes = {"fades": {"bps": 16 * 1024 * 1024, "slow_after": 768 * 1024, "slow_bps": 16 * 1024},
                           "steady": {"bps": 600 * 1024}}
        path, ok = self.run_dl(["fades", "steady"], threads=4)
        self.assertTrue(ok)
        self.assertEqual(self.read(path), DATA)
        self.assertIn("换过去接着下", "\n".join(self.logs))

    def test_tail_piece_is_shared(self):
        """只剩一块时空着的连接分走一半，不会一条连接慢慢拖到底"""
        with mock.patch.object(fdl, "PIECE", 4 * 1024 * 1024):
            self.srv.routes = {"a": {"bps": 2 * 1024 * 1024}}
            self.run_dl(["a"], threads=4)
        # 只有一整块，没有分走的话总共只有 1 次测速 + 1 次下载
        self.assertGreaterEqual(self.srv.hits["a"], 4)


    # ---- 断点 ----
    def cancel_after(self, sec, **kw):
        stop = threading.Event()
        threading.Timer(sec, stop.set).start()
        with self.assertRaises(fdl.Cancelled):
            self.run_dl(["a"], cancel_flag=stop.is_set, **kw)

    def test_stop_in_last_piece_keeps_progress(self):
        """只剩最后一块时停了又开：接着下，不会每次退回到块的开头（训练器卡在 99% 的那个问题）"""
        part = os.path.join(self.dir, "model.safetensors.part")
        with open(part, "wb") as f:
            f.write(DATA[:2 * MB] + bytes(MB) + DATA[3 * MB:])
        with open(part + ".json", "w", encoding="utf-8") as f:
            json.dump({"size": len(DATA), "todo": [[2 * MB, 3 * MB]]}, f)
        self.srv.routes = {"a": {"bps": 128 * 1024}}
        seen = [fdl.partial_bytes(part)]
        for _ in range(2):
            self.cancel_after(1.2, threads=2)
            seen.append(fdl.partial_bytes(part))
        self.assertLess(seen[0], seen[1])
        self.assertLess(seen[1], seen[2])
        self.srv.routes = {"a": {}}
        path, ok = self.run_dl(["a"])
        self.assertTrue(ok)
        self.assertEqual(self.read(path), DATA)

    def test_reads_old_trainer_state(self):
        """训练器 0.1.11 的断点（按整块记的 total / done）接着用，不重下"""
        part = os.path.join(self.dir, "model.safetensors.part")
        with mock.patch.object(fdl, "OLD_TRAINER_CHUNK", MB):
            with open(part, "wb") as f:
                f.write(DATA[:MB] + bytes(MB) + DATA[2 * MB:])
            with open(part + ".json", "w", encoding="utf-8") as f:
                json.dump({"total": len(DATA), "done": [0, 2, 3]}, f)
            self.assertEqual(fdl.partial_bytes(part), len(DATA) - MB)
            self.srv.routes = {"a": {}}
            path, ok = self.run_dl(["a"])
        self.assertTrue(ok)
        self.assertEqual(self.read(path), DATA)
        self.assertLess(self.srv.counts["a"], MB + fdl.PROBE_BYTES + 4 * fdl.PIECE)

    def test_killed_right_after_start_is_not_mistaken_for_done(self):
        """刚开始下就被强行关掉：文件里有空洞，靠一开始就写好的断点认出来"""
        part = os.path.join(self.dir, "model.safetensors.part")
        states = []
        real = fdl._Job.worker

        def worker(job):
            states.append(os.path.isfile(part + ".json"))
            return real(job)
        self.srv.routes = {"a": {}}
        with mock.patch.object(fdl._Job, "worker", worker):
            self.run_dl(["a"])
        self.assertTrue(states and all(states))

    # ---- 直连 / 梯子 ----
    def test_routes_pick_the_faster_of_direct_and_proxy(self):
        """直连连不上 → 走梯子；直连更快 → 走直连"""
        proxy = f"http://127.0.0.1:{self.srv.port}"
        self.srv.routes = {"m": {}}
        only_proxy = [fdl.Source("HF", "http://no-such-host.invalid/m")]
        for lib in self.libs():
            with self.subTest(lib=lib), mock.patch.object(fdl, "requests", lib):
                usable, _size, bad = fdl.probe(fdl.with_routes(only_proxy, [proxy]), len(DATA))
                self.assertEqual([s.label for s in usable], ["HF·梯子"])
                self.assertEqual([s.label for s, _w in bad], ["HF·直连"])
                n = self.srv.proxied
                direct = fdl.with_routes([self.srv.src("m")], ["http://127.0.0.1:9"])   # 梯子端口是死的
                usable, _size, _bad = fdl.probe(direct, len(DATA))
                self.assertEqual([s.label for s in usable], ["m·直连"])
                self.assertEqual(self.srv.proxied, n)

    def test_redirect_stays_on_proxy_and_drops_token(self):
        """HF 会跳到 CDN：跳转后还走同一个梯子，token 不带给别的域名"""
        self.srv.routes = {"hf": {"to": "http://cdn.invalid/m"}, "m": {}}
        for lib in self.libs():
            with self.subTest(lib=lib), mock.patch.object(fdl, "requests", lib):
                src = fdl.Source("HF", "http://hf.invalid/hf", {"Authorization": "Bearer t"},
                                 f"http://127.0.0.1:{self.srv.port}")
                self.assertTrue(fdl.probe([src], len(DATA))[0])
                self.assertEqual(self.srv.auth["hf"], "Bearer t")
                self.assertIsNone(self.srv.auth["m"])

    def test_direct_ignores_environment_proxy(self):
        self.srv.routes = {"m": {}}
        env = {k: "http://127.0.0.1:9" for k in ("HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy")}
        env.update(NO_PROXY="", no_proxy="")
        for lib in self.libs():
            with self.subTest(lib=lib), mock.patch.object(fdl, "requests", lib), mock.patch.dict(os.environ, env):
                src = self.srv.src("m")
                src.proxy = ""
                self.assertTrue(fdl.probe([src], len(DATA))[0])
                self.assertFalse(fdl.probe([self.srv.src("m")], len(DATA))[0])   # 没指定的跟着环境走

    def test_with_routes_without_proxy_is_unchanged(self):
        src = [fdl.Source("a", "http://x/a")]
        self.assertEqual(fdl.with_routes(src, []), src)
        with mock.patch.object(fdl, "env_proxy", return_value=""):
            self.assertEqual(fdl.with_routes(src), src)

    @staticmethod
    def libs():
        return [None] + ([fdl.requests] if fdl.requests else [])

    def test_works_without_requests(self):
        """训练器自带的 Python 没有 requests：用标准库也一样能分段、续传、校验"""
        with mock.patch.object(fdl, "requests", None):
            self.srv.routes = {"a": {"bps": 256 * 1024}}
            self.cancel_after(1.2, threads=4)
            self.srv.routes = {"a": {}, "bad": {"fail": 99}}
            path, ok = self.run_dl(["bad", "a"], threads=4)
        self.assertTrue(ok)
        self.assertEqual(self.read(path), DATA)

    # ---- 对方提前断开（requests 会报错，urllib 只是读到头） ----
    def dl_after_probe(self, names, broken, **new):
        """测速时都正常，测完以后 broken 这条线路变成 new 那样。总共跑太久就取消（老版本会一直重连）"""
        orig, end = fdl.probe, time.monotonic() + 15

        def probe(*a, **kw):
            res = orig(*a, **kw)
            self.srv.routes[broken].update(new)
            return res
        real_sleep = time.sleep
        with mock.patch.object(fdl, "probe", side_effect=probe), \
                mock.patch.object(fdl.time, "sleep", side_effect=lambda s: real_sleep(min(s, 0.25))):
            return self.run_dl(names, cancel_flag=lambda: time.monotonic() > end, threads=4)

    @contextmanager
    def using(self, lib):
        """换一种客户端，从头再来一遍"""
        self.logs.clear()
        self.srv.hits.clear()
        self.srv.counts.clear()
        shutil.rmtree(self.dir, True)
        with self.subTest(lib=lib), mock.patch.object(fdl, "requests", lib):
            yield

    def test_dead_connection_counts_as_error(self):
        """只回响应头不给数据：试几次就停，不会一直重连；进度留着"""
        for lib in self.libs():
            with self.using(lib):
                self.srv.routes = {"a": {"bps": 8 * MB}}
                with self.assertRaises(fdl.DownloadError) as cm:
                    self.dl_after_probe(["a"], "a", drop=0)
                self.assertNotIsInstance(cm.exception, fdl.Cancelled)
                self.assertIn("连续出错", str(cm.exception))
                self.assertLess(self.srv.hits["a"], 20)
                self.assertTrue(os.path.isfile(os.path.join(self.dir, "model.safetensors.part.json")))

    def test_dead_connection_switches_source(self):
        for lib in self.libs():
            with self.using(lib):
                self.srv.routes = {"a": {"bps": 16 * MB}, "backup": {"bps": MB}}
                path, ok = self.dl_after_probe(["a", "backup"], "a", drop=0)
                self.assertTrue(ok)
                self.assertEqual(self.read(path), DATA)
                self.assertIn("改用 backup", "\n".join(self.logs))

    def test_frequent_cuts_with_progress_still_finish(self):
        """每条连接下一截就断：每次都有进展，从断的地方接着下，不能当成线路坏了（测速时断也一样）"""
        for lib in self.libs():
            with self.using(lib):
                self.srv.routes = {"a": {"drop": 128 * 1024}}
                path, ok = self.run_dl(["a"], threads=4)
                self.assertTrue(ok)
                self.assertEqual(self.read(path), DATA)
                self.assertNotIn("连续出错", "\n".join(self.logs))
                self.assertLess(self.srv.counts["a"], len(DATA) + MB)      # 断开前下好的没有重下

    def test_many_small_cuts_in_one_piece(self):
        """一块要断好多次才下完，中间没有哪次能把出错次数清零：只要每次都有进展就得下完"""
        for lib in self.libs():
            with self.using(lib), mock.patch.object(fdl, "PIECE", 4 * MB):
                self.srv.routes = {"a": {"drop": 192 * 1024}}
                end = time.monotonic() + 20
                path, ok = self.run_dl(["a"], threads=1, cancel_flag=lambda: time.monotonic() > end)
                self.assertTrue(ok)
                self.assertGreater(self.srv.hits["a"], fdl.MAX_ERRORS * 2)

    def test_default_threshold_accepts_short_connections(self):
        """默认门槛不能太高：每条连接只给 512 KB 的线路也得算能用"""
        self.assertLessEqual(self.real_progress_min, 512 * 1024)

    def test_lines_that_answer_late_do_not_bounce(self):
        """两条线路测速都快、真下时都要等一阵才给数据：不能来回换线、一点都下不动"""
        part = os.path.join(self.dir, "model.safetensors.part")
        for lib in self.libs():
            with self.using(lib), mock.patch.object(fdl, "SLOW_WINDOW", 0.8):
                os.makedirs(self.dir, exist_ok=True)
                with open(part, "wb") as f:
                    f.write(DATA[:3 * MB])
                self.srv.routes = {"a": {"late": 1.5}, "b": {"late": 1.5}}
                end = time.monotonic() + 15
                path, ok = self.run_dl(["a", "b"], threads=1, cancel_flag=lambda: time.monotonic() > end)
                self.assertTrue(ok)
                self.assertLessEqual("\n".join(self.logs).count("换过去接着下"), 4)

    def test_old_connection_does_not_touch_error_count(self):
        """换线以后旧连接才断：不能清掉（或加上）出错次数"""
        src = fdl.Source("a", "http://x/a")
        src.errors = 3
        job = fdl._Job(os.path.join(self.dir, "x"), MB, [[0, MB]], [src], 1, lambda: False, self.logs.append)
        for got in (0, 128 * 1024):
            def fetch(client, p, s, gen, got=got):
                p.cur += got
                job.gen += 1
                job.stop = True
                raise fdl.DownloadError("连接中断")
            job.stop = False
            with mock.patch.object(job, "_fetch", side_effect=fetch):
                job.worker()
            self.assertEqual(src.errors, 3)

    def test_wrong_size_is_refused_without_sha(self):
        """要下的大小没有一条线路对得上、又没有 sha256：不能拿别的文件凑数"""
        self.srv.routes = {"old": {"data": DATA[:2 * MB]}}
        with self.assertRaises(fdl.DownloadError) as cm:
            self.run_dl(["old"], sha256=None)
        self.assertIn("不一致", str(cm.exception))
        self.assertFalse(os.path.exists(os.path.join(self.dir, "model.safetensors")))

    def test_probe_drops_source_that_sends_nothing(self):
        for lib in self.libs():
            with self.using(lib):
                self.srv.routes = {"a": {"drop": 0}, "b": {}}
                usable, _size, bad = fdl.probe([self.srv.src("a"), self.srv.src("b")], len(DATA))
                self.assertEqual([s.label for s in usable], ["b"])
                self.assertEqual([s.label for s, _w in bad], ["a"])

    # ---- 一组文件 ----
    def many(self, *files, **kw):
        prog = []
        items = [([self.srv.src(n) for n in names], os.path.join(self.dir, name), size, sha)
                 for names, name, size, sha in files]
        fdl.download_many(items, progress_cb=lambda d, t, n: prog.append((d, t)), log_cb=self.logs.append, **kw)
        return prog

    def test_many_small_and_big(self):
        small = b"tag,count" * 100
        self.srv.routes = {"csv": {"data": small}, "a": {}, "b": {"bps": 300 * 1024}}
        with mock.patch.object(fdl, "SMALL", MB):
            prog = self.many((["b", "a"], "model.onnx", len(DATA), SHA),
                             (["csv"], "sub/tags.csv", len(small), hashlib.sha256(small).hexdigest()))
        self.assertEqual(self.read(os.path.join(self.dir, "sub", "tags.csv")), small)
        self.assertEqual(self.read(os.path.join(self.dir, "model.onnx")), DATA)
        self.assertEqual(prog[-1], (len(DATA) + len(small),) * 2)
        self.assertTrue(all(d <= t for d, t in prog))

    def test_many_bad_data_retries_on_another_source(self):
        bad = bytes(len(DATA))
        self.srv.routes = {"bad": {"data": bad}, "good": {"bps": 2 * MB}}
        with mock.patch.object(fdl, "SMALL", MB):
            self.many((["bad", "good"], "model.onnx", len(DATA), SHA))
        self.assertEqual(self.read(os.path.join(self.dir, "model.onnx")), DATA)
        self.assertFalse(os.path.exists(os.path.join(self.dir, "model.onnx.broken")))

    def test_many_falls_back_to_single_connection(self):
        self.srv.routes = {"norange": {"range": False}}
        with mock.patch.object(fdl, "SMALL", MB):
            self.many((["norange"], "model.onnx", len(DATA), SHA))
        self.assertEqual(self.read(os.path.join(self.dir, "model.onnx")), DATA)

    def test_single_switches_and_resumes_after_cut(self):
        self.srv.routes = {"cut": {"cut": True}, "ok": {}}
        path = fdl.download_single([self.srv.src("cut"), self.srv.src("ok")], self.dir, "m.bin", len(DATA), SHA)
        self.assertEqual(self.read(path), DATA)
        self.assertLess(self.srv.counts["ok"], len(DATA) // 2 + 64 * 1024)   # 后一条线路只下剩下的

    def test_many_all_fail(self):
        with mock.patch.object(fdl.time, "sleep"), self.assertRaises(fdl.DownloadError):
            self.many((["missing"], "x.bin", 100, ""))


class ModelSourcesTest(unittest.TestCase):
    REPO = "SmilingWolf/wd-eva02-large-tagger-v3"

    def test_modelscope_same_file(self):
        size, sha = fdl.MS_SAME_FILES[self.REPO][1]["model.onnx"]
        urls = {s.label: s.url for s in fdl.model_sources(self.REPO, "model.onnx", sha.upper(), size)}
        self.assertEqual(list(urls), ["HF 镜像", "魔搭", "HF 官方"])
        self.assertIn("/models/fireicewolf/wd-eva02-large-tagger-v3/resolve/master/model.onnx", urls["魔搭"])

    def test_modelscope_dropped_when_official_changed(self):
        for sha, size in (("0" * 64, 1260435999), (None, 5)):
            self.assertNotIn("魔搭", [s.label for s in fdl.model_sources(self.REPO, "model.onnx", sha, size)])
        self.assertNotIn("魔搭", [s.label for s in fdl.model_sources(self.REPO, "config.json")])

    def test_other_repos_use_same_name(self):
        ss = fdl.model_sources("Qwen/X", "a b/m.bin", hf_first=True, hf_headers={"Authorization": "Bearer t"})
        self.assertEqual([s.label for s in ss], ["HF 官方", "HF 镜像", "魔搭"])
        self.assertTrue(ss[2].url.endswith("/models/Qwen/X/resolve/master/a%20b/m.bin"))
        self.assertEqual([bool(s.headers) for s in ss], [True, False, False])   # token 只给 HF 官方


if __name__ == "__main__":
    unittest.main()
