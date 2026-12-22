# -*- coding: utf-8 -*-
"""训练集管理和拖拽上传：路径安全、重名处理、乱序 / 重复的块、回收站、跨域来源。"""
import io
import json
import os
import shutil
import socket
import struct
import sys
import tempfile
import threading
import unittest
import zipfile
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app"))

import dsmanager as D  # noqa: E402
import tasks  # noqa: E402


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        for k, v in (("ROOT", "datasets"), ("TRASH", "datasets/.trash"), ("STAGE", "uploads")):
            p = mock.patch.object(D, k, os.path.join(self.tmp, *v.split("/")))
            p.start()
            self.addCleanup(p.stop)
        os.makedirs(D.ROOT)
        D._sessions.clear()
        D._opened.clear()

    def write(self, d, name, data=b"x"):
        p = os.path.join(d, name)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "wb") as f:
            f.write(data)
        return p

    def read(self, *p):
        with open(os.path.join(*p), "rb") as f:
            return f.read()

    def send(self, d, files, conflict="rename", order=None):
        s = D.begin(d, [{"name": n, "size": len(b)} for n, b in files], conflict)
        jobs = [(i, o) for i, (n, b) in enumerate(files) if not s["files"][i]["skip"] for o in range(0, len(b), D.CHUNK)]
        for i, o in (order(jobs) if order else jobs):
            D.put(s["id"], i, o, files[i][1][o:o + D.CHUNK])
        return s, D.end(s["id"])


class Names(Base):
    def test_rel(self):
        self.assertEqual(D.safe_rel("../../etc/a.png"), os.path.join("etc", "a.png"))
        self.assertEqual(D.safe_rel("/root/x.jpg"), os.path.join("root", "x.jpg"))
        self.assertEqual(D.safe_rel("..\\..\\a.PNG"), "a.PNG")
        for bad in ("a.py", "x.sh", "", "..", "a.png/", "a.png/b.exe"):
            self.assertIn(D.safe_rel(bad), ("", "a.png"), bad)
        self.assertEqual(D.safe_rel("a.sh"), "")

    def test_create(self):
        self.assertTrue(os.path.isdir(D.create("以下犯上")))
        for n in ("", "  ", "..", "_x", "以下犯上"):
            with self.assertRaises(ValueError):
                D.create(n)
        self.assertEqual(os.path.dirname(D.create("a/../../b")), D.ROOT)

    def test_only_inside(self):
        out = os.path.join(self.tmp, "outside")
        os.makedirs(out)
        d = D.create("a")
        self.write(d, "sub/1.png")
        for p in (out, D.ROOT, os.path.join(D.ROOT, ".."), os.path.join(d, "sub"), "", None):
            with self.assertRaises(ValueError):
                D.remove(p)
        with self.assertRaises(ValueError):
            D.begin(out, [])
        D.allow(out)      # 标签编辑页打开过的可以传，但不能删
        D.end(D.begin(out, [])["id"])
        with self.assertRaises(ValueError):
            D.remove(out)


class Manage(Base):
    def test_list_trash_restore(self):
        d = D.create("a")
        self.write(d, "1.png", b"12345")
        self.write(d, "1.txt", b"t")
        self.write(d, "2.jpg")
        r = D.listing()
        self.assertEqual([(x["name"], x["count"], x["captions"]) for x in r["items"]], [("a", 2, 1)])
        t = D.remove(d)
        self.assertEqual(D.listing()["items"], [])
        self.assertEqual(D.listing()["trash"][0]["name"], "a")
        D.create("a")
        self.assertEqual(os.path.basename(D.restore(t)), "a(1)")
        D.remove(os.path.join(D.ROOT, "a"))
        with self.assertRaises(ValueError):
            D.restore("../datasets")
        self.assertEqual(D.empty_trash(), 1)
        self.assertEqual(self.read(D.ROOT, "a(1)", "1.png"), b"12345")

    def test_in_use(self):
        d = D.create("a")
        t = [{"name": "t", "status": "running", "params": {"dataset_dir": d}}]
        with mock.patch.object(tasks, "listing", lambda: t):
            for f in (lambda: D.remove(d), lambda: D.rename(d, "b")):
                with self.assertRaises(ValueError):
                    f()
            t[0]["status"] = "done"
            self.assertEqual(os.path.basename(D.rename(d, "b")), "b")

    def test_copy_zip(self):
        d = D.create("a")
        self.write(d, "s/1.png", b"img")
        self.write(d, "1_anima.npz")
        c = D.copy(d, "c")
        self.assertEqual(os.listdir(c), ["s"])
        b = io.BytesIO()
        D.zip_to(d, b)
        self.assertEqual(zipfile.ZipFile(b).namelist(), ["a/s/1.png"])


class Upload(Base):
    BIG = os.urandom(D.CHUNK * 3 + 777)

    def test_out_of_order_and_duplicate(self):
        d = D.create("a")
        _, r = self.send(d, [("x/1.png", self.BIG), ("1.txt", b"tag"), ("empty.txt", b"")], order=lambda j: (j + j)[::-1])
        self.assertEqual(r, {"done": 3, "missing": []})
        self.assertEqual(self.read(d, "x", "1.png"), self.BIG)
        self.assertEqual(self.read(d, "empty.txt"), b"")
        self.assertEqual(os.listdir(D.STAGE), [])

    def test_parallel(self):
        d = D.create("a")
        s = D.begin(d, [{"name": "1.png", "size": len(self.BIG)}])
        errs = []

        def w(o):
            try:
                D.put(s["id"], 0, o, self.BIG[o:o + D.CHUNK])
            except Exception as e:
                errs.append(e)
        T = [threading.Thread(target=w, args=(o,)) for o in range(0, len(self.BIG), D.CHUNK) for _ in range(6)]
        [t.start() for t in T]
        [t.join() for t in T]
        self.assertEqual(errs, [])
        self.assertEqual(self.read(d, "1.png"), self.BIG)
        self.assertEqual(D.end(s["id"])["done"], 1)

    def test_partial_leaves_nothing(self):
        d = D.create("a")
        s = D.begin(d, [{"name": "1.png", "size": len(self.BIG)}, {"name": "2.png", "size": 3}])
        D.put(s["id"], 0, 0, self.BIG[:D.CHUNK])
        D.put(s["id"], 1, 0, b"abc")
        self.assertEqual(os.listdir(d), ["2.png"])
        self.assertEqual(D.end(s["id"]), {"done": 1, "missing": ["1.png"]})
        with self.assertRaises(ValueError):
            D.put(s["id"], 0, D.CHUNK, b"x")

    def test_bad_blocks(self):
        d = D.create("a")
        s = D.begin(d, [{"name": "1.png", "size": 10}, {"name": "x.exe", "size": 3}])
        self.assertTrue(s["files"][1]["skip"])
        for i, o, b in ((0, 0, b"123"), (0, 5, b"12345"), (0, -D.CHUNK, b"1" * 10), (0, 0, b"1" * 11), (1, 0, b"abc"), (9, 0, b"a")):
            with self.assertRaises(ValueError):
                D.put(s["id"], i, o, b)

    def test_conflict(self):
        d = D.create("a")
        self.write(d, "1.png", b"old")
        self.write(d, "1.txt", b"oldtag")
        self.assertEqual(D.check(d, ["1.png", "9.png"])["exists"], ["1.png"])
        new = [("1.txt", b"newtag"), ("1.png", b"new")]
        self.assertEqual(D.begin(d, [{"name": "1.png", "size": 3}, {"name": "9.png", "size": 1}], "ask"), {"exists": ["1.png"]})
        self.assertIn("id", D.begin(d, [{"name": "9.png", "size": 1}], "ask"))
        self.send(d, new, "skip")
        self.assertEqual((self.read(d, "1.png"), self.read(d, "1.txt")), (b"old", b"oldtag"))
        self.send(d, new, "rename")       # 图片换了名，标签跟着用同一个名字
        self.assertEqual((self.read(d, "1(1).png"), self.read(d, "1(1).txt")), (b"new", b"newtag"))
        self.assertEqual(self.read(d, "1.txt"), b"oldtag")
        self.send(d, new, "overwrite")
        self.assertEqual((self.read(d, "1.png"), self.read(d, "1.txt")), (b"new", b"newtag"))


class Origin(unittest.TestCase):
    def test_origin(self):
        with mock.patch.object(D, "xgc_id", lambda: "abc123xyz000"):
            ok = lambda o, h="abc123xyz000-28111.container.x-gpu.com": D.origin_ok(o, h)
            self.assertTrue(ok(""))
            self.assertTrue(ok("https://abc123xyz000-7860.container.x-gpu.com"))
            self.assertTrue(ok("http://127.0.0.1:28100"))
            for bad in ("https://evil.com", "null", "https://other-7860.container.x-gpu.com",
                        "https://abc123xyz000-7860.container.x-gpu.com.evil.com", "https://127.0.0.1.evil.com"):
                self.assertFalse(ok(bad), bad)
        with mock.patch.object(D, "xgc_id", lambda: ""):
            self.assertTrue(D.origin_ok("http://192.168.1.5:28100", "192.168.1.5:28100"))
            self.assertFalse(D.origin_ok("http://192.168.1.6", "192.168.1.5:28100"))


class Ws(Base):
    """真起一个服务，用最小的 WebSocket 客户端走一遍。"""

    def setUp(self):
        super().setUp()
        with mock.patch.object(sys, "path", [os.path.dirname(D.__file__)] + sys.path):   # 别的测试会把 app/workers 插到最前，那里有同名的 thumbs
            import server
        self.httpd = server.serve("127.0.0.1", 0, extra=True)
        self.port = self.httpd.server_address[1]
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def connect(self, origin="http://127.0.0.1:1"):
        c = socket.create_connection(("127.0.0.1", self.port), 10)
        self.addCleanup(c.close)
        c.sendall((f"GET /ws/upload HTTP/1.1\r\nHost: 127.0.0.1:{self.port}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                   f"Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\nOrigin: {origin}\r\n\r\n").encode())
        f = c.makefile("rb")
        head = b""
        while not head.endswith(b"\r\n\r\n"):
            x = f.read(1)
            if not x:
                break
            head += x
        return c, f, head

    @staticmethod
    def frame(op, data, fin=True):
        k = b"\x11\x22\x33\x44"
        n = len(data)
        ln = bytes([128 | n]) if n < 126 else b"\xfe" + struct.pack(">H", n) if n < 65536 else b"\xff" + struct.pack(">Q", n)
        return bytes([(128 if fin else 0) | op]) + ln + k + bytes(b ^ k[i % 4] for i, b in enumerate(data))

    def reply(self, f):
        a, n = f.read(2)
        if n == 126:
            n = struct.unpack(">H", f.read(2))[0]
        return a & 15, f.read(n)

    def test_fragments_ping_error(self):
        d = D.create("a")
        data = os.urandom(D.CHUNK + 5)
        s = D.begin(d, [{"name": "1.png", "size": len(data)}])
        c, f, head = self.connect()
        self.assertIn(b"101", head)
        self.assertIn(b"s3pPLMBiTxaQ9kYGzzhZRbK+xOo=", head)      # RFC 6455 的例子
        sid = s["id"].encode()

        def msg(i, off, b):
            return bytes([len(sid)]) + sid + struct.pack("<IQ", i, off) + b
        m = msg(0, 0, data[:D.CHUNK])
        c.sendall(self.frame(2, m[:70000], False) + self.frame(9, b"hi") + self.frame(0, m[70000:]))   # 拆帧，中间夹一个 ping
        self.assertEqual(self.reply(f), (10, b"hi"))
        self.assertEqual(json.loads(self.reply(f)[1]), {"ok": True, "done": False})
        c.sendall(self.frame(2, msg(0, D.CHUNK, b"bad")) + self.frame(2, b"\x09x") + self.frame(2, msg(0, D.CHUNK, data[D.CHUNK:])))
        self.assertFalse(json.loads(self.reply(f)[1])["ok"])
        self.assertFalse(json.loads(self.reply(f)[1])["ok"])
        self.assertEqual(json.loads(self.reply(f)[1]), {"ok": True, "done": True})
        self.assertEqual(self.read(d, "1.png"), data)

    def test_reject(self):
        self.assertIn(b" 403 ", self.connect("https://evil.com")[2])
        c, f, _ = self.connect()
        c.sendall(b"\x82\xff" + struct.pack(">Q", 1 << 40) + b"\0\0\0\0")      # 声称 1 TB：直接断开，不分配内存
        self.assertEqual(f.read(1), b"")


class LongNames(Base):
    def test_long(self):
        d = D.create("长名字")
        s1, s2 = "__" + "frieren_" * 30 + "drawn_a", "__" + "frieren_" * 30 + "drawn_b"      # 图站那种一百多个字的名字
        cn = "以下犯上手势" * 20                                                              # 120 个汉字 = 360 字节
        files = [(s1 + ".jpg", b"1"), (s1 + ".txt", b"t1"), (s2 + ".jpg", b"2"), (s2 + ".txt", b"t2"), (cn + ".png", b"3"), (cn + ".txt", b"t3")]
        r, e = self.send(d, files)
        self.assertEqual((e["done"], e["missing"]), (6, []))
        rel = [x["rel"] for x in r["files"]]
        self.assertEqual(len(set(rel)), 6)
        self.assertTrue(all(len(x.encode()) <= 200 for x in rel))
        for i in (0, 2, 4):      # 图片和标签截完还是同名，内容没串
            self.assertEqual(os.path.splitext(rel[i])[0], os.path.splitext(rel[i + 1])[0])
            self.assertEqual(self.read(d, rel[i + 1]), files[i + 1][1])
        _, e = self.send(d, files, "skip")      # 再传一次：认得出是同一批
        self.assertEqual(e["done"], 0)
        self.assertEqual(D.safe_name("短名字.png"), "短名字.png")
        p = D.create("很长的训练集" * 30)
        self.assertEqual(os.path.basename(D.restore(D.remove(p))), os.path.basename(p))

    def test_busy_upload(self):
        d = D.create("在传")
        s = D.begin(d, [{"name": "a.png", "size": 5}], "rename")
        for fn in (lambda: D.rename(d, "新名"), lambda: D.remove(d)):
            with self.assertRaises(ValueError):
                fn()
        D.put(s["id"], 0, 0, b"12345")
        D.end(s["id"])
        self.assertTrue(os.path.isfile(os.path.join(D.rename(d, "新名"), "a.png")))


if __name__ == "__main__":
    unittest.main()
