# -*- coding: utf-8 -*-
"""拖拽上传用的 WebSocket 接收端（只收二进制块，不依赖第三方库）。

为什么不用普通请求：云平台的端口代理走 HTTP/2，浏览器会把同一台机器的所有请求挤进一条连接，
而平台按连接限速（几十 KB/s），开几十路也没用。WebSocket 每条都是单独的连接，几十条加起来才快。
每条消息：1 字节会话号长度 + 会话号 + 4 字节文件序号 + 8 字节偏移（小端）+ 数据；每条都回一句 JSON。
"""
import base64
import hashlib
import json
import struct

import dsmanager

GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
MAX = dsmanager.CHUNK + 256
MAX_FRAMES = 4096        # 一条消息最多拆成这么多帧（正常也就几帧）


class Closed(Exception):
    pass


def _exact(f, n):
    b = f.read(n)
    if b is None or len(b) < n:
        raise Closed()
    return b


def _unmask(data, mask):
    n = len(data)
    if not n:
        return b""
    m = (mask * (n // 4 + 1))[:n]
    return (int.from_bytes(data, "little") ^ int.from_bytes(m, "little")).to_bytes(n, "little")


def frame(op, data):
    n = len(data)
    return bytes([0x80 | op]) + (bytes([n]) if n < 126 else b"\x7e" + struct.pack(">H", n)) + data


def message(rfile, wfile):
    """收一条完整消息（浏览器会把大消息拆成几帧）。对方关了就抛 Closed。"""
    out, size = [], 0
    while True:
        a, b = _exact(rfile, 2)
        op, n = a & 15, b & 127
        if n == 126:
            n = struct.unpack(">H", _exact(rfile, 2))[0]
        elif n == 127:
            n = struct.unpack(">Q", _exact(rfile, 8))[0]
        if not b & 128 or size + n > MAX:      # 浏览器发来的必须带掩码
            raise Closed()
        mask = _exact(rfile, 4)
        data = _unmask(_exact(rfile, n), mask)
        if op == 8:
            raise Closed()
        if op == 9:
            wfile.write(frame(10, data[:125]))
            continue
        if op == 10:
            continue
        # 第一帧必须是二进制，后面的必须是延续帧；拆得没完没了的也断开
        if op != (0 if out else 2) or a & 0x70 or len(out) >= MAX_FRAMES:
            raise Closed()
        out.append(data)
        size += n
        if a & 0x80:
            return b"".join(out)


def store(msg):
    k = msg[0]
    sid = msg[1:1 + k].decode("ascii")
    i, off = struct.unpack_from("<IQ", msg, 1 + k)
    return dsmanager.put(sid, i, off, msg[13 + k:])


def handle(h):
    """h：http.server 的请求处理对象。"""
    key = h.headers.get("Sec-WebSocket-Key") or ""
    h.close_connection = True
    if "websocket" not in (h.headers.get("Upgrade") or "").lower() or not key:
        return h._send(400, {"ok": False, "error": "这里只收 WebSocket"})
    if not h.headers.get("Origin") or not dsmanager.origin_ok(h.headers.get("Origin"), h.headers.get("Host"),
                                                                 h.headers.get("X-Forwarded-Host")):
        return h._send(403, {"ok": False, "error": "不允许的上传"})
    acc = base64.b64encode(hashlib.sha1((key + GUID).encode()).digest()).decode()
    h.connection.settimeout(180)     # 对方断网没说再见的，别一直占着线程
    try:
        h.wfile.write((f"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: {acc}\r\n\r\n").encode())
        while True:
            msg = message(h.rfile, h.wfile)
            try:
                r = {"ok": True, "done": store(msg)}
            except (ValueError, OSError, struct.error, IndexError) as e:
                r = {"ok": False, "error": str(e)}
            h.wfile.write(frame(1, json.dumps(r).encode()))
    except (Closed, OSError):
        pass
