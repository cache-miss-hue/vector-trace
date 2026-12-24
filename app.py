#!/usr/bin/env python3
"""矢量描摹的本机网页界面。运行后自动打开浏览器，关闭窗口即退出。"""
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from vectorize import PRESETS, read_image, vectorize

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output"
PORT = 8765
MAX_BYTES = 100 * 1024 * 1024
LOCK = threading.Lock()      # 一次只转一张，避免多个进程池抢 CPU


def save_svg(name, data):
    """存到输出文件夹；重名时加序号，不覆盖已有文件。"""
    stem = re.sub(r'[\\/:*?"<>|\x00-\x1f]', "_", Path(name.replace("\\", "/")).stem).strip(" .") or "图片"
    OUT.mkdir(exist_ok=True)
    k = 1
    while True:
        p = OUT / (f"{stem}.svg" if k == 1 else f"{stem}_{k}.svg")
        try:
            with open(p, "xb") as f:
                f.write(data)
            return p
        except FileExistsError:
            k += 1


def open_folder(path):
    if sys.platform == "win32":
        os.startfile(path)
    else:
        subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(path)])


def convert(name, body):
    fd, tmp = tempfile.mkstemp()
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(body)
        img, opaque = read_image(tmp)
    except Exception:
        raise ValueError("无法读取这张图片，请换用 PNG、JPG、WebP 或 BMP")
    finally:
        os.unlink(tmp)
    with LOCK:
        t = time.time()
        data = vectorize(img, opaque, gradient=True, **PRESETS["medium"]).encode("utf-8")
        t = time.time() - t
    return data, {"file": save_svg(name, data).name, "seconds": round(t, 1),
                  "paths": data.count(b"<path"), "bytes": len(data)}


class Handler(BaseHTTPRequestHandler):
    def local(self):
        """只接受本机页面的请求，防止其他网站借浏览器调用本服务。"""
        hosts = {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}
        origin = self.headers.get("Origin")
        return self.headers.get("Host") in hosts and (origin is None or urlparse(origin).netloc in hosts)

    def reply(self, code, data, ctype, **headers):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        for k, v in headers.items():
            self.send_header(k.replace("_", "-"), v)
        self.end_headers()
        self.wfile.write(data)

    def fail(self, code, msg):
        self.close_connection = True
        self.reply(code, json.dumps({"error": msg}, ensure_ascii=False).encode(), "application/json; charset=utf-8")

    def do_GET(self):
        if not self.local():
            return self.fail(403, "拒绝访问")
        if urlparse(self.path).path == "/":
            return self.reply(200, (ROOT / "index.html").read_bytes(), "text/html; charset=utf-8")
        self.fail(404, "不存在")

    def do_POST(self):
        if not self.local():
            return self.fail(403, "拒绝访问")
        url = urlparse(self.path)
        if url.path == "/open":
            OUT.mkdir(exist_ok=True)
            open_folder(OUT)
            return self.reply(200, b"{}", "application/json")
        if url.path != "/convert":
            return self.fail(404, "不存在")
        size = int(self.headers.get("Content-Length") or 0)
        if not 0 < size <= MAX_BYTES:
            return self.fail(413, "文件为空或超过 100 MB")
        name = parse_qs(url.query).get("name", ["图片"])[0]
        try:
            data, info = convert(name, self.rfile.read(size))
        except ValueError as e:
            return self.fail(400, str(e))
        except Exception as e:
            print(f"{name} 失败: {type(e).__name__}: {e}", file=sys.stderr)
            return self.fail(500, f"转换失败：{type(e).__name__}: {e}")
        print(f"{name} -> output/{info['file']}  {info['seconds']} 秒", flush=True)
        self.reply(200, data, "image/svg+xml", X_Info=json.dumps(info))   # 默认转义为 ASCII，可放进响应头

    def log_message(self, *_):
        pass


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False      # Windows 上否则会与已启动的实例共用端口


def main():
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf-8", errors="replace")
    try:
        srv = Server(("127.0.0.1", PORT), Handler)
    except OSError:                  # 端口被占用时换一个空闲端口
        srv = Server(("127.0.0.1", 0), Handler)
    url = f"http://127.0.0.1:{srv.server_port}/"
    print(f"矢量描摹已启动：{url}\n关闭本窗口即可退出。", flush=True)
    if "--no-browser" not in sys.argv:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
