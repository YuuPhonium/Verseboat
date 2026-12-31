"""Local, single-user UI. Only explicitly listed files may be served."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .generate import Request, compose

STATIC = Path(__file__).parent / "static"
FILES = {
    "/": ("index.html", "text/html"),
    "/ink.svg": ("ink.svg", "image/svg+xml"),
    "/style.css": ("style.css", "text/css"),
    "/app.js": ("app.js", "text/javascript"),
}
FIELDS = {
    "title": str,
    "keywords": str,
    "acrostic": str,
    "width": int,
    "lines": int,
    "seed": int,
    "temperature": (float, int),
    "rhyme": bool,
    "weave": bool,
}


def parse_request(obj):
    if not isinstance(obj, dict) or not obj:
        raise ValueError("请检查输入。")
    for k, v in obj.items():
        spec = FIELDS.get(k)
        if not spec or type(v) not in (spec if isinstance(spec, tuple) else (spec,)):
            raise ValueError("请检查输入类型。")
    req = Request(**obj)
    req.check()
    return req


def handler(model, tokens):
    lock = threading.Lock()

    class Desk(BaseHTTPRequestHandler):
        def send(self, status, data, kind="application/json"):
            if isinstance(data, dict):
                data = json.dumps(data, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", kind + "; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; frame-ancestors 'none'; base-uri 'none'",
            )
            self.end_headers()
            self.wfile.write(data)

        def allowed(self):
            port = self.server.server_port
            hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
            origin = self.headers.get("Origin")
            return self.headers.get("Host") in hosts and (
                not origin or origin in {"http://" + h for h in hosts}
            )

        def do_GET(self):
            if not self.allowed():
                return self.send(403, {})
            resource = FILES.get(self.path.split("?")[0])
            if not resource:
                return self.send(404, {})
            name, mime = resource
            self.send(200, (STATIC / name).read_bytes(), mime)

        def do_POST(self):
            if not self.allowed():
                return self.send(403, {})
            if self.path != "/compose":
                return self.send(404, {})
            if self.headers.get_content_type() != "application/json":
                return self.send(415, {})
            try:
                n = int(self.headers.get("Content-Length", "0"))
                if not 0 < n < 4096:
                    return self.send(413, {})
                req = parse_request(json.loads(self.rfile.read(n)))
                if not lock.acquire(blocking=False):
                    return self.send(429, {"error": "正在写上一首，请稍候。"})
                try:
                    result = compose(model, tokens, req)
                finally:
                    lock.release()
            except (ValueError, UnicodeError) as e:
                return self.send(400, {"error": str(e)})
            self.send(200, result)

    return Desk


def serve(model, tokens, port):
    with ThreadingHTTPServer(("127.0.0.1", port), handler(model, tokens)) as http:
        print(f"诗舟  http://127.0.0.1:{http.server_port}/", flush=True)
        try:
            http.serve_forever()
        except KeyboardInterrupt:
            pass
