"""Run with python -m hearts.web (loopback only)."""

import argparse
import json
import mimetypes
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from .session import Sessions, catalog


FRONTEND = Path(__file__).parent / "frontend"
SESSION_ID = re.compile(r"[0-9a-f]{32}\Z")


def make_server(port=8765, sessions=None):
    manager = sessions or Sessions()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            if self.path.startswith("/api/") and self.command == "GET":
                return
            super().log_message(fmt, *args)

        def response(self, data, status=200, content_type="application/json; charset=utf-8"):
            if not isinstance(data, bytes):
                data = json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'")
            self.end_headers()
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def local_host(self):
            return self.headers.get("Host", "").split(":")[0] in ("localhost", "127.0.0.1")

        def body(self):
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 16384 or not self.headers.get("Content-Type", "").startswith("application/json"):
                raise ValueError("需要有效的 JSON 请求")
            data = json.loads(self.rfile.read(length))
            if not isinstance(data, dict):
                raise ValueError("请求必须为对象")
            return data

        def route(self, post=False):
            if not self.local_host():
                return self.response({"error": "仅允许本地访问"}, 403)
            origin = self.headers.get("Origin")
            if post and origin and urlsplit(origin).netloc != self.headers.get("Host"):
                return self.response({"error": "跨站请求被拒绝"}, 403)
            url = urlsplit(self.path)
            parts = url.path.strip("/").split("/")
            query = parse_qs(url.query)
            if post and parts == ["api", "sessions"]:
                session = manager.create(self.body())
                return self.response(session.meta(), 201)
            if not post and parts == ["api", "strategies"]:
                return self.response(catalog())
            if not post and parts == ["api", "replays"]:
                return self.response(manager.replays())
            if len(parts) == 3 and parts[:2] == ["api", "replays"] and not post and SESSION_ID.fullmatch(parts[2]):
                try:
                    return self.response(manager.replay(parts[2]))
                except FileNotFoundError:
                    return self.response({"error": "未找到记录"}, 404)
            if len(parts) == 4 and parts[:2] == ["api", "sessions"] and SESSION_ID.fullmatch(parts[2]):
                session = manager.sessions.get(parts[2])
                if session is None:
                    return self.response({"error": "未找到对局"}, 404)
                if not post and parts[3] == "events":
                    return self.response(session.updates(int(query.get("after", ["0"])[0]), query.get("view", ["god"])[0]))
                if post and parts[3] == "action":
                    data = self.body()
                    session.submit(data.get("id"), data.get("selected"))
                    return self.response({"ok": True})
                if post and parts[3] == "cancel":
                    session.cancel()
                    return self.response({"ok": True})
            if not post:
                static = {"/": "index.html", "/index.html": "index.html", "/style.css": "style.css", "/app.js": "app.js",
                          "/vendor/gsap.min.js": "node_modules/gsap/dist/gsap.min.js"}
                if url.path in static:
                    path = FRONTEND / static[url.path]
                    if url.path == "/vendor/gsap.min.js" and not path.is_file():
                        return self.response(b"/* Optional GSAP runtime not installed; use native animation fallback. */", content_type="application/javascript; charset=utf-8")
                    return self.response(path.read_bytes(), content_type=(mimetypes.guess_type(path)[0] or "application/octet-stream") + "; charset=utf-8")
            self.response({"error": "Not found"}, 404)

        def do_GET(self):
            try:
                self.route()
            except (ValueError, TypeError) as error:
                self.response({"error": str(error)}, 400)

        def do_POST(self):
            try:
                self.route(True)
            except (ValueError, TypeError) as error:
                self.response({"error": str(error)}, 400)

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.manager = manager
    return server


def main():
    parser = argparse.ArgumentParser(description="Hearts local research arena")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    server = make_server(args.port)
    print(f"Hearts Arena: http://127.0.0.1:{server.server_port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        for session in server.manager.sessions.values():
            session.cancel()
        for session in server.manager.sessions.values():
            session.thread.join(timeout=10)
        server.server_close()


if __name__ == "__main__":
    main()
