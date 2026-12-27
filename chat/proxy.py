#!/usr/bin/env python3
"""Tiny proxy: serves the chat page and forwards /api/chat to llama-server."""
import json
import os
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

BASE = Path(__file__).resolve().parent
UPSTREAM = os.environ.get("UPSTREAM", "http://127.0.0.1:8080")
PORT = int(os.environ.get("PORT", "8081"))


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def _reply(self, code, body=b"", ctype="application/json; charset=utf-8"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/" or path == "/index.html":
            try:
                data = (BASE / "index.html").read_bytes()
            except OSError:
                return self._reply(500, b"index.html missing", "text/plain")
            return self._reply(200, data, "text/html; charset=utf-8")
        if path == "/api/status":
            ready = False
            try:
                with urllib.request.urlopen(UPSTREAM + "/health", timeout=2) as r:
                    ready = r.status == 200
            except Exception:
                ready = False
            return self._reply(200, json.dumps({"ready": ready}).encode())
        if path == "/favicon.ico":
            return self._reply(204, b"", "image/x-icon")
        return self._reply(404, b"not found", "text/plain")

    def do_POST(self):
        if self.path.split("?")[0] != "/api/chat":
            return self._reply(404, b"not found", "text/plain")
        length = int(self.headers.get("Content-Length", 0))
        payload = self.rfile.read(length)
        req = urllib.request.Request(
            UPSTREAM + "/v1/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        try:
            resp = urllib.request.urlopen(req, timeout=3600)
        except urllib.error.HTTPError as e:
            return self._reply(e.code, e.read())
        except Exception as e:
            return self._reply(502, json.dumps({"error": str(e)}).encode())

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        try:
            while True:
                line = resp.readline()
                if not line:
                    break
                self.wfile.write(b"%x\r\n" % len(line) + line + b"\r\n")
                self.wfile.flush()
        except Exception:
            pass
        try:
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
        except Exception:
            pass


if __name__ == "__main__":
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()
