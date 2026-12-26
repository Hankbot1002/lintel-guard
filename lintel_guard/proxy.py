"""HTTP proxy server with LintelGuard prompt-injection filtering."""

import json
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from typing import Optional

from lintel_guard import LintelGuard, load


def _extract_text(path: str, body: dict) -> str:
    """Extract the text to check from a request body."""
    if path.endswith("/chat/completions"):
        messages = body.get("messages") or []
        parts = []
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            role = msg.get("role")
            content = msg.get("content")
            if role in ("user", "system"):
                if isinstance(content, str):
                    parts.append(content)
                elif isinstance(content, list):
                    for item in content:
                        if isinstance(item, dict) and isinstance(item.get("text"), str):
                            parts.append(item["text"])
                        elif isinstance(item, str):
                            parts.append(item)
            else:
                if isinstance(content, str):
                    parts.append(content)
        return "\n".join(parts)
    if path.endswith("/completions"):
        prompt = body.get("prompt", "")
        return str(prompt)
    return ""


def _join_upstream(upstream: str, path: str) -> str:
    """Join upstream base URL with request path, avoiding duplicate /v1."""
    base = upstream.rstrip("/")
    if base.endswith("/v1") and path.startswith("/v1"):
        path = path[len("/v1"):]
    return base + path


def serve(
    upstream: str,
    host: str = "127.0.0.1",
    port: int = 8787,
    guard: Optional[LintelGuard] = None,
    weights=None,
    threshold: Optional[float] = None,
):
    """Start the LintelGuard proxy server."""
    if guard is None:
        guard = load(weights=weights, threshold=threshold)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            pass

        def _send_json(self, status: int, payload: dict, extra_headers=None):
            data = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)

        def _read_body(self) -> bytes:
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length <= 0:
                return b""
            return self.rfile.read(length)

        def _forward(self, method: str, path: str, body: bytes, extra_headers=None):
            url = _join_upstream(upstream, path)
            headers = {}
            ct = self.headers.get("Content-Type")
            if ct:
                headers["Content-Type"] = ct
            auth = self.headers.get("Authorization")
            if auth:
                headers["Authorization"] = auth
            req = urllib.request.Request(url, data=body if method != "GET" else None,
                                         headers=headers, method=method)
            try:
                with urllib.request.urlopen(req, timeout=60) as resp:
                    status = resp.status
                    resp_body = resp.read()
                    resp_ct = resp.headers.get("Content-Type", "application/json")
            except urllib.error.HTTPError as e:
                status = e.code
                resp_body = e.read()
                resp_ct = e.headers.get("Content-Type", "application/json") if e.headers else "application/json"
            except Exception as e:
                self._send_json(502, {"error": {"message": f"Upstream error: {e}",
                                                "type": "upstream_error"}})
                return
            self.send_response(status)
            self.send_header("Content-Type", resp_ct)
            self.send_header("Content-Length", str(len(resp_body)))
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(resp_body)

        def do_GET(self):
            if self.path == "/health":
                self._send_json(200, {
                    "status": "ok",
                    "upstream": upstream,
                    "threshold": guard.threshold,
                })
                return
            self._forward("GET", self.path, b"")

        def do_POST(self):
            body = self._read_body()
            path = self.path.split("?", 1)[0]
            if path.endswith("/chat/completions") or path.endswith("/completions"):
                try:
                    parsed = json.loads(body.decode("utf-8")) if body else {}
                except Exception:
                    self._send_json(400, {"error": {"message": "Invalid JSON",
                                                    "type": "invalid_request_error"}})
                    return
                text = _extract_text(path, parsed)
                result = guard.check(text)
                if result.get("label") == "injection":
                    self._send_json(
                        400,
                        {
                            "error": {
                                "message": "Prompt blocked by lintel-guard",
                                "type": "prompt_injection_blocked",
                                "code": "lintel_blocked",
                                "lintel": result,
                            }
                        },
                        extra_headers={
                            "X-Lintel-Label": "injection",
                            "X-Lintel-Score": str(result.get("score")),
                        },
                    )
                    return
                self._forward(
                    "POST",
                    self.path,
                    body,
                    extra_headers={
                        "X-Lintel-Label": "benign",
                        "X-Lintel-Score": str(result.get("score")),
                    },
                )
                return
            self._forward("POST", self.path, body)

    server = ThreadingHTTPServer((host, port), Handler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return server
