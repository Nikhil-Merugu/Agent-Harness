"""Standalone HTTP static server for the separated `frontend/` Studio web app."""
from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import anyio
from anyio.abc import SocketStream

_CONTENT_TYPES: dict[str, str] = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".mjs": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
}


def resolve_frontend_dir(explicit: str | Path | None = None) -> Path:
    """Resolve the standalone `frontend/` directory."""
    if explicit is not None:
        return Path(explicit).resolve()
    repo_frontend = Path(__file__).resolve().parents[3] / "frontend"
    if (repo_frontend / "index.html").is_file():
        return repo_frontend
    return Path(__file__).resolve().parent / "static"


def read_frontend_asset(
    frontend_dir: Path,
    request_path: str,
    *,
    api_base_url: str = "",
) -> tuple[bytes, str] | None:
    """Safely load a static frontend asset or dynamic `/config.js`."""
    clean = request_path.split("?", 1)[0]
    if clean == "/config.js":
        js = f"window.__HARNESS_API_BASE__ = {json.dumps(api_base_url.rstrip('/'))};\n"
        return js.encode("utf-8"), "application/javascript; charset=utf-8"

    rel = "index.html" if clean == "/" else clean.lstrip("/")
    root = frontend_dir.resolve()
    target = (root / rel).resolve()
    if not target.is_relative_to(root) or not target.is_file():
        return None

    ctype = _CONTENT_TYPES.get(target.suffix.lower(), "application/octet-stream")
    return target.read_bytes(), ctype


class FrontendServer:
    """Zero-dependency HTTP server serving ONLY the `frontend/` web assets."""

    def __init__(
        self,
        *,
        frontend_dir: str | Path | None = None,
        api_base_url: str = "http://127.0.0.1:8080",
    ) -> None:
        self.frontend_dir = resolve_frontend_dir(frontend_dir)
        self.api_base_url = api_base_url.rstrip("/")

    async def serve(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 3000,
        on_ready: Callable[[str, int], None] | None = None,
    ) -> None:
        listener = await anyio.create_tcp_listener(local_host=host, local_port=port)
        sock = listener.extra(anyio.abc.SocketAttribute.raw_socket)
        bound_host, bound_port = sock.getsockname()[:2]
        if on_ready is not None:
            on_ready(str(bound_host), int(bound_port))

        async def _handle(conn: SocketStream) -> None:
            async with conn:
                raw = await conn.receive(8192)
                if not raw:
                    return
                first_line = raw.split(b"\r\n", 1)[0].decode("latin-1")
                parts = first_line.split(" ")
                if len(parts) < 2:
                    return
                method, req_path = parts[0].upper(), parts[1]
                if method not in {"GET", "HEAD"}:
                    body = b"Method Not Allowed"
                    await conn.send(
                        f"HTTP/1.1 405 Method Not Allowed\r\nContent-Length: {len(body)}\r\n"
                        f"Connection: close\r\n\r\n".encode("ascii") + body
                    )
                    return

                asset = read_frontend_asset(
                    self.frontend_dir, req_path, api_base_url=self.api_base_url
                )
                if asset is None:
                    body = b"Not Found"
                    await conn.send(
                        f"HTTP/1.1 404 Not Found\r\nContent-Length: {len(body)}\r\n"
                        f"Connection: close\r\n\r\n".encode("ascii") + body
                    )
                    return

                content, ctype = asset
                head = (
                    f"HTTP/1.1 200 OK\r\n"
                    f"Content-Type: {ctype}\r\n"
                    f"Content-Length: {len(content)}\r\n"
                    f"Cache-Control: no-cache\r\n"
                    f"Connection: close\r\n\r\n"
                ).encode("ascii")
                await conn.send(head if method == "HEAD" else head + content)

        try:
            await listener.serve(_handle)
        finally:
            await listener.aclose()


def serve_frontend(
    *,
    host: str = "127.0.0.1",
    port: int = 3000,
    api_base_url: str = "http://127.0.0.1:8080",
    frontend_dir: str | Path | None = None,
    on_ready: Any | None = None,
) -> None:
    """Launch the standalone `frontend/` static server pointed at `api_base_url`."""
    server = FrontendServer(frontend_dir=frontend_dir, api_base_url=api_base_url)
    anyio.run(lambda: server.serve(host=host, port=port, on_ready=on_ready))


__all__ = [
    "FrontendServer",
    "read_frontend_asset",
    "resolve_frontend_dir",
    "serve_frontend",
]
