"""Bound multipart work before FastAPI spools files; accept local browser origins only."""
from urllib.parse import urlsplit

from starlette.datastructures import Headers
from starlette.formparsers import MultiPartException
from starlette.responses import JSONResponse

from src.data.ingestion import MAX_BYTES
from src.models.registry import load_app_config


class UploadGuard:
    def __init__(self, app):
        self.app = app
        self.active = 0
        self.job_limit = max(MAX_BYTES, load_app_config().video.max_file_size_mb * 1024**2) + 65536

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        headers = Headers(scope=scope)
        origin = headers.get("origin")
        def local(value):
            try:
                return urlsplit(value).hostname in {"localhost", "127.0.0.1", "::1"}
            except ValueError:
                return False

        peer = scope.get("client")
        if (peer and peer[0] not in {"127.0.0.1", "::1"}) or not local("//" + headers.get("host","")) or (origin and not local(origin)):
            return await JSONResponse({"detail":"Local access required."}, 403)(scope, receive, send)
        if scope["method"] != "POST" or "multipart/form-data" not in headers.get("content-type","").lower():
            return await self.app(scope, receive, send)
        size = self.job_limit if scope["path"] == "/jobs" else 48 * 1024**2 + 65536
        too_large = JSONResponse({"detail":{"code":"file_size","message":"Multipart body exceeds limit."}}, 413)
        length = headers.get("content-length","")
        if length and (not length.isdecimal() or len(length)>12 or int(length)>size):
            return await too_large(scope, receive, send)
        if self.active >= 2:
            return await JSONResponse({"detail":"Upload validation is busy."}, 429)(scope, receive, send)
        self.active += 1
        seen = 0

        async def limited():
            nonlocal seen
            msg = await receive()
            seen += len(msg.get("body",b""))
            if seen > size:
                # Starlette closes partially spooled files when it catches this exception.
                raise MultiPartException("Upload exceeds the byte limit.")
            return msg

        async def respond(msg):
            if seen <= size:
                await send(msg)
            elif msg["type"] == "http.response.start":
                await too_large(scope, receive, send)
        try:
            return await self.app(scope, limited, respond)
        finally:
            self.active -= 1
