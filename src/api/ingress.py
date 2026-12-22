"""Bound multipart work before FastAPI spools files; accept local browser origins only."""
import re
from starlette.datastructures import Headers, MutableHeaders
from starlette.exceptions import HTTPException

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
        async def private(message):
            if message["type"] == "http.response.start":
                response = MutableHeaders(scope=message)
                response["cache-control"] = "private, no-store"
                response["x-content-type-options"] = "nosniff"
                response["cross-origin-resource-policy"] = "same-origin"
                response["referrer-policy"] = "no-referrer"
            await send(message)

        return await self.guard(scope, receive, private)

    async def guard(self, scope, receive, send):
        headers = Headers(scope=scope)
        origin = headers.get("origin")
        host = headers.get("host", "").lower()
        peer = scope.get("client")
        if (not peer or peer[0] not in {"127.0.0.1", "::1"}
                or not re.fullmatch(r"(localhost|127\.0\.0\.1|\[::1\])(:[0-9]{1,5})?", host)
                or any(len(headers.getlist(k)) > 1 for k in
                       ("host", "origin", "content-type", "content-length", "sec-fetch-site"))
                or headers.get("sec-fetch-site", "none") not in {"same-origin", "none"}
                or (origin is not None and origin != f"{scope['scheme']}://{host}")):
            return await JSONResponse({"detail":"Local access required."}, 403)(scope, receive, send)
        if scope["method"] not in {"POST", "PATCH", "PUT", "DELETE"}:
            return await self.app(scope, receive, send)
        path = scope["path"]
        multipart = headers.get("content-type", "").partition(";")[0].strip().lower() == "multipart/form-data"
        archive = path in {"/cases/import", "/cases/packages/verify"}
        upload = path in {"/jobs", "/forensics/compare", "/forensics/lens", "/forensics/stress"} or bool(
            re.fullmatch(r"/cases/[a-f0-9]{32}/evidence", path))
        if multipart and not upload:
            return await JSONResponse({"detail":"Unexpected multipart body."}, 415)(scope, receive, send)
        size = 256 * 1024
        if multipart:
            size = self.job_limit if path == "/jobs" else 48 * 1024**2 + 65536
        elif archive:
            size = 48 * 1024**2
        too_large = JSONResponse({"detail":{"code":"file_size","message":"Request body exceeds limit."}}, 413)
        length = headers.get("content-length","")
        if length and (not length.isascii() or not length.isdecimal() or len(length)>12 or int(length)>size):
            return await too_large(scope, receive, send)
        heavy = multipart or archive
        if heavy and self.active >= 2:
            return await JSONResponse({"detail":"Upload validation is busy."}, 429)(scope, receive, send)
        self.active += int(heavy)
        seen = 0

        async def limited():
            nonlocal seen
            msg = await receive()
            seen += len(msg.get("body",b""))
            if seen > size:
                if not multipart:
                    raise HTTPException(413, "Request exceeds limit.")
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
            self.active -= int(heavy)
