"""Operational entry point around the sealed JANE worker."""
import asyncio
from contextlib import asynccontextmanager
from contextvars import ContextVar
import logging
import re
import time
import uuid

import torch
from starlette.datastructures import Headers, MutableHeaders
from starlette.middleware import Middleware
from starlette.responses import JSONResponse

from deploy import telemetry as stats
from src.api.runtime import WorkerClassifier
from src.api import case_batches, identity, server
from src.models.checkpoints import inventory
from src.models.registry import load_app_config

app=server.app
analysis=server.run_analysis
evict=WorkerClassifier.evict
recover=case_batches.recover_all
original_lifespan=app.router.lifespan_context
lookup=identity.lookup
poll=ContextVar("health_poll",default=False)


def idle_safe_lookup(token,touch=True):
    # SessionGuard delegates to a thread with the request context copied.
    return lookup(token,touch and not poll.get())


def observed_analysis(job,*args,**kwargs):
    start=stats.active_since=time.monotonic()
    try:
        return analysis(job,*args,**kwargs)
    except torch.cuda.OutOfMemoryError:
        stats.fail("cuda_oom")
        torch.cuda.empty_cache()
        for key in ("_original","_localization_arrays","crops"):
            job.pop(key,None)
        job.update(status="failed",phase="failed",finished=time.time(),result=None,
                   error="GPU memory exhausted. Retry after reducing workload.")
    except Exception:
        job.update(status="failed",phase="failed",finished=time.time(),result=None,
                   error="Worker failed. Retry the analysis.")
        raise
    finally:
        stats.active_since=None
        try:
            stats.record(job,time.monotonic()-start)
        except (ValueError,TypeError,KeyError,OSError):
            # Telemetry must never convert completed evidence into a failed analysis.
            stats.fail("instrumentation_error")


def observed_evict(self):
    loaded=self.is_loaded
    result=evict(self)
    if loaded:
        with stats.lock:
            stats.counts["evictions"]+=1
    return result


def observed_recovery():
    try:
        recover()
    except Exception:
        stats.recovery_ok=False
        stats.fail("batch_recovery_failed")
        raise


def queue():
    pool=server.pool
    with pool.lock:
        queued=sum(map(len,pool.queues.values()))
        return dict(depth=queued,capacity=pool.capacity,active=sum(pool.counts.values())-queued,
                    closed=pool.closed)


def ready():
    start=stats.active_since
    return (stats.recovery_ok and not server.pool.closed and
            (not start or not server.TIMEOUT or time.monotonic()-start<server.TIMEOUT+60))


def availability():
    result={s.name:inventory(s)["available"] for s in load_app_config().models if s.enabled}
    result.update({m["id"]:m["files_present"] for m in server.localization_inventory()})
    from src.models.edit_ensemble import edit_registry
    result.update({m["name"]:m["available"] for m in edit_registry()["models"]})
    from deploy.readiness import PINS
    from huggingface_hub.constants import HF_HUB_CACHE
    from pathlib import Path
    from src.models.registry import PROJECT_ROOT
    for file,entry in PINS.items():
        kind,name=file.split("/",1)
        if "bendavidsteel" in name:
            label="OpenFake attribution"
        elif name.startswith("detectivesam/"):
            label="DetectiveSAM newer-editor release"
        elif name.startswith("mvssnet/"):
            label="MVSS-Net"
        else:
            continue
        path=(Path(HF_HUB_CACHE) if kind=="hub" else PROJECT_ROOT/"checkpoints")/name
        try:
            present=path.stat().st_size==entry["size"]
        except OSError:
            present=False
        result[label]=result.get(label,True) and present
    return result


@app.get("/system/metrics",include_in_schema=False)
@app.get("/system/health",include_in_schema=False)
def metrics():
    user=identity.current.get()
    if not user or user.role!="admin":
        return JSONResponse({"detail":"Administrator access required."},403)
    return {**stats.snapshot(),"live":True,"ready":ready(),"queue":queue(),"available":availability()}


class RequestLog:
    def __init__(self,app):
        self.app=app

    async def __call__(self,scope,receive,send):
        if scope["type"]!="http":
            return await self.app(scope,receive,send)
        token=stats.rid.set(uuid.uuid4().hex)
        polling=poll.set(scope["path"] in ("/system/health","/system/metrics"))
        start=time.monotonic()
        status=500
        async def output(message):
            nonlocal status
            if message["type"]=="http.response.start":
                status=message["status"]
                MutableHeaders(scope=message)["x-request-id"]=stats.rid.get()
            await send(message)
        try:
            if scope["path"]=="/ready" and scope["method"]=="GET":
                ok=ready()
                return await JSONResponse({"ready":ok},200 if ok else 503)(scope,receive,output)
            return await self.app(scope,receive,output)
        finally:
            if status>=500:
                stats.fail("service_error")
            if status>=400 or scope["method"]!="GET":
                stats.log("http",status=status,elapsed_ms=round((time.monotonic()-start)*1000))
            stats.rid.reset(token)
            poll.reset(polling)


class Admission:
    """Single-event-loop, bounded replay guard. Never cache upload bodies."""
    def __init__(self,app):
        self.app=app
        self.keys={}

    async def __call__(self,scope,receive,send):
        if scope["type"]=="http" and scope["method"]=="POST" and re.fullmatch(
                r"/jobs|/cases/[a-f0-9]{32}/batches(?:/[a-f0-9]{32}/retry)?",scope["path"]):
            user=identity.current.get()
            if not ready():
                return await JSONResponse({"detail":"Worker unavailable"},503)(scope,receive,send)
            key=Headers(scope=scope).get("idempotency-key")
            if key is not None:
                if not re.fullmatch("[a-zA-Z0-9_-]{16,80}",key):
                    return await JSONResponse({"detail":"Invalid submission key"},400)(scope,receive,send)
                now=time.monotonic()
                self.keys={k:t for k,t in self.keys.items() if t>now}
                slot=(user.tenant,user.username,key)
                if slot in self.keys:
                    return await JSONResponse({"detail":"Already submitted. Check existing jobs."},409)(scope,receive,send)
                if len(self.keys)>=2048:
                    return await JSONResponse({"detail":"Submission capacity reached"},429)(scope,receive,send)
                self.keys[slot]=now+max(1800,server.TIMEOUT)
        return await self.app(scope,receive,send)


async def monitor():
    while True:
        try:
            await asyncio.to_thread(stats.sample,identity.legacy().parent)
        except OSError:
            stats.fail("resource_probe_failed")
        await asyncio.sleep(10)


@asynccontextmanager
async def lifespan(application):
    stats.recovery_ok=True
    async with original_lifespan(application):
        task=asyncio.create_task(monitor())
        try:
            yield
        finally:
            stats.recovery_ok=False
            task.cancel()
            await asyncio.gather(task,return_exceptions=True)


class PrivateHandler(logging.Handler):
    def emit(self,record):
        stats.log("application",level=record.levelname)


# Keep log messages from dependency exceptions, local paths and upload details out of stdout.
logger=logging.getLogger("src")
logger.handlers=[PrivateHandler()]
logger.propagate=False
identity.lookup=idle_safe_lookup
server.run_analysis=observed_analysis
WorkerClassifier.evict=observed_evict
case_batches.recover_all=observed_recovery
app.router.lifespan_context=lifespan
# UploadGuard remains outermost. Admission must run only inside SessionGuard.
app.user_middleware.insert(1,Middleware(RequestLog))
app.user_middleware.append(Middleware(Admission))
