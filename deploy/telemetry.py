"""Bounded, process-local operational data. No payloads, identifiers or detector scores."""
import json
import shutil
import subprocess
import threading
import time
from collections import Counter, deque
from contextvars import ContextVar
from pathlib import Path

import psutil

rid = ContextVar("request_id", default=None)
lock = threading.Lock()
counts = Counter()
failures = deque(maxlen=20)
samples = {"cold": deque(maxlen=64), "warm": deque(maxlen=64)}
detectors = {}
resources = {}
peaks = {}
started = time.monotonic()
active_since = None
recovery_ok = True


def log(event, **data):
    print(json.dumps(dict(time=int(time.time()), event=event, request_id=rid.get(), **data)), flush=True)


def fail(code):
    with lock:
        failures.appendleft(dict(time=int(time.time()), code=code))
        counts[code] += 1
    log("failure", code=code)


def pressure(root=Path("/sys/fs/cgroup")):
    result = {}
    for key in ("memory.current","memory.max","memory.peak","memory.swap.current"):
        try:
            result[key] = int((root/key).read_text())
        except (OSError,ValueError):
            result[key] = None
    for name,keys in (("memory.events",("oom_kill","high","max")),("cpu.stat",("nr_throttled",))):
        try:
            values = dict(line.split() for line in (root/name).read_text().splitlines())
            result.update({k:int(values[k]) for k in keys if k in values})
        except (OSError,ValueError):
            pass
    return result


def gpu():
    try:
        text = subprocess.check_output(["nvidia-smi","--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu",
            "--format=csv,noheader,nounits","-i","0"], timeout=2, stderr=subprocess.DEVNULL, text=True)
        return [int(v.strip()) if v.strip().isdigit() else None for v in text.strip().split(",")]
    except (OSError,subprocess.SubprocessError):
        return [None]*4


def sample(path):
    disk = shutil.disk_usage(path)
    vm = psutil.virtual_memory()
    group = pressure()
    used,limit = group["memory.current"],group["memory.max"]
    warnings = []
    if disk.free < max(2**30,disk.total*.05):
        warnings.append("Low state disk space")
    if (limit and used and used/limit>.9) or vm.percent>90:
        warnings.append("Memory pressure")
    util,vram,total,temp = gpu()
    row = dict(at=int(time.time()),cpu=psutil.cpu_percent(),ram=vm.percent,
               rss=psutil.Process().memory_info().rss,disk_free=disk.free,disk_total=disk.total,
               gpu=util,vram=vram,vram_total=total,temperature=temp,cgroup=group,warnings=warnings)
    with lock:
        resources.update(row)
        for k in ("cpu","ram","rss","gpu","vram","temperature"):
            if row[k] is not None:
                peaks[k]=max(peaks.get(k,0),row[k])


def record(job, seconds):
    perf=job.get("performance",{})
    rows=job.get("detector_runs",{})
    status=job.get("status")
    category="warm" if perf.get("cache_hits") else "cold"
    with lock:
        samples[category].append(seconds)
        counts["runs"]+=1
        counts["cache_hits"]+=perf.get("cache_hits",0)
        counts["cache_misses"]+=perf.get("cache_misses",0)
        peaks["allocated"]=max(peaks.get("allocated",0),perf.get("peak_allocated_bytes") or 0)
        for name,row in rows.items():
            state=row.get("status")
            if state not in ("completed","failed","cancelled","not_applicable","skipped","not_run"):
                state="unknown"
            detectors[name]=dict(status=state,load=row.get("load_seconds"),inference=row.get("inference_seconds"))
            counts["fallback"]+=int(bool(row.get("fallback")))
    if "out of memory" in str(job.get("error") or "").lower():
        fail("memory_exhaustion")
    if (job.get("failure") or {}).get("code")=="timeout":
        fail("timeout")
    elif status=="cancelled":
        fail("cancelled")
    elif status!="completed":
        fail("worker_failed")
    elif any(row.get("status")=="failed" for row in rows.values()):
        fail("partial")
    log("analysis", elapsed_ms=round(seconds*1000), cache=category, completed=status=="completed")


def snapshot():
    with lock:
        failed=sum(counts[k] for k in ("timeout","worker_failed","partial"))
        return dict(uptime=int(time.monotonic()-started), counters=dict(counts),
                    failure_rate=failed/counts["runs"] if counts["runs"] else None,
                    latency={k:dict(n=len(v),mean=sum(v)/len(v) if v else None,last=v[-1] if v else None)
                             for k,v in samples.items()}, peaks=dict(peaks),resources=dict(resources),
                    detectors=dict(detectors),failures=list(failures))
