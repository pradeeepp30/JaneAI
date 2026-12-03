"""Process-local execution budgets for the single detector worker."""
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import psutil
import torch
from fastapi import HTTPException

CACHE_BYTES = int(os.getenv("JANE_MODEL_CACHE_MIB", "4096")) * 1024**2
GPU_MIB = int(os.getenv("JANE_GPU_BUDGET_MIB", "0"))
TIMEOUT = int(os.getenv("JANE_JOB_TIMEOUT_SECONDS", "900"))
MAX_JOBS = max(1, int(os.getenv("JANE_MAX_JOBS", "8")))


class BoundedWorker(ThreadPoolExecutor):
    def __init__(self, capacity):
        super().__init__(max_workers=1, thread_name_prefix="detector")
        self.slots = threading.BoundedSemaphore(capacity)

    def submit(self, fn, /, *args, **kwargs):
        if not self.slots.acquire(blocking=False):
            raise HTTPException(429, "Local inference queue is full.")
        try:
            future = super().submit(fn, *args, **kwargs)
        except BaseException:
            self.slots.release()
            raise
        future.add_done_callback(lambda _: self.slots.release())
        return future


def memory_snapshot():
    vm = psutil.virtual_memory()
    reading = {"process_rss_bytes": psutil.Process().memory_info().rss,
               "system_available_bytes": vm.available, "system_total_bytes": vm.total,
               "gpu_free_bytes": None, "gpu_total_bytes": None}
    if torch.cuda.is_available():
        reading["gpu_free_bytes"], reading["gpu_total_bytes"] = torch.cuda.mem_get_info()
    return reading


def gpu_peaks(job):
    """Merge intervals separated by per-classifier peak-counter resets on the serialized worker."""
    if torch.cuda.is_available():
        for key, query in (("peak_allocated_bytes", torch.cuda.max_memory_allocated),
                           ("peak_reserved_bytes", torch.cuda.max_memory_reserved)):
            job.setdefault("_gpu", {})[key] = max(job.get("_gpu", {}).get(key, 0), query())


def configure_gpu():
    if GPU_MIB and torch.cuda.is_available():
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1., GPU_MIB * 1024**2 / total))


def trim_cache(wrappers, keep=None, reserve=0):
    loaded = sorted((w for w in list(wrappers.values()) if w.is_loaded),
                    key=lambda w: w.last_used)
    total = sum(w.resident_weight_bytes for w in loaded)
    for wrapper in loaded:
        if total + reserve <= CACHE_BYTES:
            break
        if wrapper is not keep:
            total -= wrapper.resident_weight_bytes
            wrapper.evict()


def expired(job, ttl):
    finished = job.get("finished")
    return finished is not None and time.time() - finished > ttl
