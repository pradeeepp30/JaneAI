"""Process-local execution budgets for the single detector worker."""
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, Future
from contextvars import copy_context
from collections import OrderedDict, Counter, deque
from src.api.identity import owner

import psutil
import torch
from fastapi import HTTPException

from src.models.wrapper import ModelWrapper

CACHE_BYTES = int(os.getenv("JANE_MODEL_CACHE_MIB", "4096")) * 1024**2
GPU_MIB = int(os.getenv("JANE_GPU_BUDGET_MIB", "0"))
TIMEOUT = int(os.getenv("JANE_JOB_TIMEOUT_SECONDS", "900"))
MAX_JOBS = max(1, int(os.getenv("JANE_MAX_JOBS", "8")))


class BoundedWorker:
    """Round robin by account at task boundaries on a single GPU thread."""
    def __init__(self, capacity):
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="detector")
        self.capacity = capacity
        self.lock = threading.Lock()
        self.queues = OrderedDict()
        self.counts = Counter()
        self.last = None
        self.closed = False

    def submit(self, fn, /, *args, **kwargs):
        user = owner()
        future = Future()
        with self.lock:
            if self.closed:
                raise RuntimeError("Worker stopped")
            if sum(self.counts.values()) >= self.capacity or self.counts[user] >= 4:
                raise HTTPException(429, "Local inference queue or account quota reached.")
            self.counts[user] += 1
            self.queues.setdefault(user, deque()).append((future,copy_context(),fn,args,kwargs))
            self.executor.submit(self.dispatch)
        return future

    def dispatch(self):
        with self.lock:
            if not self.queues:
                return
            if self.last in self.queues:
                self.queues.move_to_end(self.last)
            user, queue = self.queues.popitem(last=False)
            self.last = user
            future, ctx, fn, args, kwargs = queue.popleft()
            if queue:
                self.queues[user] = queue
        try:
            if not future.set_running_or_notify_cancel():
                return
            try:
                value = ctx.run(fn,*args,**kwargs)
            except BaseException as error:
                future.set_exception(error)
            else:
                future.set_result(value)
        finally:
            with self.lock:
                self.counts[user] -= 1
                if not self.counts[user]:
                    del self.counts[user]

    def shutdown(self, wait=True, cancel_futures=False):
        with self.lock:
            self.closed = True
            waiting = [entry for queue in self.queues.values() for entry in queue] if cancel_futures else []
            if cancel_futures:
                self.queues.clear()
        for future, ctx, *_ in waiting:
            ctx.run(future.cancel)
        self.executor.shutdown(wait=wait, cancel_futures=cancel_futures)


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



class WorkerClassifier(ModelWrapper):
    """Reuse immutable CPU storage only for the two inference-only DINO passes."""

    _host_state = None
    cancel_check = None
    fallback_cache = None

    def load(self):
        if self.cancel_check:
            self.cancel_check()
            if self.device.type == "cpu" and self.fallback_cache is not None:
                # On CUDA retry reclaim cold CPU weights before allocating activations.
                free = psutil.virtual_memory().available
                if free < 2 * 1024**3:
                    trim_cache(self.fallback_cache, keep=self, reserve=CACHE_BYTES)
                    self.cancel_check()
            if (self.is_loaded and self.device.type == "cuda"
                    and self.spec.architecture in {"bfree", "dda"}):
                if self._host_state is not None:
                    # execute() already placed this model before predict_proba().
                    return
                if psutil.virtual_memory().available > self.resident_weight_bytes + 2 * 1024**3:
                    state = self.model.state_dict()
                    if all(t.device.type == "cpu" for t in state.values()):
                        # Detached views keep the original CPU storage alive during .to().
                        self._host_state = state
        super().load()

    def offload(self):
        state, self._host_state = self._host_state, None
        try:
            if state is not None:
                self.model.load_state_dict(state, strict=True, assign=True)
        finally:
            # Handles non-persistent buffers, cold loads, CPU retry and Grad-CAM.
            super().offload()
