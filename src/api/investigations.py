
"""Additive, local-only JANE AI investigation endpoints."""
import asyncio
import csv
import io
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import Response
from PIL import Image, ImageEnhance, ImageFilter
from pydantic import BaseModel, Field, StringConstraints
from starlette.requests import Request

from src.api import cases
from src.data.investigation import compare, inspect_region, open_image
from src.models.registry import PROJECT_ROOT, load_app_config

router = APIRouter()
CaseId = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{32}$")]
MAX_IMAGE = 24 * 1024 * 1024
downloads = {}
download_lock = threading.Lock()
downloads_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="checkpoint")
stress_slot = threading.BoundedSemaphore(1)


async def read_image(file):
    try:
        data = await file.read(MAX_IMAGE+1)
    finally:
        await file.close()
    if not data or len(data) > MAX_IMAGE:
        raise HTTPException(413, "Choose an image under 24 MB.")
    return data


def checked(operation, *args):
    try:
        return operation(*args)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    except (OSError, ValueError, TypeError, OverflowError, Image.DecompressionBombError,
            Image.DecompressionBombWarning) as exc:
        raise HTTPException(422, str(exc)) from exc


@router.post("/forensics/compare")
async def comparison(reference: UploadFile = File(...), candidate: UploadFile = File(...)):
    first, second = await read_image(reference), await read_image(candidate)
    return await asyncio.to_thread(checked, compare, first, second)


@router.post("/forensics/lens")
async def lens(file: UploadFile = File(...), x: int = Form(...), y: int = Form(...)):
    data = await read_image(file)
    return await asyncio.to_thread(checked, inspect_region, data, x, y)


class CaseTitle(BaseModel):
    title: str = Field(min_length=1, max_length=160, pattern=r"\S")


class CaseEvent(BaseModel):
    note: str | None = Field(default=None, min_length=1, max_length=4000, pattern=r"\S")
    job_id: CaseId | None = None
    region: tuple[int, int, int, int] | None = None
    evidence_digest: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")


@router.get("/cases")
def case_list():
    return cases.list_cases()


@router.post("/cases", status_code=201)
def new_case(body: CaseTitle):
    return cases.create(body.title.strip())


@router.post("/cases/import")
async def import_case(request: Request):
    payload = bytearray()
    async for chunk in request.stream():
        payload.extend(chunk)
        if len(payload) > cases.MAX_ARCHIVE:
            raise HTTPException(413, "Case archive exceeds the 48 MiB import limit.")
    return await asyncio.to_thread(checked, lambda: cases.reopen(json.loads(payload)))


@router.get("/cases/{case_id}")
def case_details(case_id: CaseId):
    return checked(cases.read, case_id)


@router.post("/cases/{case_id}")
def case_event(case_id: CaseId, body: CaseEvent):
    from src.api.server import get_job

    if body.job_id:
        job = get_job(body.job_id)
        if job["status"] != "completed":
            raise HTTPException(409, "Finish analysis before attaching evidence.")
        result = job["result"]
        return checked(cases.append, case_id, "analysis", {"job_id": job["id"],
                       "filename": job["filename"], "created": job["created"], "result": result, "events": job["events"]})
    if body.region and body.evidence_digest and body.note:
        case = checked(cases.read, case_id)
        event = next((event for event in case["events"] if event["digest"] == body.evidence_digest and event["kind"] == "analysis"), None)
        size = ((event or {}).get("payload", {}).get("result", {}).get("file_properties") or {})
        w, h = size.get("width", 0), size.get("height", 0)
        if str(size.get("exif", {}).get("orientation", "")) in {"5", "6", "7", "8"}:
            w, h = h, w
        x, y, right, bottom = body.region
        if not (0 <= x < right <= w and 0 <= y < bottom <= h):
            raise HTTPException(422, "Tag coordinates must be inside the attached image.")
        return checked(cases.append, case_id, "region", {"text": body.note.strip(),
                       "box": body.region, "evidence_digest": body.evidence_digest})
    if body.note and not body.region and not body.evidence_digest:
        return checked(cases.append, case_id, "note", {"text": body.note.strip()})
    raise HTTPException(422, "Attach a completed run, add a note, or tag an attached image region.")


@router.get("/benchmarks")
def benchmarks():
    from collections import defaultdict
    from statistics import mean
    from sklearn.metrics import average_precision_score

    allowed = {"Hybrid probe": ("hybrid_probe", "report.json"),
               "Multi-stream development": ("multistream-development", "report.json"),
               "Robustness benchmark": ("robustness", "metrics.csv"),
               "Combined detector evaluation": ("combined_evaluation", "report.json")}
    reports = {}
    for name, parts in allowed.items():
        path = PROJECT_ROOT.joinpath("results", *parts)
        if not path.is_file():
            continue
        try:
            with path.open(newline="", encoding="utf-8-sig") as stream:
                reports[name] = json.load(stream) if path.suffix == ".json" else list(csv.DictReader(stream))
        except (OSError, ValueError):
            continue
    predictions = PROJECT_ROOT / "results/hybrid_probe/predictions.json"
    if predictions.is_file() and "Hybrid probe" in reports:
        datasets = defaultdict(list)
        for entry in json.loads(predictions.read_text(encoding="utf-8")):
            datasets[entry["cohort"], entry["model"]].append(entry)
        for row in reports["Hybrid probe"]["metrics"]:
            records = datasets.get((row["cohort"], row["model"]), [])
            labels = [entry["label"] for entry in records]
            masks = [entry["iou"] for entry in records if entry["iou"] is not None]
            row["pixel_f1"] = mean(2*iou/(1+iou) for iou in masks) if masks else None
            row["auprc"] = float(average_precision_score(labels, [entry["score"] for entry in records])) if len(set(labels)) == 2 else None
    return {"reports": reports}


def download_model(spec):
    from huggingface_hub import snapshot_download
    from huggingface_hub.utils import LocalEntryNotFoundError
    from tqdm.auto import tqdm

    class DownloadProgress(tqdm):
        def update(self, n=1):
            refreshed = super().update(n)
            if self.total:
                with download_lock:
                    downloads[spec.name].update(files_done=self.n, files_total=self.total)
            return refreshed

    try:
        def cache_state(folder):
            snapshot = Path(folder)
            if not (snapshot / "config.json").is_file():
                return []
            single = snapshot / "model.safetensors"
            if single.is_file():
                return [single]
            index = snapshot / "model.safetensors.index.json"
            if not index.is_file():
                return []
            paths = set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
            return [snapshot / name for name in paths] if paths and all(
                Path(name).name == name and name.endswith(".safetensors") and (snapshot / name).is_file()
                for name in paths) else []

        weights = []
        try:
            folder = snapshot_download(spec.source, revision=spec.revision, local_files_only=True)
            weights = cache_state(folder)
        except LocalEntryNotFoundError:
            pass
        if not weights and os.environ.get("HF_HUB_OFFLINE") != "1":
            # Only catalogued, pinned revisions are eligible. The inference process loads reviewed code.
            folder = snapshot_download(spec.source, revision=spec.revision,
                              allow_patterns=["*.safetensors", "*.json", "*.txt", "*.model"],
                              max_workers=2, tqdm_class=DownloadProgress, etag_timeout=8)
            weights = cache_state(folder)
        if not weights:
            raise ValueError("No verified tensor weight files found at the pinned revision.")
        outcome = {"status": "completed", "revision": spec.revision,
                   "weight_bytes": sum(path.stat().st_size for path in weights)}
    except Exception as exc:
        outcome = {"status": "failed", "error": type(exc).__name__}
    with download_lock:
        downloads[spec.name] = outcome


class ModelRequest(BaseModel):
    name: str = Field(min_length=1, max_length=160)


@router.get("/model-downloads")
def download_state():
    with download_lock:
        return dict(downloads)


@router.post("/model-downloads", status_code=202)
def queue_download(body: ModelRequest):
    spec = next((item for item in load_app_config().models if item.name == body.name), None)
    if spec is None or spec.is_local or not spec.revision:
        raise HTTPException(422, "Choose a revision-pinned Hugging Face checkpoint from the catalog.")
    with download_lock:
        if downloads.get(spec.name, {}).get("status") != "downloading":
            downloads[spec.name] = {"status": "downloading", "revision": spec.revision}
            downloads_pool.submit(download_model, spec)
        return dict(downloads[spec.name])


def stress_inference(content, spec):
    """Evaluate a selected whole-image detector on bounded, derived copies."""
    from src.api.server import wrappers
    from src.models.wrapper import ModelWrapper
    from src.utils.device import get_device

    source = open_image(content)
    source.thumbnail((768, 768), Image.Resampling.LANCZOS)
    if min(source.size) < 64:
        raise ValueError("Use an image with both sides at least 64 pixels.")
    width, height = source.size
    versions = [("Reference", source)]
    for quality in (90, 65, 40):
        jpeg = io.BytesIO()
        source.save(jpeg, "JPEG", quality=quality)
        with Image.open(jpeg) as version:
            versions.append((f"JPEG quality {quality}", version.copy()))
    versions += [
        ("Resize to 75%", source.resize((round(width*.75), round(height*.75)), Image.Resampling.LANCZOS)),
        ("Center crop", source.crop((width//10, height//10, width-width//10, height-height//10))),
        ("Gaussian blur", source.filter(ImageFilter.GaussianBlur(1.5))),
        ("Brightness +15%", ImageEnhance.Brightness(source).enhance(1.15)),
        ("Contrast -15%", ImageEnhance.Contrast(source).enhance(.85)),
        ("Saturation +15%", ImageEnhance.Color(source).enhance(1.15)),
    ]
    detector = wrappers.get(spec.name)
    if detector is None or detector.spec != spec:
        detector = ModelWrapper(spec, get_device())
        wrappers[spec.name] = detector
    data = []
    try:
        detector.load()
        for name, image in versions:
            start = time.monotonic()
            score = float(detector.predict_proba([image], batch_size=1)[0])
            data.append({"variant": name, "score": score, "seconds": time.monotonic()-start})
    finally:
        detector.offload()
    return {"model": spec.name, "device": str(detector.device),
            "rows": [{**row, "delta": row["score"]-data[0]["score"]} for row in data],
            "reference_size": [width, height],
            "limitations": "Raw model responses on derived copies. These measurements describe sensitivity and do not establish manipulation."}


@router.post("/forensics/stress")
async def stress(file: UploadFile = File(...), model: str = Form(...)):
    from src.api.server import pool
    from src.models.combined import WHOLE_ARCHITECTURES

    spec = next((item for item in load_app_config().models if item.name == model and item.architecture in WHOLE_ARCHITECTURES), None)
    if spec is None:
        raise HTTPException(422, "Select a catalogued whole-image detector.")
    source = await read_image(file)
    if not stress_slot.acquire(blocking=False):
        raise HTTPException(429, "A robustness analysis is already waiting or running.")
    try:
        pending = pool.submit(checked, stress_inference, source, spec)
    except RuntimeError as exc:
        stress_slot.release()
        raise HTTPException(503, "The selected detector could not complete the stress run.") from exc
    pending.add_done_callback(lambda _: stress_slot.release())
    try:
        return await asyncio.wrap_future(pending)
    except RuntimeError as exc:
        raise HTTPException(503, "The selected detector could not complete the stress run.") from exc


@router.get("/cases/{case_id}/pdf")
def case_report(case_id: CaseId):
    from src.api.reports import build_report

    case = checked(cases.read, case_id)
    return Response(checked(build_report, case), media_type="application/pdf",
                    headers={"Content-Disposition": f'attachment; filename="JANE-AI-{case_id}.pdf"'})


@router.get("/jobs/{job_id}/pdf")
def job_report(job_id: CaseId):
    from src.api.server import get_job
    from src.api.reports import build_report

    job = get_job(job_id)
    if not job["result"]:
        raise HTTPException(409, "Finish analysis before exporting a report.")
    report = {"case_id": job_id, "events": [{"kind": "analysis", "timestamp": job["created"],
               "payload": {"result": job["result"], "events": job["events"]}}]}
    return Response(checked(build_report, report), media_type="application/pdf",
                    headers={"Content-Disposition": f'attachment; filename="JANE-AI-{job_id}.pdf"'})

