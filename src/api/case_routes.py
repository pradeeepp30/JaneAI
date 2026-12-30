"""Typed local case vault, audit, archive, comparison and batch HTTP operations."""
from __future__ import annotations

import asyncio
import json
from typing import Annotated, Literal

from fastapi import APIRouter, File, HTTPException, Query, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel, Field
from starlette.requests import Request

from src.api import case_batches, case_package, cases, evidence_vault as vault
from src.api.investigations import CaseId, CaseTitle, checked, read_image
from src.data.ingestion import Evidence, FORMATS
from src.data.investigation import compare

router = APIRouter(prefix="/cases")
PRIVATE = {"Cache-Control":"no-store","X-Content-Type-Options":"nosniff"}


@router.post("/packages/verify")
async def check_package(request: Request):
    payload=bytearray()
    async for chunk in request.stream():
        if len(payload)+len(chunk)>cases.MAX_ARCHIVE:
            raise HTTPException(413,"Package exceeds 48 MiB.")
        payload.extend(chunk)
    body,blobs=await asyncio.to_thread(checked,lambda:case_package.verify(case_package.parse(payload)))
    return {"state":"verified","case_id":body["history"]["case_id"],"assets":len(blobs)}


class CasePatch(CaseTitle):
    title: str = Field(default='',min_length=1,max_length=160,pattern=r'\S')


@router.patch("/{case_id}")
def edit_case(case_id: CaseId, body: CasePatch):
    return checked(cases.update,case_id,body.model_dump(exclude_unset=True))


@router.delete("/{case_id}")
def delete_case(case_id: CaseId, confirm: Annotated[CaseId,Query()]):
    if confirm != case_id:
        raise HTTPException(422,"Confirm with the exact investigation ID.")
    checked(cases.delete,case_id)
    return {"deleted":True}


@router.post("/{case_id}/evidence",status_code=201)
async def add_evidence(case_id: CaseId, files: Annotated[list[UploadFile],File()]):
    if not 1<=len(files)<=24:
        raise HTTPException(422,"Choose between 1 and 24 image files.")
    originals=[]
    total=0
    for file in files:
        content=await read_image(file)
        total+=len(content)
        if total>48*1024**2:
            raise HTTPException(413,"Evidence upload exceeds 48 MiB.")
        originals.append(await asyncio.to_thread(Evidence.ingest,content,file.filename,file.content_type))
    def save():
        with cases.database() as db:
            vault.editable(db,case_id)
            return [vault.store_evidence(db,case_id,item) for item in originals]
    return {"evidence_ids":await asyncio.to_thread(checked,save)}


@router.get("/{case_id}/evidence")
def list_evidence(case_id: CaseId):
    return checked(vault.list_evidence,case_id)


@router.get("/{case_id}/evidence/{evidence_id}/original")
def get_original(case_id: CaseId,evidence_id: CaseId):
    data,metadata=checked(vault.original,case_id,evidence_id)
    return Response(data,media_type=FORMATS[metadata["format"]][1],headers=PRIVATE)


@router.delete("/{case_id}/evidence/{evidence_id}")
def remove_evidence(case_id: CaseId,evidence_id: CaseId,confirm: Annotated[CaseId,Query()]):
    if confirm!=evidence_id:
        raise HTTPException(422,"Confirm with the exact evidence ID.")
    checked(vault.remove,case_id,evidence_id)
    return {"removed":True}


@router.get("/{case_id}/evidence/{evidence_id}/runs/{run_id}")
def analysis_run(case_id: CaseId,evidence_id: CaseId,run_id: CaseId):
    return checked(vault.run_details,case_id,evidence_id,run_id)


@router.get("/{case_id}/artifacts/{artifact_id}")
def get_artifact(case_id: CaseId,artifact_id: CaseId):
    data,details=checked(vault.artifact,case_id,artifact_id)
    return Response(data,media_type=details["mime"],headers=PRIVATE)


class Verify(BaseModel):
    evidence_id: CaseId | None = None
    artifact_id: CaseId | None = None


@router.post("/{case_id}/verify")
def verify(case_id: CaseId,body: Verify):
    return checked(vault.verify,case_id,body.evidence_id,body.artifact_id)


@router.get("/{case_id}/evidence/{evidence_id}/similar")
def similar(case_id: CaseId,evidence_id: CaseId,threshold: Annotated[int,Query(ge=0,le=64)]=8,
            cross_case: bool=False):
    return checked(vault.search,case_id,evidence_id,threshold,cross_case)


class Pair(BaseModel):
    reference: CaseId
    candidate: CaseId


@router.post("/{case_id}/compare")
def compare_evidence(case_id: CaseId,body: Pair):
    first=checked(vault.original,case_id,body.reference)[0]
    second=checked(vault.original,case_id,body.candidate)[0]
    return checked(compare,first,second)


class Attach(BaseModel):
    job_id: CaseId
    evidence_id: CaseId | None = None


@router.post("/{case_id}/attach",status_code=201)
def attach(case_id: CaseId,body: Attach):
    from src.api.server import get_job
    job=get_job(body.job_id)
    if job["status"]!="completed" or "finished" not in job:
        raise HTTPException(409,"Wait for the analysis worker to finish.")
    return checked(vault.attach_job,case_id,job,body.evidence_id)


class Annotation(BaseModel):
    text: str = Field(min_length=1,max_length=4000,pattern=r"\S")
    evidence_id: CaseId | None = None
    run_id: CaseId | None = None
    revision_of: CaseId | None = None
    box: tuple[int,int,int,int] | None = None
    tags: list[str] = Field(default_factory=list,max_length=20)
    review: Literal["unreviewed","flagged","reviewed"] = "unreviewed"
    detector: str | None = Field(default=None,max_length=160)


@router.post("/{case_id}/annotations")
def annotate(case_id: CaseId,body: Annotation):
    def write():
        with cases.database() as db:
            vault.editable(db,case_id)
            if body.run_id and not body.evidence_id:
                raise ValueError("A run annotation requires its evidence ID.")
            if body.evidence_id:
                evidence=vault.evidence_row(db,case_id,body.evidence_id)
                w,h=json.loads(evidence["details"])["display_size"]
                if body.box:
                    x,y,right,bottom=body.box
                    if not (0<=x<right<=w and 0<=y<bottom<=h):
                        raise ValueError("Coordinates must be inside the oriented source image.")
                if body.run_id and not db.execute("SELECT 1 FROM runs WHERE id=? AND evidence_id=?",
                                                 (body.run_id,body.evidence_id)).fetchone():
                    raise KeyError("Run is unavailable for this evidence.")
            elif body.box:
                raise ValueError("A region annotation requires retained evidence.")
            if body.revision_of and not any(e["kind"] in {"note","region"} and
                e["payload"].get("event_id")==body.revision_of and
                e["payload"].get("evidence_id")==body.evidence_id and e["payload"].get("run_id")==body.run_id
                for e in cases.events_for(db,case_id)):
                raise ValueError("The original annotation is unavailable for this subject.")
            cases.insert(db,case_id,"region" if body.box else "note",
                         dict(body.model_dump(),source="investigator",coordinate_space="oriented display pixels",
                              evidence_digest=evidence["digest"] if body.evidence_id else None))
        return cases.read(case_id)
    return checked(write)


class Relationship(Pair):
    type: Literal["reference","comparison","potential_derivative","unknown","exact_duplicate","visually_similar"]


@router.post("/{case_id}/relationships")
def relate(case_id: CaseId,body: Relationship):
    def save():
        with cases.database() as db:
            vault.editable(db,case_id)
            if body.reference==body.candidate:
                raise ValueError("Pick two evidence records.")
            for item in (body.reference,body.candidate):
                vault.evidence_row(db,case_id,item)
            cases.insert(db,case_id,"relationship",dict(body.model_dump(),source="investigator"))
        return cases.read(case_id)
    return checked(save)


@router.get("/{case_id}/export")
def export(case_id: CaseId):
    return Response(checked(case_package.export,case_id),media_type="application/json",
                    headers={**PRIVATE,"Content-Disposition":f'attachment; filename="JANE-AI-{case_id}.json"'})


class BatchRequest(BaseModel):
    evidence_ids: list[CaseId] = Field(min_length=1,max_length=100)
    options: dict
    reference_evidence_id: CaseId | None = None


@router.get("/{case_id}/batches")
def batches(case_id: CaseId):
    return checked(case_batches.list_batches,case_id)


@router.post("/{case_id}/batches",status_code=202)
def new_batch(case_id: CaseId,body: BatchRequest):
    from src.api.server import Options
    return checked(lambda:case_batches.submit(case_id,body.evidence_ids,Options.model_validate(body.options),body.reference_evidence_id))


@router.get("/{case_id}/batches/{batch_id}")
def batch(case_id: CaseId,batch_id: CaseId):
    return checked(case_batches.detail,case_id,batch_id)


@router.post("/{case_id}/batches/{batch_id}/cancel")
def cancel(case_id: CaseId,batch_id: CaseId):
    return checked(case_batches.cancel,case_id,batch_id)


@router.post("/{case_id}/batches/{batch_id}/retry",status_code=202)
def retry(case_id: CaseId,batch_id: CaseId):
    data=batch(case_id,batch_id)
    if not data["finished"]:
        raise HTTPException(409,"Wait until the source batch is finished.")
    failed = [row["evidence_id"] for row in data["items"] if row["status"]=="failed"]
    if not failed:
        raise HTTPException(409,"This batch has no failed items to retry.")
    return new_batch(case_id,BatchRequest(evidence_ids=failed,options=data["profile"],
        reference_evidence_id=data["profile"].get("reference_evidence_id")))
