"""Spatial contracts, actual checkpoint forwards, and API-compatible lens inputs."""
import base64
import io

import numpy as np
import pytest
import torch
from PIL import Image

from src.data.investigation import inspect_region
from src.models.catnet import ROOT, FILES, input_tensor, load_catnet, read_jpeg, run_catnet
from src.models.local_edits import LocalEditDetector
from src.models.localization import spatial_record
from src.models.registry import PROJECT_ROOT
from src.models.tiled_edits import tiled_map


def sample():
    image = Image.fromarray(np.random.default_rng(201).integers(0,256,(128,192,3),dtype=np.uint8))
    output = io.BytesIO()
    image.save(output,"JPEG")
    return output.getvalue()


def test_raw_regions_and_precision():
    grid = np.zeros((12,8),np.float32)
    grid[2:5,3:6] = .73
    out = spatial_record("trufor",dict(anomaly=grid,reliability=grid*.25,analyzed_size=[8,12]),
                         dict(width=120,height=80,exif={"orientation":"6"}),(80,120),.7)
    assert out["raw_regions"][0]["box"] == [30,20,60,50]
    assert out["coordinates"]["encoded_size"] == [120,80]
    decoded = Image.open(io.BytesIO(base64.b64decode(out["raw_map"].split(",")[1])))
    np.testing.assert_allclose(np.array(decoded)/65535,grid,atol=1/65535)
    assert out["reliability"] != out["raw_map"]


def test_region_controls_and_cancellation():
    data = sample()
    region = inspect_region(data,32,50,12,75,"gaussian")
    assert region["box"] == [20,38,45,63]
    assert region["jpeg_quantization_tables"] and "Local contrast" in region["maps"]
    assert region["statistics"]["mean_absolute_residual"] > 0
    with pytest.raises(ValueError):
        inspect_region(data,0,0,10000)
    def cancel():
        raise InterruptedError()
    with pytest.raises(InterruptedError):
        tiled_map(None,Image.new("RGB",(600,600)),(80,80),cancel)


@torch.inference_mode()
def test_real_trufor_reference_forward():
    if not (PROJECT_ROOT/"checkpoints/trufor/model.safetensors").is_file():
        pytest.skip("TruFor checkpoint unavailable")
    detector = LocalEditDetector("cpu")
    image = Image.open(io.BytesIO(sample())).convert("RGB")
    adapted = detector.predict(image)
    tensor = torch.tensor(np.asarray(image).transpose(2,0,1),dtype=torch.float)[None]/256.
    logits, conf, det, _ = detector.model(tensor)
    np.testing.assert_allclose(adapted["anomaly"],logits[0].softmax(0)[1],atol=1e-6)
    np.testing.assert_allclose(adapted["reliability"],conf.sigmoid()[0,0],atol=1e-6)
    assert adapted["score"] == pytest.approx(det.sigmoid().item(),abs=1e-7)


@torch.inference_mode()
def test_real_catnet_reference_response():
    pytest.importorskip("jpeglib")
    if not all((ROOT/file).is_file() for file in FILES):
        pytest.skip("CAT-Net checkpoint unavailable")
    data = sample()
    rgb, coefficients, qt, _, size = read_jpeg(data)
    adapted,_ = run_catnet(data,"cpu",lambda:None)
    stamps = tuple((p.stat().st_size,p.stat().st_mtime_ns) for p in (ROOT/f for f in FILES))
    logits = load_catnet(stamps)(input_tensor(rgb,coefficients),torch.tensor(qt)[None,None])
    restored = torch.nn.functional.interpolate(logits,size=coefficients.shape,mode="bilinear",align_corners=False)
    reference = restored[0].softmax(dim=0)[1].numpy()
    np.testing.assert_allclose(adapted["anomaly"],reference,atol=1e-6)
    assert tuple(reversed(adapted["anomaly"].shape)) == size
    assert "reliability" not in adapted
def test_manifest_rejects_cross_split_families_and_measures_ignored_pixels(tmp_path):
    import csv
    import hashlib
    from scripts.evaluate_localization import evaluate
    image = tmp_path/"mask.png"
    Image.fromarray(np.uint8([[255,0],[127,0]])).save(image)
    digest = hashlib.sha256(image.read_bytes()).hexdigest()
    np.save(tmp_path/"scores.npy",np.array([[.8,.1],[.9,.2]]))
    row=dict(path=image.name,mask=image.name,prediction="scores.npy",source_group="family",split="test",
             cohort="geometry unit fixture",sha256=digest,mask_sha256=digest)
    manifest=tmp_path/"manifest.csv"
    with manifest.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=row)
        writer.writeheader()
        writer.writerow(row)
    report=evaluate(manifest,"test",.5,.5,127)
    assert report["images"][0]["pixel"]["iou"]==1
    with manifest.open("a",newline="") as f:
        csv.DictWriter(f,fieldnames=row).writerow({**row,"split":"calibration"})
    with pytest.raises(ValueError,match="cross-split"):
        evaluate(manifest,"test",.5,.5,127)

@pytest.mark.parametrize("transform",["resize","crop","rotate","jpeg","change","perspective","unrelated"])
def test_comparison_geometry(transform):
    import cv2
    from src.data.investigation import compare
    rng=np.random.default_rng(612)
    base = rng.integers(0,255,(320,380,3),dtype=np.uint8)
    base=cv2.GaussianBlur(base,(3,3),0)
    first=Image.fromarray(base)
    second=first.copy()
    if transform=="resize":
        second=second.resize((304,256))
    if transform=="crop":
        second=second.crop((24,24,350,304))
    if transform=="rotate":
        second=second.rotate(7)
    if transform=="change":
        second.paste((0,0,0),(110,82,170,140))
    if transform=="perspective":
        corners=np.float32([[0,0],[379,0],[379,319],[0,319]])
        target=np.float32([[12,4],[350,21],[373,306],[3,285]])
        second=Image.fromarray(cv2.warpPerspective(base,cv2.getPerspectiveTransform(corners,target),(380,320)))
    if transform=="unrelated":
        second=Image.new("RGB",first.size)
    a,b=io.BytesIO(),io.BytesIO()
    first.save(a,"PNG")
    second.save(b,"JPEG" if transform=="jpeg" else "PNG")
    result=compare(a.getvalue(),b.getvalue())
    if transform=="unrelated":
        assert result["alignment"]["status"]=="unreliable"
        assert "ssim" not in result
    else:
        assert result["alignment"]["status"]=="aligned"
        assert result["ssim"]>.5
        if transform=="change":
            assert any(x<=110<x+w and y<=82<y+h for x,y,w,h in result["regions"])


def test_continuous_artifact_has_job_lifetime(monkeypatch):
    from fastapi import HTTPException
    from src.api.server import jobs,delete_job,localization_array
    import time
    raster=np.array([[.12345]],dtype=np.float32)
    job_id="a"*32
    monkeypatch.setitem(jobs,job_id,dict(status="completed",finished=time.time(),_localization_arrays={("trufor","anomaly"):raster}))
    download=localization_array(job_id,"trufor","anomaly")
    np.testing.assert_array_equal(np.load(io.BytesIO(download.body),allow_pickle=False),raster)
    delete_job(job_id)
    with pytest.raises(HTTPException) as missing:
        localization_array(job_id,"trufor","anomaly")
    assert missing.value.status_code==404

def test_worker_recovers_from_injected_localizer_oom_with_real_cpu_forward(monkeypatch):
    """Unit fault injection on the first call; the successful forward uses real weights."""
    from src.api.multistream import collect_assessment
    from src.models import localization
    if not torch.cuda.is_available() or not (PROJECT_ROOT/"checkpoints/trufor/model.safetensors").is_file():
        pytest.skip("CUDA and TruFor required")
    original = localization.run_localizer
    devices = []
    def fail_cuda(name,device,image,jpeg,check):
        devices.append(device)
        if device.startswith("cuda"):
            raise torch.cuda.OutOfMemoryError("Injected unit-test allocation failure")
        return original(name,device,image,jpeg,check)
    monkeypatch.setattr(localization,"run_localizer", fail_cuda)
    job=dict(progress=0,events=[],cancelled=False)
    data=sample()
    image=Image.open(io.BytesIO(data)).convert("RGB")
    result=dict(options=dict(localizers=["trufor"]),models={},file_properties=dict(width=image.width,height=image.height))
    assessment=collect_assessment(job,result,image,image,{},data)
    assert devices==["cuda","cpu"]
    assert assessment["localizations"]["trufor"]["reliability"]
    assert job["detector_runs"]["TruFor"]["fallback"]
    assert job["detector_runs"]["CAT-Net v2"]["status"]=="skipped"
