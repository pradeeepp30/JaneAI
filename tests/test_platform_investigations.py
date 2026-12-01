import io
import asyncio

import numpy as np
import pytest
from PIL import Image

from src.api import cases
from src.data.investigation import compare, inspect_region, validate_image


def sample(fmt="PNG"):
    buffer = io.BytesIO()
    rgb = np.random.default_rng(9).integers(0, 255, (113, 107, 3), dtype=np.uint8)
    Image.fromarray(rgb).save(buffer, fmt)
    return buffer.getvalue()


def test_comparison_and_pixel_lens():
    data = sample()
    assert validate_image(data) == "PNG"
    comparison = compare(data, data)
    assert comparison["exact_duplicate"] and comparison["ssim"] == 1
    assert comparison["phash_distance"] == 0 and not comparison["regions"]
    lens = inspect_region(data, 0, 0)
    assert lens["box"] == [0, 0, 49, 49]
    assert "High-pass residual" in lens["maps"]
    assert lens["fingerprints"] == comparison["fingerprints"][0]
    assert "JPEG ELA · quality 90" in inspect_region(sample("JPEG"), 32, 32)["maps"]
    with pytest.raises(ValueError):
        inspect_region(data, -1, 0)


def test_case_chain_detects_modified_export(monkeypatch, tmp_path):
    monkeypatch.setenv("JANE_CASE_DB", str(tmp_path / "evidence.sqlite"))
    case = cases.create("Campus photo")
    case = cases.append(case["case_id"], "note", {"text": "Check the reflection"})
    assert cases.reopen(case) == case
    case["events"][1]["payload"]["text"] = "altered"
    with pytest.raises(ValueError, match="does not verify"):
        cases.reopen(case)


def test_case_pdf_and_api_validation(monkeypatch, tmp_path):
    pytest.importorskip("reportlab")
    from fastapi import HTTPException, UploadFile
    from src.api.investigations import CaseEvent, CaseTitle, case_event, case_report, lens, new_case

    monkeypatch.setenv("JANE_CASE_DB", str(tmp_path / "evidence.sqlite"))
    case = new_case(CaseTitle(title="Pixel examination"))
    event = case_event(case["case_id"], CaseEvent(note="Investigate texture"))
    assert len(event["events"]) == 2
    pdf = case_report(case["case_id"])
    assert pdf.headers["content-type"] == "application/pdf"
    assert pdf.body.startswith(b"%PDF-")
    with pytest.raises(HTTPException, match="422"):
        asyncio.run(lens(UploadFile(io.BytesIO(b"invalid"), filename="fake.png"), 0, 0))
