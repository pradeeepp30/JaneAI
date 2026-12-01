"""Property inspection exposes original headers without turning editable clues into labels."""
import hashlib
import io
import json

from PIL import Image, PngImagePlugin

from src.data.properties import inspect_image


def png(info=None):
    buffer = io.BytesIO()
    Image.new("RGB", (53,37), (30,90,140)).save(buffer, format="PNG", pnginfo=info)
    return buffer.getvalue()


def test_original_file_properties_and_hash_are_exact():
    content = png()
    properties = inspect_image(content, "C:\\private\\portrait.png")
    assert properties["filename"] == "portrait.png"
    assert (properties["width"],properties["height"],properties["format"]) == (53,37,"PNG")
    assert properties["size_bytes"] == len(content)
    assert properties["sha256"] == hashlib.sha256(content).hexdigest()
    assert properties["extension_matches_format"] is True
    assert properties["findings"] == [] and properties["used_in_model_score"] is False
    assert "p_fake" not in properties


def test_renaming_is_only_an_unverified_clue():
    content = png()
    plain = inspect_image(content,"portrait.png")
    renamed = inspect_image(content,"ChatGPT_Image_renamed_real.png")
    assert plain["sha256"] == renamed["sha256"]
    assert any(finding["value"] == "ChatGPT" and finding["source"] == "filename" for finding in renamed["findings"])
    assert renamed["used_in_model_score"] is False
    assert not inspect_image(content,"airplane_gemma.png")["findings"]


def test_png_workflow_and_source_declaration_are_not_verified_credentials():
    info = PngImagePlugin.PngInfo()
    info.add_text("Software","ComfyUI")
    info.add_text("parameters", "Stable Diffusion prompt " + "a"*2000)
    info.add_text("XML:com.adobe.xmp", '<x exif:GPSLatitude="private-coordinate" digitalSourceType="trainedAlgorithmicMedia" c2pa="spoof"/>')
    properties = inspect_image(png(info),"camera_photo.png")
    assert any(f["kind"] == "ai_source_claim" for f in properties["findings"])
    assert any(f["value"] == "ComfyUI" for f in properties["findings"])
    assert len(properties["embedded_text"]["parameters"]) <= 800
    assert "private-coordinate" not in json.dumps(properties)
    assert properties["provenance"]["status"] == "not_validated"
    assert properties["provenance"]["c2pa_marker_found"] is True


def test_camera_exif_and_software_can_coexist_without_authenticity_claim():
    image = Image.new("RGB", (40,32), "gray")
    exif = Image.Exif()
    exif[271],exif[272],exif[305] = "Canon", "Camera-like metadata", "Adobe Firefly"
    buffer = io.BytesIO()
    image.save(buffer,format="JPEG",exif=exif,quality=85)
    properties = inspect_image(buffer.getvalue(),"photo.jpg")
    assert properties["exif"]["camera_make"] == "Canon"
    assert properties["exif"]["software"] == "Adobe Firefly"
    assert properties["jpeg_quantization_mean"] > 0
    assert properties["chroma_subsampling"] in {"4:4:4","4:2:2","4:2:0"}
    assert properties["used_in_model_score"] is False


def test_extension_mismatch_is_reported_without_a_fake_label():
    properties = inspect_image(png(),"portrait.jpg")
    assert properties["format"] == "PNG" and properties["extension_matches_format"] is False
    assert properties["warnings"] and "verdict" not in properties
