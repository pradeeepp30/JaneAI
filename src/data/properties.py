"""Bounded, local image-property inspection; findings are not prediction features."""
from __future__ import annotations

import io
import re
from contextlib import nullcontext
from pathlib import PurePosixPath
from typing import Any

from PIL import Image, ImageOps, IptcImagePlugin, JpegImagePlugin

from src.data.fingerprints import fingerprints
from src.data.metadata_evidence import analyze_metadata
from src.models.input_scope import jpeg_quantization_mean

MAX_TEXT = 800
MAX_BLOCK = 256_000
TOOLS = {
    "Midjourney": r"midjourney",
    "DALL-E": r"dall[ _-]?e(?:[ _-]?\d)?",
    "ChatGPT": r"chatgpt",
    "Claude": r"claude",
    "Nano Banana": r"nano[ _-]?banana",
    "Gemini": r"gemini",
    "ImageFX": r"image[ _-]?fx",
    "GPT Image": r"gpt[ _-]?image(?:[ _-]?\d)?",
    "Stable Diffusion": r"stable[ _-]?diffusion",
    "ComfyUI": r"comfyui",
    "Automatic1111": r"automatic1111",
    "Firefly": r"(?:adobe[ _-]?)?firefly",
}
EXIF_FIELDS = {271: "camera_make", 272: "camera_model", 305: "software", 306: "modified_at",
               36867: "captured_at", 33434: "exposure_time", 33437: "f_number", 34855: "iso", 42036: "lens_model", 274: "orientation", 37385: "flash", 37386: "focal_length",
               36868:"digitized_at", 36880:"modified_offset", 36881:"capture_offset", 36882:"digitized_offset",
               40962:"pixel_width",40963:"pixel_height"}
TEXT_KEYS = {"software", "parameters", "prompt", "workflow", "description", "comment", "creator", "author", "xml:com.adobe.xmp", "xmp"}


def _text(value: Any, limit: int = MAX_TEXT) -> str:
    if isinstance(value, bytes):value = value[:MAX_BLOCK].decode("utf-8", errors="replace")
    value = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", str(value)[:min(limit, MAX_BLOCK)])
    return value[:limit]


def _tool_mentions(text: str) -> list[str]:
    return [tool for tool, pattern in TOOLS.items() if re.search(r"(?<![a-z0-9])(?:"+pattern+r")(?![a-z0-9])", text, re.I)]


def declared_metadata(image, blocks, exif):
    """Expose bounded selected IPTC and XMP fields with their original trust level."""
    import xml.etree.ElementTree as ET

    keys = ("CreatorTool", "ModifyDate", "CreateDate", "MetadataDate", "DigitalSourceType", "DocumentID", "InstanceID", "Orientation", "format", "Rating")
    xmp, iptc, history = {}, {}, []
    for key, xml in blocks[:12]:
        if ("xmp" not in key.lower() or re.search(r"<!\s*(DOCTYPE|ENTITY)", xml, re.I)):
            continue
        try:
            root = ET.fromstring(xml)
        except ET.ParseError:
            continue
        for node in root.iter():
            for name, value in [*node.attrib.items(), (node.tag, node.text or "")]:
                name = name.rsplit("}", 1)[-1]
                if name in keys and value.strip():
                    xmp.setdefault(name, _text(value))
            if node.tag.endswith('}li') and len(history)<30:
                action = {k.rsplit('}',1)[-1]:_text(v,240) for k,v in node.attrib.items()
                          if k.startswith('{http://ns.adobe.com/xap/1.0/sType/ResourceEvent#}')
                          and k.rsplit('}',1)[-1] in {'action','when','softwareAgent'}}
                if action:
                    history.append(action)
    try:
        raw = IptcImagePlugin.getiptcinfo(image) or {}
        for field, name in {5:"title", 25:"keywords", 55:"created_date", 60:"created_time", 80:"byline", 105:"headline", 110:"credit", 115:"source", 116:"copyright", 120:"caption"}.items():
            if (2, field) in raw:
                value = raw[2, field]
                iptc[name] = ", ".join(_text(item, 160) for item in value[:8]) if isinstance(value, list) else _text(value)
    except (OSError, SyntaxError, ValueError, TypeError):
        pass
    timeline = [{"source": "EXIF", "field": key, "date": exif[key], "verified": False}
                for key in ("captured_at", "modified_at") if key in exif]
    timeline += [{"source": "XMP", "field": key, "date": value, "verified": False}
                 for key, value in xmp.items() if key.endswith("Date")]
    timeline += [{"source": "IPTC", "field": "created_date", "date": iptc["created_date"], "verified": False}] if "created_date" in iptc else []
    return {"xmp": xmp, "iptc": iptc, "xmp_history": history, "metadata_timeline": sorted(timeline, key=lambda event: event["date"]),
            "declared_software": list(dict.fromkeys(value for value in (exif.get("software"), xmp.get("CreatorTool")) if value))}


def read_gps(content: bytes) -> dict | None:
    """Read precise coordinates only on an explicit local request."""
    try:
        with Image.open(io.BytesIO(content)) as image:
            raw = image.getexif().get_ifd(34853)
        coords = {}
        for key, reference, point, max_degrees, valid in (
                ("latitude",1,2,90,{"N","S"}),("longitude",3,4,180,{"E","W"})):
            direction = raw.get(reference)
            if direction not in valid:
                return None
            degrees, minutes, seconds = map(float, raw[point])
            coordinate = degrees + minutes/60 + seconds/3600
            if not (0<=minutes<60 and 0<=seconds<60 and 0<=degrees<=coordinate<=max_degrees):
                return None
            coords[key] = coordinate if direction in {"N","E"} else -coordinate
        return coords
    except (OSError, ValueError, TypeError, SyntaxError, IndexError, KeyError, ZeroDivisionError):
        return None


def inspect_image(content: bytes, filename: str, *, source=None, oriented=None, digest=None) -> dict:
    """Read original headers before EXIF transposition, RGB conversion, or resizing.

    Only allowlisted EXIF fields are exposed. GPS, camera serial numbers, and raw
    binary metadata are omitted. XMP/C2PA markers are not authenticated credentials.
    """
    basename = PurePosixPath(filename.replace("\\", "/")).name
    result: dict = {"filename": _text(basename, 255), "extension": PurePosixPath(basename).suffix.lower(),
        "size_bytes": len(content), "exif": {},
        "embedded_text": {}, "findings": [], "warnings": [], "used_in_model_score": False,
        "provenance": {"status": "not_validated", "c2pa_marker_found": False},
        "limitations": "Filenames and metadata are editable. Missing metadata does not imply AI generation; camera metadata does not prove authenticity. These clues do not alter the detector score."}
    for tool in _tool_mentions(result["filename"]):
        result["findings"].append({"source": "filename", "kind": "tool_name", "value": tool,
            "message": f"Filename mentions {tool}; this is an unverified naming clue."})
    with (nullcontext(source) if source is not None else Image.open(io.BytesIO(content))) as image:
        result.update({"format": image.format, "mime_type": Image.MIME.get(image.format),
            "width": image.width, "height": image.height, "megapixels": round(image.width*image.height/1e6, 3),
            "color_mode": image.mode, "aspect_ratio": image.width / image.height,
            "has_alpha": any(channel.lower()=="a" for channel in image.getbands()),
            "bit_depth": (content[24] if image.format=="PNG" and content[12:16]==b"IHDR" else
                          getattr(image,"bits",None) if image.format=="JPEG" else None), "channels": len(image.getbands()),
            "has_transparency": "A" in image.mode or "transparency" in image.info,
            "frames": getattr(image, "n_frames", 1), "progressive": bool(image.info.get("progressive") or image.info.get("progression")),
            "jpeg_quantization_mean": jpeg_quantization_mean(image)})
        if image.format == "JPEG":
            result["chroma_subsampling"] = {0:"4:4:4", 1:"4:2:2", 2:"4:2:0"}.get(JpegImagePlugin.get_sampling(image), "unknown")
        expected = {".jpg":"JPEG", ".jpeg":"JPEG", ".png":"PNG", ".webp":"WEBP", ".bmp":"BMP"}.get(result["extension"])
        result["extension_matches_format"] = None if expected is None else expected == image.format
        if expected and expected != image.format:
            result["warnings"].append(f"The {result['extension']} extension does not match the decoded {image.format} format.")
        if result["frames"] > 1:result["warnings"].append("Animated image: the detector analyzes the first frame only.")
        try:
            exif = image.getexif()
            values = dict(exif)
            if 34665 in exif:values.update(exif.get_ifd(34665))
            result["exif"] = {label: _text(values[tag]) for tag,label in EXIF_FIELDS.items() if tag in values}
            result["gps_present"] = 34853 in exif
            thumbnail = exif.get_ifd(1)
            result['embedded_thumbnail'] = {'present': 513 in thumbnail and 514 in thumbnail,
                                            'declared_bytes':thumbnail.get(514)}
        except (OSError, ValueError, TypeError, SyntaxError, IndexError) as exc:
            result["gps_present"] = None
            result["warnings"].append("EXIF could not be fully decoded.")
        blocks = []
        for key, value in image.info.items():
            if str(key).lower() in TEXT_KEYS and isinstance(value, (str, bytes)) and len(value)<=MAX_BLOCK:
                text = _text(value, MAX_BLOCK)
                blocks.append((str(key), text))
        # JPEG XMP lives in APP1 and is not consistently exposed in image.info.
        for marker, block in getattr(image, "applist", []):
            if marker == "APP1" and block.startswith(b"http://ns.adobe.com/xap/1.0/\x00"):
                blocks.append(("XMP", _text(block.split(b"\x00",1)[1], MAX_BLOCK)))
        for key, text in blocks[:12]:
            result["embedded_text"][key] = "Raw XMP omitted; relevant declarations are listed below." if "xmp" in key.lower() or "xml" in key.lower() else "Raw free text omitted for privacy."
            for tool in _tool_mentions(text):
                result["findings"].append({"source": "metadata", "kind": "tool_name", "value": tool,
                    "message": f"Embedded {key} text mentions {tool}; the text is editable and unverified."})
            if "trainedalgorithmicmedia" in text.lower():
                result["findings"].append({"source": "metadata", "kind": "ai_source_claim", "value": "AI-source wording",
                    "message": "Embedded text contains an AI-generation source-type term. This claim is unverified; no signature or asset binding was validated."})
        software = result["exif"].get("software", "")
        result.update(declared_metadata(image, blocks, result["exif"]))
        result.update(fingerprints(content, oriented if oriented is not None else ImageOps.exif_transpose(image), digest))
        result['metadata_assessment'] = analyze_metadata(result)
        for tool in _tool_mentions(software):
            result["findings"].append({"source": "EXIF software", "kind": "tool_name", "value": tool,
                "message": f"EXIF software mentions {tool}; this is an editable declaration."})
    # A byte marker alone is deliberately NOT described as a valid manifest.
    result["provenance"]["c2pa_marker_found"] = bool(re.search(b"c2pa", content, re.I)) or any("c2pa" in text.lower() for _,text in blocks[:12])
    result["provenance"]["message"] = ("C2PA text/marker found; no signature or asset-binding validation performed."
        if result["provenance"]["c2pa_marker_found"] else "No C2PA marker found by this inspection; absence says nothing about authenticity.")
    return result
