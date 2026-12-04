"""Metadata test files are generated locally; C2PA fixtures are pinned upstream."""
from io import BytesIO
from pathlib import Path
import hashlib

import numpy as np
import pytest
from PIL import Image, PngImagePlugin

from scripts.fetch_provenance_fixtures import FIXTURES, ROOT
from src.data.credentials import verify_credentials
from src.data.fingerprints import compare_fingerprints, fingerprints
from src.data.properties import inspect_image, read_gps


def encoded(image, fmt, **keys):
    buffer = BytesIO()
    image.save(buffer,fmt,**keys)
    return buffer.getvalue()


def test_exif_orientation_gps_and_invalid_timestamp():
    image=Image.new("RGB",(84,56),"green")
    exif=Image.Exif()
    exif[274]=6
    exif[306]="2026:02:30 17:15:00"
    exif[34853]={1:"N",2:(10.,15.,0.),3:"W",4:(62.,30.,0.)}
    data=encoded(image,"JPEG",exif=exif)
    info=inspect_image(data,"sample.jpg")
    assert info["exif"]["orientation"]=="6"
    assert info["gps_present"] and "latitude" not in str(info)
    assert read_gps(data)=={"latitude":10.25,"longitude":-62.5}
    assert info["metadata_assessment"]["status"]=="Review recommended"
    assert info["metadata_assessment"]["timestamps"][0]["timestamp"] is None


def test_xmp_conflicts_and_malformed_metadata():
    image=Image.new("RGBA",(80,60))
    exif=Image.Exif()
    exif[274]=6
    info=PngImagePlugin.PngInfo()
    info.add_itxt("XML:com.adobe.xmp",'<x xmlns:t="http://ns.adobe.com/xap/1.0/" Orientation="3" t:CreatorTool="Editor" t:DocumentID="uuid:test"/>')
    parsed=inspect_image(encoded(image,"PNG",pnginfo=info,exif=exif),"sample.png")
    assert parsed["xmp"]["CreatorTool"]=="Editor"
    assert parsed["xmp"]["DocumentID"]=="uuid:test"
    assert parsed["has_alpha"] and parsed["bit_depth"]==8
    assert any(i["id"]=="orientation_conflict" for i in parsed["metadata_assessment"]["indicators"])
    malformed=PngImagePlugin.PngInfo()
    malformed.add_itxt("XML:com.adobe.xmp",'<!DOCTYPE x [<!ENTITY name "ignored">]><x>&name;</x>')
    assert not inspect_image(encoded(image,"PNG",pnginfo=malformed),"sample.png")["xmp"]


def test_real_iptc_jpeg():
    from PIL import IptcImagePlugin
    image=encoded(Image.new("RGB",(28,28)),"JPEG")
    iim=b"".join(bytes([28,2,field])+len(value).to_bytes(2,"big")+value
                 for field,value in [(80,b"Creator"),(116,b"Copyright"),(55,b"20260302")])
    resource=b"Photoshop 3.0\x00"+b"8BIM\x04\x04\x00\x00"+len(iim).to_bytes(4,"big")+iim
    marker=b"\xff\xed"+(len(resource)+2).to_bytes(2,"big")+resource
    out=inspect_image(image[:2]+marker+image[2:],"iptc.jpg")
    assert out["iptc"]["byline"]=="Creator" and out["iptc"]["copyright"]=="Copyright"


def test_fingerprint_decisions():
    image=Image.fromarray(np.random.default_rng(2).integers(0,255,(15,18),dtype=np.uint8)).resize((360,300),Image.Resampling.BICUBIC)
    a=fingerprints(encoded(image,"PNG"),image)
    recompressed=encoded(image.resize((180,150)),"JPEG",quality=75)
    b=fingerprints(recompressed,Image.open(BytesIO(recompressed)))
    other=Image.fromarray(np.random.default_rng(9).integers(0,255,(300,360),dtype=np.uint8))
    c=fingerprints(encoded(other,"PNG"),other)
    assert compare_fingerprints(a,a)["relationship"]=="exact_duplicate"
    assert compare_fingerprints(a,b,12)["relationship"]=="visually_similar"
    assert compare_fingerprints(a,c)["relationship"]=="low_hash_similarity"
    assert compare_fingerprints(a,c,64)["relationship"]=="visually_similar"


def fixture(name):
    path=ROOT/Path(name).name
    if not path.is_file():
        pytest.skip("Run scripts/fetch_provenance_fixtures.py to provision pinned signed fixtures")
    content=path.read_bytes()
    assert hashlib.sha256(content).hexdigest()==FIXTURES[name]
    return content


def test_signed_credentials_real_sdk():
    content=fixture("C.jpg")
    result=verify_credentials(content,"image/jpeg")
    assert (result["status"],result["signature_validity"],result["asset_integrity"],result["signer_trust"])==(
        "valid","valid","valid","untrusted")
    jpg=bytearray(content)
    jpg[-50]^=1
    binding=verify_credentials(bytes(jpg),"image/jpeg")
    assert (binding["status"],binding["signature_validity"],binding["asset_integrity"])==("invalid","valid","invalid")
    signature=verify_credentials(fixture("files-for-reading-tests/E-sig-CA.jpg"),"image/jpeg")
    assert (signature["signature_validity"],signature["asset_integrity"])==("invalid","valid")
    broken=verify_credentials(content[:100],"image/jpeg")
    assert broken["status"] not in {"trusted","valid"}


def test_ingredients_remote_and_absent():
    assert verify_credentials(fixture("files-for-reading-tests/CA.jpg"),"image/jpeg")["ingredients"][0]["relationship"]=="parentOf"
    remote=verify_credentials(fixture("files-for-reading-tests/cloud.jpg"),"image/jpeg")
    assert remote["reason"]=="external_manifest_blocked" and remote["manifest_presence"]=="external_reference"
    assert verify_credentials(encoded(Image.new("RGB",(10,10)),"PNG"),"image/png")["status"]=="not_present"
    assert verify_credentials(b"","image/bmp")["status"]=="unsupported"
