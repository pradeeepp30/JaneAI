"""Restore only the two small pinned segmentation heads to the ignored research cache."""
import json
import hashlib
from pathlib import Path
import requests

dest=Path("research/phase5d5/v1/segmentation.json")
pins=json.loads(dest.read_text()) if dest.exists() else {}
for key,repo in [("semantic","nvidia/segformer-b0-finetuned-ade-512-512"),("human","mattmdjaga/segformer_b0_clothes")]:
    folder=Path("results/phase5d5")/key
    folder.mkdir(exist_ok=True)
    if key not in pins:
        rev="489d5cd81a0b59fab9b7ea758d3548ebe99677da" if key=="semantic" else requests.get("https://huggingface.co/api/models/"+repo,timeout=20).json()["sha"]
        pins[key]=dict(repo=repo,revision=rev,hashes={})
    pin=pins[key]
    for name in ["config.json","preprocessor_config.json","model.safetensors"]:
        p=folder/name
        if not p.exists():
            url="https://huggingface.co/"+repo+"/resolve/"+pin["revision"]+"/"+name
            response=requests.get(url,timeout=60,stream=True)
            response.raise_for_status()
            data=bytearray()
            for part in response.iter_content(65536):
                data.extend(part)
                if len(data)>20000000:raise ValueError("Model size cap exceeded")
            p.write_bytes(data)
        digest=hashlib.sha256(p.read_bytes()).hexdigest()
        if pin["hashes"].setdefault(name,digest)!=digest:raise ValueError("Pinned file changed")
    dest.write_text(json.dumps(pins,indent=2))
