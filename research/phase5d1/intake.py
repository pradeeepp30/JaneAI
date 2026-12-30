"""Index a reviewed nonfinal triplet from the dedicated private development inbox."""
import argparse
import hashlib
import json
from pathlib import Path
from PIL import Image, ImageOps

ROOT=Path(__file__).resolve().parents[2]
INBOX=ROOT/"data/phase5d1/development"


def index(record, inbox):
    if record.get("role")!="development" or not all(record.get(k) for k in
            ("connected_family","editor","edit_regions","control_history","reviewer","mask_provenance")):
        raise ValueError("Incomplete development provenance")
    if record["mask_provenance"]!="independently_reviewed_changed_pixels":
        raise ValueError("Prompt or unreviewed mask")
    assets={}
    sizes=set()
    for key in ("rights_record","review_record","original","edited","matched_control","mask"):
        path=(inbox/record[key]).resolve()
        if not path.is_relative_to(inbox.resolve()):
            raise ValueError("Asset outside private development inbox")
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        if digest!=record["digests"][key]:
            raise ValueError("Changed asset: "+key)
        assets[key]=digest
        if key in ("rights_record","review_record"):
            continue
        with Image.open(path) as image:
            oriented=ImageOps.exif_transpose(image)
            sizes.add(oriented.size)
            if key=="mask" and (oriented.mode not in ("1","L") or set(oriented.convert("L").getdata())!={0,255}):
                raise ValueError("Expected a native nonempty binary edit mask")
    if len(sizes)!=1 or assets["original"]==assets["edited"] or assets["edited"]==assets["matched_control"]:
        raise ValueError("Unmatched geometry or duplicate edited asset")
    return dict(family=record["connected_family"],digests=assets,size=next(iter(sizes)),role="development",
                status="indexed_pending_manual_provenance_check")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("record",help="JSON filename inside data/phase5d1/development")
    name=parser.parse_args().record
    if Path(name).name!=name:
        parser.error("Use an inbox filename")
    print(json.dumps(index(json.loads((INBOX/name).read_text()),INBOX),indent=2))
