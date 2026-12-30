"""Rebuild the public intake inventories without inference or final-partition access."""
from collections import Counter
from io import BytesIO
from itertools import combinations
from csv import DictReader
import re
import numpy as np
from PIL import Image
from research.phase5b6.study import pinned
from src.data.fingerprints import perceptual_hash
from .acquire import OUT, ROOT, read, save, sha
from .governance import staging_path,validate,families,near,disposition,enroll


def inspect(path,raw=False):
    if not raw:
        with Image.open(path) as im:
            return im.format,list(im.size),perceptual_hash(im)
    data = path.read_bytes()
    best = (0,None,None)
    for m in re.finditer(b"\xff\xd8\xff",data):
        try:
            with Image.open(BytesIO(data[m.start():])) as im:
                if im.width*im.height > best[0]:
                    best = (im.width*im.height,list(im.size),perceptual_hash(im))
        except (ValueError, OSError):
            continue
    return path.suffix.upper()[1:],best[1],best[2]


def history():
    prior = (read(pinned("phase5b1","controls.json"))["rows"]+read(pinned("phase5b3","cases.json"))+
             read(pinned("phase5b4","cases.json"))+read(pinned("phase5b5","admission.json"))+
             read(ROOT/"research/phase5b6/v1/intake.json"))
    result = {}
    for r in prior:
        if r["sha256"] in result:continue
        path = ROOT/r["path"]
        if sha(path) != r["sha256"]:raise ValueError("historical digest mismatch")
        with Image.open(path) as im:result[r["sha256"]] = perceptual_hash(im)
    return result


def main():
    rows = []
    tgif = read(ROOT/"research/phase5b7/v1/intake.json")
    def add(dataset,key,source,kind,path,digest,rights,**extra):
        row = dict(id=f"{dataset}/{key}",dataset=dataset,source=source,kind=kind,path=path,
                   sha256=digest,rights=rights,role="intake",subject_ids=[],scene_ids=[],donors=[],
                   training_membership="unknown",research_team_inspected=True,**extra)
        p = staging_path(ROOT,row)
        if sha(p)!=digest:raise ValueError("asset digest mismatch: "+key)
        row["format"],row["fingerprint_dimensions"],row["phash"] = inspect(p,dataset=="raw.pixls.us")
        row["fingerprint_basis"] = "embedded JPEG preview if available" if dataset=="raw.pixls.us" else "native decoded image"
        rows.append(row)
    for r in read(OUT/"camera-intake.json")["assets"]:
        add("raw.pixls.us",r["sha256"],"raw:"+r["sha256"],"source",r["path"],r["sha256"],r["license"],
            camera=r["make"]+" "+r["model"],revision=r["catalog_sha256"],history="publisher RAW")
    for r in read(OUT/"traditional-intake.json"):
        add("CG-1050",r["member"],r["source_id"],{"ORIGINAL":"source","TAMPERED":"edit","MASK":"mask"}[r["role"]],
            r["path"],r["sha256"],r["rights"],revision=r["revision"],history=r["role"],editor="copy-move within source",
            publisher_scene_description=r["annotation"]["C"])
    for r in tgif["assets"]:
        add("TGIF",r["member"],"coco:"+str(r["source_id"]),{"orig":"source","sd2-sp":"edit","masks":"mask"}[r["category"]],
            r["path"],r["key"],"CC BY-SA 4.0; underlying photo attribution pending",revision=tgif["source_revision"],
            history=r["category"],generator="Stable Diffusion 2" if r["category"]=="sd2-sp" else None,
            known_overlap=r["prior_id"])
    for link in {r["mask"]:r for r in tgif["edit_mask_links"]}.values():
        k=link["mask"]
        add("TGIF",link["mask_member"],"coco:"+str(link["source_id"]),"mask","data/phase5b7-intake/"+k+".png",
            k,"publisher CC BY-SA 4.0",revision=tgif["source_revision"],history="publisher request mask")
    catalog_path=ROOT/tgif["catalog"]["orig_training"]["path"]
    with catalog_path.open(encoding="utf8",newline="") as f:
        crops={int(r["image_id"]):{k:r[k] for k in ("width","height","bbox_1024")} for r in DictReader(f)}
    originals={}
    for r in read(OUT/"coco-lineage.json"):
        for key in ("rendition_path","path"):
            if key not in r:continue
            digest=r["rendition_sha256" if key=="rendition_path" else "sha256"]
            add("COCO",r[key].split("/")[-1],"coco:"+str(r["source_id"]),"source",r[key],digest,r["license"]["url"],
                revision="val2017",history="COCO rendition" if key=="rendition_path" else "publisher-linked Flickr large JPEG")
            if key=="path":originals[r["source_id"]]=ROOT/r[key]
    for r in rows:
        if r["dataset"]=="CG-1050" and r["kind"]=="edit":
            r["donors"]=[r["source"]]
            r["parent_digests"]=[a["sha256"] for a in rows if a["source"]==r["source"] and a["kind"]=="source"]
    validate(rows)
    groups=families(rows)
    archive=history()
    screen=[]
    for r in rows:
        r["family"]=groups[r["id"]]
        if r["kind"]=="mask":continue
        for digest,ph in archive.items():
            if digest==r["sha256"] or near(ph,r["phash"]):
                screen.append(dict(asset=r["id"],historical=digest,exact=digest==r["sha256"]))
                if digest==r["sha256"]:r["known_overlap"]=True
    neighbors=[dict(a=a["id"],b=b["id"],same_source=a["source"]==b["source"],exact=a["sha256"]==b["sha256"])
               for a,b in combinations(rows,2) if a["kind"]!="mask" and b["kind"]!="mask" and
               (a["sha256"]==b["sha256"] or near(a["phash"],b["phash"]))]
    masks=[]
    by_digest={r["sha256"]:r for r in rows}
    for link in tgif["edit_mask_links"]:
        row=dict(**link,publisher_source_geometry=crops[link["source_id"]],semantics="prompt mask; semantic pixel truth unreviewed")
        path=originals.get(link["source_id"])
        if path:
            with Image.open(path) as orig,Image.open(ROOT/by_digest[link["edit"]]["path"]) as edit,Image.open(ROOT/by_digest[link["mask"]]["path"]) as mask:
                row["native_geometry_match"]=orig.size==edit.size==mask.size
                if row["native_geometry_match"]:
                    diff=np.any(np.asarray(orig.convert("RGB"))!=np.asarray(edit.convert("RGB")),axis=2)
                    white=np.asarray(mask.convert("L"))>=128
                    row.update(different_white_pixels=int(diff[white].sum()),white_pixels=int(white.sum()),
                               different_dark_pixels=int(diff[~white].sum()),dark_pixels=int((~white).sum()))
        masks.append(row)
    cg=read(OUT/"traditional-intake.json")
    for r in cg:
        if r["role"]!="MASK":continue
        related=[a for a in rows if a["source"]==r["source_id"]]
        with Image.open(ROOT/r["path"]) as im:
            gray=np.asarray(im.convert("L"))
            masks.append(dict(source=r["source_id"],mask=r["sha256"],publisher_changed_color=r["annotation"]["K"],
                geometry_match=all(a["fingerprint_dimensions"]==list(im.size) for a in related),
                gray_levels=int(np.unique(gray).size),black_fraction=float((gray<128).mean()),
                semantics="publisher copy-move reference; blinded review pending"))
    for r in rows:
        if r["kind"]=="mask":
            r["mask_eligible"]=False  # No aligned, independently reviewed reference in this intake.
    states={r["id"]:disposition(r,{}) for r in rows}
    queue=[dict(asset=r["id"],family=r["family"],state=states[r["id"]],checks=["confirm source, donor, subject and scene",
        "adjudicate perceptual neighbors and upstream exposure","independently review label and eligibility"]+
        (["photo owner, attribution and derivative terms"] if r["dataset"] in {"TGIF","COCO"} else [])+
        (["confirm aligned changed-pixel boundary; blinded second review for tiny or disputed areas"] if r["kind"]=="mask" else [])) for r in rows]
    receipts={"CG-1050":"traditional-intake.json","TGIF":"../../../phase5b7/v1/intake.json",
              "COCO":"coco-lineage.json","raw.pixls.us":"camera-intake.json"}
    save(OUT/"rights.json",[dict(asset=r["id"],sha256=r["sha256"],license=r["rights"],
         evidence=receipts[r["dataset"]],revision=r["revision"],
         attribution={"CG-1050":"Ballesteros L., Castro and Renza, CG-1050 v2, DOI 10.17632/dk84bmnyw9.2",
                      "raw.pixls.us":"raw.pixls.us item CC0 declaration","TGIF":"IDLabMedia; underlying photo creator pending",
                      "COCO":"individual Flickr creator pending"}[r["dataset"]],
         redistribution_approved=False) for r in rows])
    save(OUT/"assets.json",rows)
    save(OUT/"family-links.json",dict(component_by_asset=groups,unresolved="empty donor, subject and scene lists denote unknown unless publisher describes within-source copy-move"))
    save(OUT/"overlap.json",dict(historical_digests=len(archive),historical_matches=screen,within_intake_candidates=neighbors,
         known_catalog_overlaps=tgif["catalog_known_id_overlaps"],upstream_membership="unknown at item level; see sources registry"))
    save(OUT/"mask-audit.json",masks)
    save(OUT/"admission.json",dict(states=states,review_queue=queue,independent_reviews_received=[]))
    save(OUT/"partitions.json",dict(seed=2028,assignments={},custodian=None,final_commitment=None))
    save(OUT/"enrollment.json",dict(local_integrity=enroll([],{}),spatial={fmt:{s:0 for s in ("below_1_percent","1_to_5_percent","above_5_percent")} for fmt in ("JPEG","PNG")},
         origin_admitted=0,facial_admitted=0,spatial_planning_positive_families_per_format=[88,349],independent_tiny_masks=0))
    print(len(rows),"assets;",len(set(groups.values())),"provisional groups;",Counter(states.values()),"; historical hashes",len(archive))


if __name__=="__main__":main()
