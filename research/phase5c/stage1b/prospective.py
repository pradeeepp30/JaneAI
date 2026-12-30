"""Screen nonfinal prospective dossiers against published and historical intake."""


from . import collect
from .acquire import OUT,BASE,read,save
from .study import PRIOR,asset_path
from research.phase5c.stage1.governance import families,near,validate
from research.phase5c.stage1.inventory import history,inspect


def screen():
    rows=read(PRIOR/"assets.json")+read(OUT/"assets.json")
    added=[]
    archive=history()
    historic=[]
    for p in sorted(collect.DOSSIERS.glob("*.json")):
        dossier=read(p)
        form=dossier["form"]
        if form.get("role")!="nonfinal-intake" or dossier["status"]!="quarantine":
            raise ValueError("unexpected prospective dossier state")
        identity=form["capture_id"]
        source="capture:"+(form.get("source_capture_id") or identity)
        for slot in ("original","working_source","edit","mask"):
            if slot not in dossier:continue
            ref=dossier[slot]
            fmt,size,ph=inspect(asset_path(ref))
            row=dict(id=f"prospective/{identity}/{slot}",source=source,kind=slot if slot in {"edit","mask"} else "source",
                rights=form["rights"],scene_ids=[form["scene_id"]],subject_ids=form.get("subject_ids",[]),
                donors=form.get("donor_source_ids",[]),phash=ph,format=fmt,size=size,
                rights_evidence_sha256=dossier["rights_evidence_sha256"],role="intake",research_team_inspected=True,
                training_membership="unknown",status="quarantine",**ref)
            if slot!="mask":
                historic.extend(dict(asset=row["id"],historical=h,exact=h==ref["sha256"]) for h,v in archive.items()
                              if h==ref["sha256"] or near(ph,v))
            added.append(row)
    validate(rows+added)
    components=families(rows+added)
    matches=[]
    for i,a in enumerate(added):
        if a["kind"]=="mask":continue
        for b in rows+added[:i]:
            if b["kind"]!="mask" and (a["sha256"]==b["sha256"] or near(a["phash"],b["phash"])):
                matches.append([a["id"],b["id"]])
    return dict(assets=added,family={r["id"]:components[r["id"]] for r in added},
                historical_matches=historic,neighbors_for_adjudication=matches)


if __name__=="__main__":save(BASE/"prospective-review.json",screen())
