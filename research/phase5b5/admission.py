"""Reject cross-partition identities and material without independent-use clearance."""
def audit(rows):
    identities={}
    fingerprints=[]
    for r in rows:
        partition=r["partition"]
        if partition not in {"development","fit","threshold","validation","quarantine"}:
            raise ValueError("Unknown or reserved partition")
        if partition=="quarantine":
            continue
        if not r.get("family") or not r.get("sha256"):
            raise ValueError("Missing identity")
        if partition!="development" and not all(r.get(k) for k in ("cleared","label_provenance","donor_reviewed","history_screened","phash")):
            raise ValueError("Independent admission incomplete")
        for tag in [r["family"],r.get("donor"),r["sha256"],r.get("parent")]:
            if tag and identities.setdefault(tag,partition)!=partition:
                raise ValueError("Source, donor or digest crosses partitions")
        if r.get("phash"):
            val=int(r["phash"],16)
            if any(p!=partition and (old^val).bit_count()<=6 for p,old in fingerprints):
                raise ValueError("Perceptual duplicate crosses partitions")
            fingerprints.append((partition,val))

