"""Retrieve four source/edit/mask triplets and the corresponding publisher annotations."""
import zipfile
from xml.etree import ElementTree as ET
from pathlib import Path
from .archives import RangeReader,cg_catalog
from .acquire import ROOT,DATA,OUT,save,read,sha


def descriptions():
    ns={"x":"http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(DATA/"cg/description.xlsx") as z:
        strings=["".join(n.itertext()) for n in ET.fromstring(z.read("xl/sharedStrings.xml"))]
        sheet=ET.fromstring(z.read("xl/worksheets/sheet1.xml"))
    rows={}
    context={}
    for row in sheet.findall(".//x:row",ns)[2:]:
        cells={}
        for c in row:
            v=c.findtext("x:v","",ns)
            cells[c.get("r").rstrip("0123456789")]=strings[int(v)] if v and c.get("t")=="s" else v
        for col in "ABCDI":
            if cells.get(col):context[col]=cells[col]
        if cells.get("F"):rows[cells["F"]]={**cells,**context}
    return rows


def main():
    if not (DATA/"cg/catalog.json").exists():cg_catalog()
    catalog=read(DATA/"cg/catalog.json")
    docs=descriptions()
    rows=[]
    for i in (16,17,18,19):
        name=f"Im{i}_cm1.jpg"
        d=docs[name]
        if d["A"]!=f"Im_{i}" or d["E"].strip().lower()!="copy-move":
            raise ValueError("publisher source mapping differs")
        members={"ORIGINAL":d["A"]+".jpg","TAMPERED":d["D"]+"/"+name,"MASK":d["I"]+"/"+d["J"]}
        for role,m in members.items():
            a=catalog["archives"][role]
            if m not in catalog["names"][role]:raise ValueError("publisher mask/member mismatch: "+m)
            p=DATA/"cg/members"/Path(m).name
            with zipfile.ZipFile(RangeReader(a["url"],a["bytes"],"cg/"+role)) as z:
                b=z.read(m)  # CRC32 checked by ZipFile
            p.parent.mkdir(exist_ok=True)
            if p.exists() and p.read_bytes()!=b:raise ValueError("local asset changed")
            if not p.exists():p.write_bytes(b)
            rows.append(dict(source_id=f"cg1050:{i}",role=role,member=m,archive=a,sha256=sha(p),path=p.relative_to(ROOT).as_posix(),
                             annotation=d,description_sha256=sha(DATA/"cg/description.xlsx"),revision="10.17632/dk84bmnyw9.2",
                             rights="CC BY 4.0",credit="Ballesteros L, Castro and Renza, CG-1050 v2"))
        save(OUT/"traditional-intake.json",rows)
    print(len(rows),"publisher members verified")


if __name__=="__main__":main()
