"""Synthetic metadata only. Run with Python -I -S, without application test fixtures."""
import contextlib
import io
import json
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from dataset_lab.store import Lab, upgrade, fingerprint, encode, ZERO
from dataset_lab.__main__ import main

DATASET=dict(name="Synthetic",role="development")


def metadata(n=1,**changes):
    return dict(dict(dataset_id="demo",category="authentic",sha256=f"{n:064x}",
                     width=640,height=480,encoding="PNG",phash="0"*16),**changes)


class Tests(unittest.TestCase):
    def setUp(self):
        temp=TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.lab=Lab(temp.name)
        self.lab.initialize()
        self.lab.append("dataset","demo","operator",DATASET)

    def asset(self,key="a",n=1,**data):
        self.lab.append("asset",key,"operator",metadata(n,**data))

    def review(self,key,state):
        self.lab.append("review",key,"fixture",dict(state=state,reason="synthetic test"))

    def freeze(self,key):
        for state in ("Pending Review","Reviewed","Frozen"):
            self.review(key,state)

    def test_initial_and_invalid(self):
        self.asset()
        before=self.lab.manifest()
        self.assertTrue(all(r["state"]=="Quarantined" for r in before["records"]))
        for bad in [dict(width=True),dict(height=0),dict(sha256="x"),dict(phash="ZZ"),
                    dict(category="other"),dict(state="Reviewed"),dict(editor="editor"),
                    dict(mask_kind="reviewed"),dict(regions="face"),dict(dataset_id="missing"),
                    dict(source_id="missing"),dict(parent_id="b"),dict(donor_ids=["a","a"])]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.asset("b",2,**bad)
        with self.assertRaises(ValueError):self.asset()
        with self.assertRaises(ValueError):self.asset("demo")
        self.assertEqual(before,self.lab.manifest())

    def test_lineage(self):
        self.asset()
        self.asset("b",2,category="fully_generated")
        self.asset("c",3,category="conventional_local",source_id="a",donor_ids=["b"])
        self.asset("d",4,category="generative_local",source_id="a",parent_id="c")
        self.lab.append("dataset","another","operator",DATASET)
        self.asset("e",4,dataset_id="another",subject_ids=["subject"])
        self.asset("f",5,subject_ids=["subject"],scene_ids=["scene"])
        self.asset("g",6,scene_ids=["scene"])
        self.asset("h",7)
        s=self.lab.manifest()["summary"]
        self.assertEqual((s["families"],s["repeated_sha256"],len(s["categories"])),(2,1,4))

    def test_role_isolation(self):
        for role in ("fit","threshold","validation","final","admitted"):
            with self.assertRaises(ValueError):
                self.lab.append("dataset","bad","operator",dict(DATASET,role=role))
            with self.assertRaises(ValueError):self.asset(role=role)
        with self.assertRaises(ValueError):self.asset(eligibility="admitted")
        with self.assertRaises(ValueError):self.review("demo","Frozen")
        with self.assertRaises(ValueError):Lab(Path(__file__).parent)
        foreign=Lab(self.lab.home/"foreign")
        foreign.home.mkdir()
        foreign.path.write_bytes(b"synthetic")
        with self.assertRaises(ValueError):foreign.initialize()
        self.assertEqual(foreign.path.read_bytes(),b"synthetic")

    def test_freeze(self):
        self.asset()
        self.freeze("a")
        self.asset("b",2)
        for data in (dict(source_id="a"),dict(sha256=metadata()["sha256"])):
            with self.assertRaises(ValueError):self.asset("x",3,**data)
        self.review("b","Rejected")
        self.freeze("demo")
        for key in ("demo","a","b"):
            with self.assertRaises(ValueError):self.review(key,"Quarantined")
        with self.assertRaises(ValueError):self.asset("new",4)
        doc=self.lab.manifest()
        self.assertEqual(doc["summary"]["eligibility"],{"not_admitted":2})
        self.assertEqual(len(doc["records"][0]["reviews"]),3)

    def test_review_gate(self):
        self.asset(category="generative_local")
        self.review("a","Pending Review")
        with self.assertRaises(ValueError):self.review("a","Reviewed")
        self.review("demo","Pending Review")
        self.review("demo","Reviewed")
        with self.assertRaises(ValueError):self.review("demo","Frozen")

    def test_migration(self):
        lab=Lab(self.lab.home/"migration")
        lab.home.mkdir()
        with contextlib.closing(sqlite3.connect(lab.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            upgrade(db,1)
            body=encode(dict(id="old",action="dataset",actor="fixture",data=DATASET,
                             at="2026-01-01T00:00:00+00:00"))
            digest=fingerprint(1,ZERO,body)
            db.execute("INSERT INTO journal VALUES(1,?,?,?)",(body,ZERO,digest))
        with self.assertRaises(ValueError):lab.manifest()
        self.assertEqual(lab.initialize(),2)
        lab.initialize()
        self.assertEqual(lab.manifest()["head"],digest)
        self.assertEqual(lab.manifest()["records"][0]["id"],"old")

    def test_audit(self):
        with self.lab.transaction(write=True) as db:
            for stmt in ("DELETE FROM journal","UPDATE journal SET body='{}'",
                         "INSERT OR REPLACE INTO journal SELECT * FROM journal"):
                with self.assertRaises(sqlite3.IntegrityError):db.execute(stmt)
            db.execute("UPDATE head SET seq=0")
        with self.assertRaises(ValueError):self.lab.manifest()
        with self.assertRaises(ValueError):self.asset()

    def test_invalid_chain(self):
        with self.lab.transaction(write=True) as db:
            db.execute("INSERT INTO journal VALUES(2,'{}',?,?)",(ZERO,ZERO))
        with self.assertRaises(ValueError):self.lab.export()

    def test_schema_tampering(self):
        with self.lab.transaction(write=True) as db:
            db.execute("DROP TRIGGER immutable_update")
        with self.assertRaises(ValueError):self.lab.initialize()
        with self.assertRaises(ValueError):self.lab.manifest()

    def test_mask_and_history(self):
        self.asset()
        self.asset("b",2,source_id="a",category="generative_local",mask_kind="prompt",
                   mask_sha256="c"*64,mask_provenance="synthetic",regions=["clothing"],
                   editor="fixture",editor_version="1",licence="unknown",consent="unknown")
        self.review("b","Pending Review")
        self.review("b","Quarantined")
        r=self.lab.manifest()["records"][1]
        self.assertEqual(r["metadata"]["mask_kind"],"prompt")
        self.assertEqual(r["eligibility"],"not_admitted")
        self.assertEqual([v["state"] for v in r["reviews"]],["Pending Review","Quarantined"])

    def test_module_entry(self):
        import subprocess
        result=subprocess.check_output(
            [sys.executable,"-E","-S","-B","-m","dataset_lab","--home",str(self.lab.home),"validate"],
            cwd=Path(__file__).resolve().parents[2], text=True)
        self.assertEqual(json.loads(result)["events"],1)

    def test_cli(self):
        def call(*args):
            buf=io.StringIO()
            with patch.object(sys,"argv",["lab","--home",str(self.lab.home),*args]),contextlib.redirect_stdout(buf):
                main()
            return json.loads(buf.getvalue())
        call("init")
        call("dataset","second","--actor","fixture","--name","Synthetic")
        with patch("builtins.input",return_value=json.dumps(metadata())):
            call("asset","a","--actor","fixture")
        call("review","a","--actor","fixture","--state","Pending Review","--reason","synthetic")
        self.assertEqual(call("inspect","a")["state"],"Pending Review")
        self.assertEqual(call("summary","--dataset","second")["assets"],0)
        self.assertEqual(call("validate")["events"],4)
        path=Path(call("export"))
        self.assertEqual(json.loads(path.read_text()),self.lab.manifest())
        with self.assertRaises(FileExistsError):self.lab.export()


if __name__=="__main__":
    unittest.main()
