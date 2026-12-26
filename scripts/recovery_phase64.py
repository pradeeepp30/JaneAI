"""Cold recovery exercise using only random scratch Docker volumes."""
import secrets
import subprocess


def main():
    prefix="jane64"+secrets.token_hex(10)
    state,backup,restored=[prefix+suffix for suffix in ("src","backup","dest")]
    created=[]
    def run(mounts,*args):
        return subprocess.check_output(["docker","run","--rm","--network","none","--read-only",
            "--cap-drop","ALL","--security-opt","no-new-privileges","--tmpfs","/tmp",
            *[s for m in mounts for s in ("-v",m)],"jane-api:cpu-local","python",*args],text=True).strip()
    try:
        for name in (state,backup,restored):
            subprocess.run(["docker","volume","create",name],check=True,stdout=subprocess.DEVNULL)
            created.append(name)
        # Mount at /state first so Docker initializes each volume with the app UID.
        for name in (backup,restored):
            run([name+":/state"],"-c","import os;assert os.access('/state',os.W_OK)")
        setup="""
from src.api import identity,cases
import secrets
identity.create("operator","lab","admin",secrets.token_urlsafe())
print(cases.create("Cold recovery")["case_id"])
"""
        cid=run([state+":/state"],"-c",setup)
        print(run([state+":/state:ro",backup+":/snapshot"],"-m","deploy.store","backup","/state","/snapshot"))
        print(run([restored+":/state",backup+":/snapshot:ro"],"-m","deploy.store","restore","/snapshot","/state"))
        run([restored+":/state"],"-c",
            "from src.api import cases;import sys;assert cases.read(sys.argv[1])['metadata']['title']=='Cold recovery'",cid)
        print("PASSED")
    finally:
        for name in created:
            subprocess.run(["docker","volume","rm",name],check=True,stdout=subprocess.DEVNULL)


if __name__=="__main__":
    main()
