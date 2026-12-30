"""Descriptive raw responses in manually specified windows, never reference masks."""
import base64
import io
import json

import numpy as np
from PIL import Image
from research.phase5d1.portrait import EXPECTED, OUT, ROOT

WINDOWS={"cheek_sample":(153,162,175,184),"jacket_sample":(60,288,100,330),"background_sample":(310,70,360,120)}


def run():
    job=json.loads((ROOT/"results/phase5d1"/EXPECTED/"default-job.json").read_text())
    record={}
    for key,v in job["result"]["multistream_assessment"]["localizations"].items():
        field=np.asarray(Image.open(io.BytesIO(base64.b64decode(v["raw_map"].split(",")[1]))))
        if field.shape!=(400,400) or field.max()>65535:
            raise ValueError("Unexpected map geometry or scale")
        field=field/65535.
        record[key]={}
        for region,(x,y,r,b) in WINDOWS.items():
            cut=field[y:b,x:r]
            record[key][region]=dict(box=[x,y,r,b],mean=cut.mean(),max=cut.max(),fraction_above_half=(cut>.5).mean())
    (OUT/"portrait-windows.json").write_text(json.dumps(record,indent=2))
    print(record)


if __name__=="__main__":
    run()
