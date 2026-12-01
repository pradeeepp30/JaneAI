"""Record actual GPU TruFor/DetectiveSAM scores on the fixed OpenAI output probe."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pandas as pd
import torch
from PIL import Image,ImageOps
from src.models.local_edits import LocalEditDetector
from src.models.detectivesam import DetectiveSAM


def main():
    if not torch.cuda.is_available():raise RuntimeError('GPU required for this probe')
    torch.set_num_threads(4)
    data=pd.read_csv('data/openai_edit_probe/manifest.csv')
    for column,factory in [('trufor',LocalEditDetector),('sota_top',lambda:DetectiveSAM('sota'))]:
        detector=factory()
        try:
            for i,row in data.iterrows():
                with Image.open(row.path) as image:result=detector.predict(ImageOps.exif_transpose(image))
                data.loc[i,column]=result['score']
                if (i+1)%10==0:print(column,i+1,'/',len(data),flush=True)
        finally:detector.offload()
        del detector
    out=Path('results/advanced_edits');out.mkdir(exist_ok=True)
    data.to_csv(out/'openai_initial.csv',index=False)


if __name__=='__main__':main()
