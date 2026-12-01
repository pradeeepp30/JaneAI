"""Fetch a small, publisher-released GPT-Image-1 audit sample for a frozen probe.

Only outputs are labeled AI edited. Source images can themselves be synthetic,
so they must never be mislabeled as genuine controls. This is a stratified audit
sample, not a representative test of current ChatGPT clothes/skin edits.
"""
from __future__ import annotations
import hashlib
import json
import random,re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests
import pandas as pd

REVISION='42152d8f391c69f05f83f55e8c4f6e1daa5299e0'
BASE=f'https://huggingface.co/datasets/UCSC-VLAA/GPT-Image-Edit-1.5M/resolve/{REVISION}/'


def main():
    root=Path('data/openai_edit_probe');root.mkdir(parents=True,exist_ok=True)
    r=requests.get(BASE+'audit/human_eval_200/manifest.jsonl',timeout=30);r.raise_for_status()
    (root/'source_manifest.jsonl').write_text(r.text,encoding='utf8')
    rows=[json.loads(line) for line in r.text.splitlines()]
    eligible=[r for r in rows if r['final_decision'] in ('KEEP','RELABEL') and r['task']!='generate' and r['opus_overall_0_10']>=7]
    eligible.sort(key=lambda r:r['id']);random.Random(2030).shuffle(eligible)
    selected=eligible[:40]
    if len(selected)<40:raise ValueError(f'Only {len(selected)} eligible audit examples')
    source_ids=[row['dataset']+':'+re.search(r'(\d+)$',row['id']).group(1) for row in selected]
    if len(set(source_ids))!=len(source_ids):raise ValueError('Repeated original source ID in selected OpenAI audit; regroup before splitting')
    def download(item):
        i,row=item
        path=root/(row['id']+'.png')
        url=BASE+'audit/human_eval_200/'+row['output_path']
        if not path.exists():
            response=requests.get(url,timeout=60);response.raise_for_status();path.write_bytes(response.content)
        return {'path':str(path.resolve()),'group':'gptimage1:'+row['id'],'label':1,'domain':'gptimage1_audit',
            'split':'calibration' if i<20 else 'test','instruction':row['original_instruction'],'task':row['task'],
            'source_dataset':row['dataset'],'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'url':url}
    with ThreadPoolExecutor(8) as pool:records=list(pool.map(download,enumerate(selected)))
    pd.DataFrame(records).to_csv(root/'manifest.csv',index=False)
    for name in ['LICENSE','docs/provenance-and-rights.md','audit/human_eval_200/README.md']:
        r=requests.get(BASE+name,timeout=30);r.raise_for_status();(root/Path(name).name).write_bytes(r.content)
    print('Prepared',len(records),'GPT-Image-1 outputs, 20 calibration / 20 test; no source image is assumed genuine.')


if __name__=='__main__':main()
