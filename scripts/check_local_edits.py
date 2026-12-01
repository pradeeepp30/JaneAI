"""Live GPU/Next gateway check of actual paired image scores, maps and review gate.

Selects a detected edit and a missed edit from the frozen public probe to exercise
both branches, not to estimate accuracy. Never tune weights from these outputs.
"""
from __future__ import annotations
import base64
import io
import json
import time
from pathlib import Path
import pandas as pd
import requests
from PIL import Image
from scipy.special import expit


def main() -> None:
    url = "http://127.0.0.1:3000/api"
    registry = requests.get(url+"/models",timeout=30).json()
    options = {**registry['defaults'],"models":[m['name'] for m in registry['models'] if m['enabled'] and m['available']]}
    data = pd.read_csv('results/local_edits/predictions.csv')
    edited = data[(data.split=='test') & (data.domain=='cocoglide') & (data.label==1)]
    detected, missed = edited.loc[edited.score.idxmax()], edited.loc[edited.score.idxmin()]
    original = data[(data.group==detected.group) & (data.label==0)].iloc[0]
    large = data[(data.split=='test') & (data.domain=='viral') & (data.label==0) & ((data.width>640)|(data.height>640))].iloc[0]
    outputs = []
    for kind, row in [('detected_edit',detected),('paired_original',original),('missed_edit',missed),('large_real_control',large)]:
        path = Path(row.path)
        with Image.open(path) as source:
            extension = '.jpg' if source.format=='JPEG' else '.png'
        filename = path.stem+extension
        job_id = None
        try:
            response = requests.post(url+'/jobs',files={'file':(filename,path.read_bytes())},data={'options':json.dumps(options)},timeout=30)
            response.raise_for_status()
            job_id = response.json()['id']
            deadline = time.monotonic()+300
            while time.monotonic()<deadline:
                response = requests.get(url+'/jobs/'+job_id,timeout=30)
                response.raise_for_status()
                job = response.json()
                if job['status'] in ('completed','failed'):break
                time.sleep(.5)
            assert job['status']=='completed',job.get('error')
            result = job['result']
            local = result['local_edits']
            assert local['status']=='completed',local
            assert abs(local['score']-row.score)<1e-5,(local['score'],row.score)
            assert not local['used_in_ensemble_score']
            if local['review_required']:
                assert result['verdict']=='Uncertain'
                assert any('localized manipulation' in r for r in result['review_reasons'])
            for field in ('original','anomaly_map','reliability_map'):
                assert local[field].startswith('data:image/png;base64,')
                with Image.open(io.BytesIO(base64.b64decode(local[field].split(',')[1]))) as image:
                    assert list(image.size)==local['analyzed_size']
            details = result['calibration']['frame_details'][0]
            reconstructed = float(expit(details['intercept']+details['has_face_contribution']+sum(details['logit_contributions'].values())))
            assert abs(result['p_fake']-reconstructed)<1e-7
            outputs.append({'case':kind,'filename':path.name,'ensemble_score':result['p_fake'],'verdict':result['verdict'],
                'local_score':local['score'],'local_review':local['review_required'],'elapsed':result['elapsed']})
            print(json.dumps(outputs[-1]),flush=True)
        finally:
            if job_id:
                requests.delete(url+'/jobs/'+job_id,timeout=30).raise_for_status()
    Path('results/local_edits/live_checks.json').write_text(json.dumps(outputs,indent=2))


if __name__=='__main__':
    main()
