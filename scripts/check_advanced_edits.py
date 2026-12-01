"""Exercise real advanced image inference through the production Next gateway.

Cases selected from frozen predictions for branch coverage, never an accuracy
estimate. Confirms local formula parity and unchanged main synthesis/face score.
"""
from pathlib import Path
import io,base64,json,time
import pandas as pd
import requests
from PIL import Image
from scipy.special import expit


def main():
    url='http://127.0.0.1:3000/api'
    response=requests.get(url+'/models',timeout=30);response.raise_for_status();registry=response.json()
    options={**registry['defaults'],'models':[m['name'] for m in registry['models'] if m['enabled'] and m['available']]}
    profile=json.loads(Path('config/advanced_edits.json').read_text())
    data=pd.read_csv('results/fused_evaluation/predictions.csv')
    threshold=profile['review_threshold']
    positives=data[(data.split=='test') & (data.domain=='gptimage1_audit') & (data.review_strength>threshold)]
    if positives.empty:raise ValueError('No measured OpenAI improvement; do not advertise the new default')
    edited=positives.loc[positives.trufor.idxmin()]
    real=data[(data.split=='test') & (data.label==0) & (data.review_strength<=threshold)].iloc[0]
    missed=data[(data.split=='test') & (data.label==1) & (data.review_strength<=threshold)]
    cases=[('OpenAI_edit_missed_by_TruFor',edited),('real_control',real)]
    old_threshold=json.loads(Path('config/local_edits.json').read_text())['review_threshold']
    partial=data[(data.split=='test') & (data.domain=='cocoglide') & (data.review_strength>threshold) & (data.trufor<old_threshold)]
    if len(partial):cases.append(('new_partial_edit_signal',partial.sort_values('trufor').iloc[0]))
    if len(missed):cases.append(('retained_miss',missed.iloc[0]))
    records=[]
    for kind,row in cases:
        path=Path(row.path)
        with Image.open(path) as img:extension='.jpg' if img.format=='JPEG' else '.png'
        job_id=None
        try:
            response=requests.post(url+'/jobs',files={'file':(path.stem+extension,path.read_bytes())},data={'options':json.dumps(options)},timeout=30)
            response.raise_for_status();job_id=response.json()['id'];deadline=time.monotonic()+600
            while time.monotonic()<deadline:
                response=requests.get(url+'/jobs/'+job_id,timeout=30);response.raise_for_status();job=response.json()
                if job['status'] in ('completed','failed'):break
                time.sleep(.5)
            assert job['status']=='completed',job.get('error')
            result=job['result'];local=result['local_edits']
            assert local['status']=='completed',local
            assert abs(local['score']-row.review_strength)<2e-5,(local['score'],row.review_strength)
            assert not local['used_in_ensemble_score']
            details=result['calibration']['frame_details'][0]
            main=float(expit(details['intercept']+details['has_face_contribution']+sum(details['logit_contributions'].values())))
            assert abs(main-result['p_fake'])<1e-7
            assert any('FUSED' in m['name'] for m in local['detectors'])
            for detector in local['detectors']:
                with Image.open(io.BytesIO(base64.b64decode(detector['anomaly_map'].split(',')[1]))) as image:
                    assert list(image.size)==local['map_size']
            if local['review_required']:assert result['verdict']!='Likely Real'
            record={'case':kind,'filename':path.name,'synthesis_face_score':result['p_fake'],'old_trufor':row.trufor,
                'new_local_score':local['score'],'review_required':local['review_required'],'verdict':result['verdict'],
                'local_models':[m['name'] for m in local['detectors']],'elapsed':result['elapsed']}
            records.append(record);print(json.dumps(record),flush=True)
        finally:
            if job_id:requests.delete(url+'/jobs/'+job_id,timeout=30).raise_for_status()
    Path('results/fused_evaluation/live_checks.json').write_text(json.dumps(records,indent=2))


if __name__=='__main__':main()
