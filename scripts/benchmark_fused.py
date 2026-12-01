"""GPU FUSED comparison, including a separate GPT-Image-1 output probe.

Only calibration labels fit the evidence stack and review cutoff. Public source
inputs are not assumed genuine; only the existing published genuine controls are
negative examples. This is a small development study, not production accuracy.
"""
from __future__ import annotations
import json,hashlib,sys,time,gc
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import torch
from PIL import Image,ImageOps
from scipy.optimize import minimize
from scipy.special import expit,logit
from sklearn.metrics import roc_auc_score
from src.models.fused import FusedDetector,RELEASES,SEMANTIC_SHA
from src.models.edit_ensemble import edit_runtime_fingerprint


def main():
    torch.set_num_threads(4)
    if not torch.cuda.is_available():raise RuntimeError('GPU required')
    base=pd.read_csv('results/advanced_edits/predictions.csv')
    base=base.rename(columns={'score':'trufor'})
    openai=pd.read_csv('results/advanced_edits/openai_initial.csv')
    data=pd.concat([base,openai],ignore_index=True)
    if set(data[data.split=='calibration'].group)&set(data[data.split=='test'].group):raise ValueError('Source leakage')
    out=Path('results/fused_evaluation');out.mkdir(exist_ok=True)
    cache=out/'predictions.csv'
    meta_path=out/'inference_meta.json'
    inference_meta={'runtime_fingerprint':edit_runtime_fingerprint(),
        'manifest_sha256':hashlib.sha256(data[['path','group','split','label','domain']].to_csv(index=False).encode()).hexdigest(),
        'semantic_sha256':SEMANTIC_SHA,'fused_releases':{k:list(v) for k,v in RELEASES.items()}}
    if cache.exists():
        if not meta_path.exists() or json.loads(meta_path.read_text())!=inference_meta:raise ValueError('Cached FUSED inference protocol changed; archive prior results and rerun')
        previous=pd.read_csv(cache)
        if not previous[['path','group','split','label','domain']].equals(data[['path','group','split','label','domain']]):raise ValueError('Cached inference manifest differs')
        data=previous
    else:meta_path.write_text(json.dumps(inference_meta,indent=2))
    start=time.monotonic()
    for variant in ('opensdi','sofake'):
        column='fused_'+variant
        if column in data and data[column].notna().all():continue
        m=FusedDetector(variant)
        print('Loaded',variant,flush=True)
        for i,row in data.iterrows():
            if column in data and pd.notna(row.get(column)):continue
            with Image.open(row.path) as image:r=m.predict(ImageOps.exif_transpose(image))
            data.loc[i,column]=r['score']
            if isinstance(row.get('mask'),str) and row['mask']:
                mask=np.asarray(Image.open(row['mask']).convert('L').resize((512,512),Image.Resampling.NEAREST))>127
                data.loc[i,column+'_pixel_auc']=roc_auc_score(mask.ravel(),r['anomaly'].ravel())
            if (i+1)%20==0:
                data.to_csv(cache,index=False)
                print(variant,i+1,'/',len(data),round(time.monotonic()-start,1),'s',flush=True)
        m.offload();del m;gc.collect();data.to_csv(cache,index=False)
    features=['trufor','sota_top','fused_opensdi','fused_sofake']
    x=logit(np.clip(data[features].to_numpy(),1e-6,1-1e-6));y=data.label.to_numpy()
    fit=(data.split=='calibration').to_numpy();test=~fit
    weights=np.zeros(len(data))
    for label in (0,1):
        domains=data[fit & (y==label)].domain.unique()
        for domain in domains:
            rows=fit & (y==label) & (data.domain==domain)
            groups=data[rows].group.unique()
            for group in groups:
                indices=rows & (data.group==group)
                weights[indices]=1/(2*len(domains)*len(groups)*int(indices.sum()))
    def objective(p):
        z=p[0]+x@p[1:];delta=weights*(expit(z)-y)
        return float(np.sum(weights*(np.logaddexp(0,z)-y*z))+.01*np.square(p[1:]).sum()),np.r_[delta.sum(),x.T@delta+.02*p[1:]]
    fitted=minimize(objective,np.r_[0,np.ones(len(features))*.2],jac=True,method='L-BFGS-B',bounds=[(None,None)]+[(0,None)]*len(features))
    if not fitted.success:raise RuntimeError(fitted.message)
    data['local_stack']=expit(fitted.x[0]+x@fitted.x[1:])
    metrics={}
    for name in features+['local_stack']:
        threshold=max(.5,*[float(np.quantile(part[name],.95,method='higher')) for _,part in data[fit & (y==0)].groupby('domain')])
        metrics[name]={'threshold':threshold,'real_false_alarms':int((data[test & (y==0)][name]>threshold).sum()),'real':int((test & (y==0)).sum())}
        metrics[name]['real_by_domain']={domain:{'flagged':int((part[name]>threshold).sum()),'total':len(part)} for domain,part in data[test & (y==0)].groupby('domain')}
        for domain in ['cocoglide','gptimage1_audit']:
            edited=data[test & (y==1) & (data.domain==domain)]
            controls=data[test & (y==0)]
            cohort=pd.concat([edited,controls])
            metrics[name][domain]={'flagged':int((edited[name]>threshold).sum()),'total':len(edited),
                'auc_against_separate_real_controls':float(roc_auc_score(cohort.label,cohort[name]))}
    measurements=out/'gpu_measurements.json'
    peak=torch.cuda.max_memory_allocated()/1024**3
    if peak:
        measurements.write_text(json.dumps({'peak_allocated_gb':peak,'runtime_fingerprint':edit_runtime_fingerprint()},indent=2))
    elif measurements.exists():
        recorded=json.loads(measurements.read_text())
        if recorded['runtime_fingerprint']==edit_runtime_fingerprint():peak=recorded['peak_allocated_gb']
    profile={'method':'nonnegative_logistic_local_stack','features':features,'intercept':float(fitted.x[0]),
        'coefficients':dict(zip(features,fitted.x[1:].tolist())),'review_threshold':metrics['local_stack']['threshold'],
        'threshold_policy':'Strictly above max(0.5, per-domain calibration-real 95th higher quantile); test labels never choose the threshold.',
        'l2':.01,'fit_counts':data[fit].groupby(['domain','label']).size().to_string(),'test':metrics,
        'runtime_fingerprint':edit_runtime_fingerprint(),
        'fused_releases':RELEASES,'semantic_sha256':SEMANTIC_SHA,
        'fused_metadata':json.loads(Path('config/model_configs/fused.json').read_text()),
        'detectivesam_metadata':json.loads(Path('config/model_configs/detectivesam.json').read_text()),
        'trufor_profile':json.loads(Path('config/local_edits.json').read_text())['profile_id'],
        'precision':'FUSED FP16 conv/linear weights with float32 normalization and CUDA autocast; So-Fake channels-last, OpenSDID contiguous. DetectiveSAM float32 weights with CUDA autocast, TruFor float32. TF32 off.',
        'manifest_sha256':hashlib.sha256(data[['path','group','split','label','domain']].to_csv(index=False).encode()).hexdigest(),
        'gpu':torch.cuda.get_device_name(),'peak_allocated_gb':peak,
        'limitations':['Small development study comparing multiple candidates; unknown pretrained training overlap.',
            'GPT-Image-1 audit outputs are a selected older-model editing probe, not current ChatGPT accuracy.',
            'Source audit inputs may be synthetic, so only outputs are positive examples; authentic negatives are separate controls.',
            'Clothes/background/skin changes in the user\'s actual photos remain unverified; no universal detector claim.']}
    # A dedicated OpenAI-oriented specialist must not be diluted by other tasks.
    # This OR review policy is selected during model comparison: report it as a
    # development result, not a fresh blind validation. Each branch cutoff is
    # fixed by calibration-real data only; no threshold is tuned on test labels.
    from src.models.edit_ensemble import apply_edit_review
    profile['review_policy']='specialist_union_v1'
    profile['stack_review_threshold']=profile['review_threshold']
    profile['specialist_cutoffs']={'fused_sofake':metrics['fused_sofake']['threshold']}
    profile['review_threshold']=.5
    profile['review_strength_note']='sigmoid(max branch logit(score)-logit(calibration-real cutoff)); a normalized review margin, not an AI probability'
    strengths=[apply_edit_review(row,profile)[0] for row in data[features].to_dict('records')]
    data['review_strength']=strengths
    flags=data.review_strength>.5
    profile['test']['specialist_union']={'real_false_alarms':int((flags & test & (y==0)).sum()),'real':int((test & (y==0)).sum()),
        **{domain:{'flagged':int((flags & test & (y==1) & (data.domain==domain)).sum()),'total':int((test & (y==1) & (data.domain==domain)).sum())} for domain in ['cocoglide','gptimage1_audit']}}
    profile['limitations'].append('Specialist OR policy was selected after candidate comparison on this development probe; no new blind test. Union may flag more real images than either branch alone.')
    profile['profile_id']=hashlib.sha256(json.dumps(profile,sort_keys=True).encode()).hexdigest()[:16]
    (out/'report.json').write_text(json.dumps(profile,indent=2));data.to_csv(cache,index=False)
    print(json.dumps(profile,indent=2),flush=True)


if __name__=='__main__':main()
