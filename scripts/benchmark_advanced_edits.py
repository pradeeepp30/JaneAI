"""Compare both DetectiveSAM releases to the frozen TruFor paired-image probe.

Uses only the existing calibration split to fit a nonnegative logistic local
evidence stack and its conservative real-control review threshold. Test masks
and labels enter metrics only. Does not modify the synthesis/face ensemble.
"""
from __future__ import annotations
import hashlib
import json
import sys
import time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from scipy.optimize import minimize
from scipy.special import expit,logit
from sklearn.metrics import roc_auc_score
from src.models.detectivesam import DetectiveSAM, RELEASES


def main() -> None:
    torch.set_num_threads(4)
    if not torch.cuda.is_available():raise RuntimeError("GPU required for this experiment")
    frame = pd.read_csv('results/local_edits/predictions.csv',dtype={'group':str})
    output=Path('results/advanced_edits');output.mkdir(parents=True,exist_ok=True)
    started=time.monotonic()
    for variant in ('baseline','sota'):
        detector=DetectiveSAM(variant)
        for i,row in frame.iterrows():
            with Image.open(row.path) as image:result=detector.predict(ImageOps.exif_transpose(image))
            frame.loc[i,variant+'_top']=result['score']
            frame.loc[i,variant+'_mean']=result['mean']
            if isinstance(row['mask'],str) and row['mask']:
                mask=np.asarray(Image.open(row['mask']).convert('L').resize((512,512),Image.Resampling.NEAREST))>127
                frame.loc[i,variant+'_pixel_auc']=roc_auc_score(mask.ravel(),result['anomaly'].ravel())
            if (i+1)%40==0:print(f'{variant}: {i+1}/{len(frame)} ({time.monotonic()-started:.1f}s)',flush=True)
        detector.offload();del detector
        frame.to_csv(output/'predictions.csv',index=False)
    fit=frame.split=='calibration'
    real_fit=fit & (frame.label==0)
    test=~fit
    names=['score','baseline_top','baseline_mean','sota_top','sota_mean']
    x=logit(np.clip(frame[names].to_numpy(),1e-6,1-1e-6))
    y=frame.label.to_numpy()
    # Equal total class mass; within real, equal domain mass; correlated source
    # versions share their domain's fitting mass. L2 is fixed before evaluation.
    weights=np.zeros(len(frame))
    for label in (0,1):
        domains=frame[fit & (frame.label==label)].domain.unique()
        for domain in domains:
            rows=fit & (frame.label==label) & (frame.domain==domain)
            groups=frame[rows].group.unique()
            for group in groups:
                indices=rows & (frame.group==group)
                weights[indices]=1/(2*len(domains)*len(groups)*int(indices.sum()))
    def objective(params):
        z=params[0]+x@params[1:]
        value=float(np.sum(weights*(np.logaddexp(0,z)-y*z))+.01*np.square(params[1:]).sum())
        delta=weights*(expit(z)-y)
        return value,np.r_[delta.sum(),x.T@delta+.02*params[1:]]
    fitted=minimize(objective,np.r_[0.,np.ones(len(names))*.2],jac=True,method='L-BFGS-B',bounds=[(None,None)]+[(0,None)]*len(names))
    if not fitted.success:raise RuntimeError(fitted.message)
    frame['local_stack']=expit(fitted.x[0]+x@fitted.x[1:])
    metrics={}
    thresholds={}
    for name in names+['local_stack']:
        threshold=max(.5,*[float(np.quantile(part[name],.95,method='higher')) for _,part in frame[real_fit].groupby('domain')])
        thresholds[name]=threshold
        edited=frame[test & (frame.label==1)]
        genuine=frame[test & (frame.label==0)]
        paired=frame[test & (frame.domain=='cocoglide')]
        metrics[name]={'threshold':threshold,'edits_flagged':int((edited[name]>threshold).sum()),'edits':len(edited),
            'real_false_alarms':int((genuine[name]>threshold).sum()),'real':len(genuine),
            'cocoglide_auc':roc_auc_score(paired.label,paired[name])}
    profile={'method':'nonnegative_logistic_local_stack','intercept':float(fitted.x[0]),
        'coefficients':dict(zip(names,fitted.x[1:].tolist())), 'review_threshold':thresholds['local_stack'],
        'features':names,'l2':.01,'fit_real_counts':frame[real_fit].groupby('domain').size().to_dict(),
        'test':metrics, 'detector_releases':RELEASES,
        'detectivesam_metadata':json.loads(Path('config/model_configs/detectivesam.json').read_text()),
        'trufor_profile':json.loads(Path('config/local_edits.json').read_text())['profile_id'],
        'precision':'DetectiveSAM CUDA float16 autocast; TruFor float32; TF32 disabled',
        'noise_seed':'SHA256 of bilinear-resized RGB pixels, first 8 bytes big-endian modulo 2**31, noise stream +1',
        'statistic':'mean of strongest 1% pixels, and map mean; no reference, filename, or mask input',
        'gpu':torch.cuda.get_device_name(),'peak_allocated_gb':torch.cuda.max_memory_allocated()/1024**3,
        'pixel_auc':{v:float(frame[test & (frame.label==1)][v+'_pixel_auc'].mean()) for v in ('baseline','sota')},
        'limitations':['Same small development probe used to compare candidates; not a new independent accuracy test.',
            'CocoGlide only measures GLIDE inpainting; modern clothes/skin edits are not validated.',
            'Unknown pretrained detector training overlap; correlated web controls; score is not proof of AI use.']}
    profile['profile_id']=hashlib.sha256(json.dumps(profile,sort_keys=True).encode()).hexdigest()[:16]
    (output/'report.json').write_text(json.dumps(profile,indent=2))
    frame.to_csv(output/'predictions.csv',index=False)
    print(json.dumps(profile,indent=2))


if __name__=='__main__':main()
