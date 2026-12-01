"""Validated local-edit stacking artifact; independent of the synthesis stack."""
from __future__ import annotations
import hashlib,json,math
from pathlib import Path
import numpy as np
from scipy.special import expit,logit
from src.models.registry import PROJECT_ROOT

PROFILE=PROJECT_ROOT/'config/advanced_edits.json'
FEATURES={'trufor','sota_top','fused_opensdi','fused_sofake'}


def edit_runtime_fingerprint()->str:
    """Invalidate fitted coefficients after preprocessing/architecture changes."""
    root=PROJECT_ROOT/'src/models'
    paths=[root/name for name in ('fused.py','detectivesam.py','local_edits.py')]
    for folder in ('_fused','_sam2','_detectivesam','_trufor'):
        paths.extend((root/folder).rglob('*.py'))
    digest=hashlib.sha256()
    for path in sorted(paths):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(path.read_text(encoding='utf8').replace('\r\n','\n').encode())
    return digest.hexdigest()


def read_edit_ensemble(path:Path|None=None)->dict:
    p=json.loads((path or PROFILE).read_text())
    actual=hashlib.sha256(json.dumps({k:v for k,v in p.items() if k!='profile_id'},sort_keys=True).encode()).hexdigest()[:16]
    if p['profile_id']!=actual:raise ValueError('Advanced edit profile fingerprint differs; refit the profile')
    if p['runtime_fingerprint']!=edit_runtime_fingerprint():raise ValueError('Local model/preprocessing code changed after fitting; refit the advanced profile')
    if p['method']!='nonnegative_logistic_local_stack':raise ValueError('Unsupported edit stack method')
    if set(p['coefficients'])-FEATURES:raise ValueError('Unknown local edit features')
    if not math.isfinite(p['intercept']) or any(not math.isfinite(v) or v<0 for v in p['coefficients'].values()):raise ValueError('Invalid local edit coefficients')
    if not .5<=p['review_threshold']<=1:raise ValueError('Invalid advanced review cutoff')
    if p['review_policy']!='specialist_union_v1' or p['review_threshold']!=.5:raise ValueError('Unsupported local review policy')
    if not 0<p['stack_review_threshold']<1 or any(k not in FEATURES or not 0<v<1 for k,v in p['specialist_cutoffs'].items()):raise ValueError('Invalid local specialist cutoff')
    for name,key in [('fused','fused_metadata'),('detectivesam','detectivesam_metadata')]:
        if p[key]!=json.loads((PROJECT_ROOT/f'config/model_configs/{name}.json').read_text()):raise ValueError(f'{name} release metadata changed after fitting')
    return p


def apply_edit_ensemble(scores:dict[str,float],profile:dict)->tuple[float,dict[str,float]]:
    contributions={}
    for name,coefficient in profile['coefficients'].items():
        if coefficient<=1e-8:continue
        if name not in scores:raise ValueError(f'Required local detector missing: {name}')
        value=scores[name]
        if not np.isfinite(value) or not 0<=value<=1:raise ValueError(f'Invalid edit feature: {name}')
        contributions[name]=float(coefficient*logit(np.clip(value,1e-6,1-1e-6)))
    if not contributions:raise ValueError('No active local detectors in profile')
    return float(expit(profile['intercept']+sum(contributions.values()))),contributions


def apply_edit_review(scores:dict[str,float],profile:dict)->tuple[float,dict,dict]:
    """OR independent review branches using normalized logit margins, not a probability boost."""
    stack,contributions=apply_edit_ensemble(scores,profile)
    branches={'local_stack':{'score':stack,'threshold':profile['stack_review_threshold']}}
    for name,threshold in profile['specialist_cutoffs'].items():
        if name not in scores:raise ValueError(f'Required specialist missing: {name}')
        value=scores[name]
        if not np.isfinite(value) or not 0<=value<=1:raise ValueError(f'Invalid specialist score: {name}')
        branches[name]={'score':value,'threshold':threshold}
    margins=[]
    for row in branches.values():
        margin=float(logit(np.clip(row['score'],1e-6,1-1e-6))-logit(np.clip(row['threshold'],1e-6,1-1e-6)))
        row['review_required']=row['score']>row['threshold']
        margins.append(margin)
    return float(expit(max(margins))),branches,contributions


def edit_registry()->dict:
    """Expose separate local models without adding them to image/face toggles."""
    profile,error=None,None
    if PROFILE.exists():
        try:profile=read_edit_ensemble()
        except (OSError,ValueError,KeyError) as exc:error=str(exc)
    definitions=[
        ('trufor','TruFor','checkpoints/trufor/model.safetensors','https://github.com/grip-unina/TruFor'),
        ('sota_top','DetectiveSAM newer-editor release','checkpoints/detectivesam/checkpoints/detective_sam_sota.pth','https://huggingface.co/Gertlek/DetectiveSAM'),
        ('fused_opensdi','FUSED OpenSDID','checkpoints/fused/fused_opensdi.pth','https://huggingface.co/aonuzhdin/FUSED'),
        ('fused_sofake','FUSED So-Fake','checkpoints/fused/fused_sofake.pth','https://huggingface.co/aonuzhdin/FUSED'),
    ]
    models=[]
    for key,name,path,source in definitions:
        coefficient=profile['coefficients'].get(key,0.) if profile else None
        available=(PROJECT_ROOT/path).is_file()
        if key.startswith('fused_'):available=available and (PROJECT_ROOT/'checkpoints/fused/model.safetensors').is_file()
        models.append({'name':name,'feature':key,'available':available,'source':source,'coefficient':coefficient,
            'selected':bool(profile and coefficient>1e-8) or key=='trufor',
            'description':'Independent manipulation/reliability maps' if key=='trufor' else 'Image detector and localization head' if key.startswith('fused_') else 'Localization mask statistics; no image classification head'})
    return {'models':models,'profile_id':profile['profile_id'] if profile else None,'error':error}
