"""Local, sequential GPU inference for the evaluated advanced editing stack."""
from __future__ import annotations
import base64,io,logging,time
from dataclasses import asdict
from src.models.execution import detector_record
from src.utils.privacy import safe_error
from functools import lru_cache
import numpy as np
from PIL import Image
from src.models.edit_ensemble import read_edit_ensemble,apply_edit_review
from src.models.local_edits import read_local_profile,needs_local_review
from src.utils.device import get_device
from src.data.forensics import overlay
from src.models.edit_device import predict_edit

logger=logging.getLogger(__name__)
NAMES={'trufor':'TruFor','sota_top':'DetectiveSAM newer-editor release','fused_opensdi':'FUSED OpenSDID','fused_sofake':'FUSED So-Fake'}


@lru_cache(maxsize=3)
def advanced_detector(name:str):
    if name=='sota_top':
        from src.models.detectivesam import DetectiveSAM
        return DetectiveSAM('sota',str(get_device()))
    from src.models.fused import FusedDetector
    return FusedDetector(name.removeprefix('fused_'),str(get_device()))


def run_advanced_check(job:dict,image:Image.Image, measurements:dict|None=None)->dict:
    from src.api.server import check_cancel,event
    from src.api.local_edits import _detector,LIMITATION
    profile=read_edit_ensemble()
    old=read_local_profile()
    if profile['trufor_profile']!=old['profile_id']:raise ValueError('TruFor preprocessing/profile changed after fitting the advanced stack')
    preview = image if image.mode == 'RGB' else image.convert('RGB')
    if max(preview.size) > 640:
        preview = preview.copy()
        preview.thumbnail((640,640))
    def png(value):
        b=io.BytesIO();value.save(b,format='PNG');return 'data:image/png;base64,'+base64.b64encode(b.getvalue()).decode()
    def map_png(values):
        # Fixed absolute scale; project native square maps back to input aspect.
        values=np.rint(np.clip(values,0,1)*255).astype(np.uint8)
        return png(Image.fromarray(values).resize(preview.size,Image.Resampling.BILINEAR))
    planned=['trufor']+sorted(({k for k,v in profile['coefficients'].items() if k!='trufor' and v>1e-8})|set(profile['specialist_cutoffs']))
    scores,records,errors={},[],[]
    for index,name in enumerate(planned):
        check_cancel(job)
        event(job,'Running local editing check: '+NAMES[name],.9+.07*index/len(planned))
        detector=None
        run = detector_record(name, NAMES[name], NAMES[name], None, "localization")
        job.setdefault("detector_runs", {})[NAMES[name]] = run
        run.update(status="loading_model", device=str(get_device()))
        job["phase"] = "loading_model"
        started = time.perf_counter()
        try:
            detector=_detector() if name=='trufor' else advanced_detector(name)
            if name=='trufor' and any(old[k]!=detector.metadata[k] for k in ('weights_sha256','source_revision')):
                raise ValueError('TruFor release changed after fitting the advanced stack')
            if detector.mapping.summary()!=old['label_mapping']:raise ValueError(f'{NAMES[name]} label mapping changed after fitting')
            run.update(load_seconds=time.perf_counter()-started, class_label_mapping=asdict(detector.mapping),
                       checkpoint_revision=detector.metadata.get("weights_revision") or detector.metadata.get("weights_sha256"),
                       status="running_inference")
            job["phase"] = "running_inference"
            started = time.perf_counter()
            check_cancel(job)
            result=predict_edit(detector,image)
            check_cancel(job)
            run.update(inference_seconds=time.perf_counter()-started, raw_score=result["score"],
                       preprocessing={"original_size":list(image.size),"analyzed_size":result["analyzed_size"]})
            if name == "trufor" and measurements is not None:
                measurements[name] = (result, detector.metadata["weights_sha256"], str(detector.device))
            scores[name]=result['score']
            record={'feature':name,'name':NAMES[name],'score':result['score'],'coefficient':profile['coefficients'].get(name,0),
                'analyzed_size':result['analyzed_size'],'anomaly_map':map_png(result['anomaly']),
                'overlay':png(overlay(preview, result['anomaly'])),
                'label_mapping':detector.mapping.summary()}
            if 'reliability' in result:record['reliability_map']=map_png(result['reliability'])
            path = f"/local_edits/detectors/{len(records)}"
            run.update(status="completed", localization_map_ref=path+"/anomaly_map",
                       reliability_map_ref=path+"/reliability_map" if "reliability" in result else None)
            records.append(record)
        except InterruptedError:
            run['status'] = 'cancelled'
            raise
        except (OSError,ValueError,KeyError,RuntimeError,ImportError) as exc:
            run.update(status='failed',error=safe_error(exc))
            logger.error('Local detector failed: %s (%s)',name,type(exc).__name__)
            errors.append({'model':NAMES[name],'error':safe_error(exc)})
            event(job,f'{NAMES[name]} unavailable: {exc}',.96,'warning')
        finally:
            if detector is not None:detector.offload()
    check_cancel(job)
    score,contributions,branches=None,{},{}
    try:score,branches,contributions=apply_edit_review(scores,profile)
    except ValueError as exc:
        errors.append({'model':'Local editing stack','error':safe_error(exc)})
    flagged=score is not None and needs_local_review(score,profile['review_threshold'])
    # Follow the actual review branch, never manufacture a more dramatic map.
    triggering=[r for r in records if branches.get(r['feature'],{}).get('review_required')]
    primary=triggering[0] if triggering else max(records,key=lambda r:r['coefficient']) if records else None
    status='degraded' if errors and records else 'error' if errors else 'completed'
    return {'status':status,'model':'Advanced local editing ensemble','score':score,
        'review_threshold':profile['review_threshold'],'review_required':bool(flagged),
        'message':'Some local detectors failed; review is required.' if errors else
            'Possible localized editing; inspect the maps and verify the source.' if flagged else
            'No strong local editing signal. This does not rule out ChatGPT edits.',
        'original':png(preview),'anomaly_map':primary['anomaly_map'] if primary else None,
        'reliability_map':primary.get('reliability_map') if primary else None,'primary_model':primary['name'] if primary else None,
        'analyzed_size':primary['analyzed_size'] if primary else None,'map_size':list(preview.size),'original_size':list(image.size),
        'resized':True,'detectors':records,'errors':errors,'contributions':contributions,'intercept':profile['intercept'],
        'profile_id':profile['profile_id'],'used_in_ensemble_score':False,'benchmark':profile['test'],
        'device':str(get_device()),
        'review_policy':profile['review_policy'],'review_strength_note':profile['review_strength_note'],'branches':branches,
        'limitations':LIMITATION+' The OpenAI probe uses selected GPT-Image-1 outputs, not current ChatGPT accuracy.',
        'recovery':('Repair weights with python scripts/install_fused.py, scripts/install_detectivesam.py and scripts/install_trufor.py as needed. Official FUSED replacement/source: https://huggingface.co/aonuzhdin/FUSED .') if errors else None,
        'license':'Local research integration; redistribution rights vary by checkpoint.'}
