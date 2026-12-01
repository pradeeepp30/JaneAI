"""Review boundaries, artifact consistency, and separation of evidence tasks."""
import json
import pytest
from src.models.local_edits import needs_local_review, read_local_profile
from src.api.local_edits import attach_local_evidence, check_local_edits


def test_threshold_is_strict_and_rejects_invalid_scores():
    assert not needs_local_review(.8,.8)
    assert needs_local_review(.800001,.8)
    for value in (float('nan'),float('inf'),-.1,1.1):
        with pytest.raises(ValueError):
            needs_local_review(value,.8)


def test_profile_detects_changed_threshold(tmp_path):
    profile = read_local_profile()
    profile['review_threshold'] = .2
    path = tmp_path/'profile.json'
    path.write_text(json.dumps(profile))
    with pytest.raises(ValueError, match='fingerprint'):
        read_local_profile(path)


@pytest.mark.parametrize('evidence',[
    {'status':'completed','review_required':True},
    {'status':'error','message':'missing weights'}])
def test_local_evidence_requires_review_without_changing_main_score(evidence):
    result = {'p_fake':.12,'verdict':'Likely Real','review_policy_version':'test','review_reasons':[]}
    attach_local_evidence(result,evidence)
    assert result['p_fake']==.12 and result['verdict']=='Uncertain'
    assert result['review_reasons']


def test_negative_local_evidence_does_not_override_positive_classifier():
    result = {'p_fake':.9,'verdict':'Likely Fake','review_policy_version':'test'}
    attach_local_evidence(result,{'status':'completed','review_required':False})
    assert result['p_fake']==.9 and result['verdict']=='Likely Fake'
    assert 'can be missed' in result['warnings'][0]


def test_agreeing_local_positive_does_not_downgrade_a_likely_fake():
    result={'p_fake':.98,'verdict':'Likely Fake','review_policy_version':'test'}
    attach_local_evidence(result,{'status':'completed','review_required':True})
    assert result['verdict']=='Likely Fake' and result['p_fake']==.98


def test_video_is_not_reported_as_locally_checked():
    evidence = check_local_edits({},None)
    assert evidence['status']=='not_run' and 'score' not in evidence


def test_missing_weights_return_explicit_error_and_keep_other_results(monkeypatch):
    import src.api.local_edits as service
    from PIL import Image
    def missing():
        raise FileNotFoundError('TruFor weights missing')
    monkeypatch.setattr(service,'_detector',missing)
    import src.api.advanced_edits as advanced
    monkeypatch.setattr(advanced,'advanced_detector',lambda name:missing())
    job = {'cancelled':False,'events':[],'progress':.9}
    evidence = service.check_local_edits(job,Image.new('RGB',(128,128)))
    assert evidence['status']=='error'
    assert 'weights missing' in evidence['message'] or any('weights missing' in e['error'] for e in evidence.get('errors',[]))
    assert evidence.get('score') is None and evidence.get('anomaly_map') is None
    result = {'p_fake':.17,'verdict':'Likely Real','models':{'existing':.17},'review_policy_version':'test'}
    attach_local_evidence(result,evidence)
    assert result['verdict']=='Uncertain' and result['models']=={'existing':.17}
