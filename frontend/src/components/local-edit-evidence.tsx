'use client';
import { useState } from 'react';
import type { LocalEdits } from '@/lib/api';

export function LocalEditEvidence({evidence}:{evidence?:LocalEdits}) {
 const [selection,setSelection]=useState('');
 if(!evidence)return null;
 const maps=evidence.detectors?.length?evidence.detectors:[{overlay:undefined,name:evidence.model||'TruFor',score:evidence.score,anomaly_map:evidence.anomaly_map,reliability_map:evidence.reliability_map,analyzed_size:evidence.analyzed_size}];
 const selected=maps.find(m=>m.name===selection)||maps.find(m=>m.name===evidence.primary_model)||maps[0];
 return <section className="local-edit-evidence" aria-label="Local editing evidence" data-testid="local-edit-evidence">
  <div className="section-heading"><h3>Local editing check</h3><span>{evidence.model||'TruFor'} · {evidence.status==='degraded'?'Incomplete':evidence.status==='completed'?'Experimental':evidence.status==='error'?'Unavailable':'Not run'}</span></div>
  <p>{evidence.message}</p>
  {['completed','degraded'].includes(evidence.status)&&<>
   <dl className="local-edit-stats"><div><dt>{evidence.review_policy?'Review strength':'Manipulation score'}</dt><dd>{evidence.score==null?'Unavailable':evidence.score.toFixed(3)}</dd></div><div><dt>Review threshold</dt><dd>{evidence.review_threshold?.toFixed(3)}</dd></div><div><dt>Analyzed resolution</dt><dd>{selected.analyzed_size?.join(' × ')}</dd></div></dl>
   <p className="footnote">Review strength is a normalized distance above specialist cutoffs, separate from the synthesis/face score. It is not a calibrated probability of AI use. {evidence.resized?'The image was resized for analysis; this can erase editing traces.':''}</p>
   {evidence.branches&&<div className="table-scroll"><table><thead><tr><th>Review branch</th><th>Score</th><th>Cutoff</th><th>Review</th></tr></thead><tbody>{Object.entries(evidence.branches).map(([name,b])=><tr key={name}><td>{name==='local_stack'?'General local stack':'FUSED So-Fake specialist'}</td><td>{b.score.toFixed(6)}</td><td>{b.threshold.toFixed(6)}</td><td>{b.review_required?'Required':'No strong signal'}</td></tr>)}</tbody></table></div>}
   {evidence.detectors?.length?<div className="table-scroll"><table><thead><tr><th>Local detector</th><th>Raw score</th><th>Fitted coefficient</th></tr></thead><tbody>{evidence.detectors.map(m=><tr key={m.name}><td>{m.name}</td><td>{m.name.includes('So-Fake')?m.score.toFixed(6):m.score.toFixed(3)}</td><td>{m.coefficient.toFixed(3)}</td></tr>)}</tbody></table></div>:null}
   {maps.length>1&&<label className="range-label">Localization model<select value={selected.name} onChange={e=>setSelection(e.target.value)}>{maps.map(m=><option key={m.name}>{m.name}</option>)}</select></label>}
   <div className="local-edit-maps"><figure><img src={evidence.original} alt="Full image checked for local edits"/><figcaption>Analyzed image</figcaption></figure><figure><img src={selected.anomaly_map||undefined} alt={`${selected.name} manipulation map: white indicates stronger local anomaly`}/><figcaption>Manipulation · white = stronger signal</figcaption></figure><figure>{selected.reliability_map?<img src={selected.reliability_map} alt={`${selected.name} reliability map: white indicates higher model confidence`}/>:<div className="image-placeholder">This model has no reliability head.</div>}<figcaption>{selected.reliability_map?'Reliability · white = higher confidence':'No reliability map supplied'}</figcaption></figure></div>
   {selected.overlay && <details><summary>Show manipulation overlay</summary><div className="local-edit-maps"><figure><img src={selected.overlay} alt={selected.name + ' manipulation overlay'}/></figure></div></details>}
   <p className="footnote">Maps use a fixed 0–1 scale. Read any supplied reliability map alongside the anomaly map; neither proves an edit. Maps are aligned to the input aspect ratio. ChatGPT edits and subtle skin retouching may still be missed.</p>
  </>}
  {evidence.errors?.map((error,index)=><p className="notice-text" key={index}>{error.model}: {error.error}</p>)}
  {evidence.recovery&&<p className="footnote">{evidence.recovery}</p>}
  <details><summary>Scope and limitations</summary><p className="footnote">{evidence.limitations}</p>{evidence.profile_id&&<p className="footnote">Evaluation profile {evidence.profile_id}. Local research use; model rights vary.</p>}</details>
 </section>;
}
