'use client';
import { InspectorSummary } from './evidence-desk';
import { useEffect, useRef, useState, type CSSProperties } from 'react';
import { CaseSummary } from '@/components/case-summary';
import { ForensicEvidence } from '@/components/forensic-evidence';
import { ContentCredentials } from '@/components/content-credentials';
import { ProvenanceTimeline } from '@/components/provenance-timeline';
import { FileProperties } from '@/components/file-properties';
import { LocalEditEvidence } from '@/components/local-edit-evidence';
import { SpecimenStage } from '@/components/specimen-stage';
import { explanationModels, type Job, type Result } from '@/lib/api';

type Props = {
 originalUrl?:string; currentEditProfile?:string|null; job?:Job; device:string; tab:string; setTab:(value:string)=>void;
 face:number; setFace:(value:number)=>void; model:string; setModel:(value:string)=>void;
 method:string; setMethod:(value:string)=>void; opacity:number; setOpacity:(value:number)=>void;
 overlay:{overlay:string;method:string;target:string}|null; resetOverlay:()=>void;
 explaining:boolean; explain:()=>void; exportReport:(csv?:boolean)=>void; cancel:()=>void;
};
const percent = (value:number) => (value*100).toFixed(1)+'%';

function ModelScores({result}:{result:Result}) {
 const runs=result.detector_results;
 if(runs?.length) return <details><summary>Model scores</summary>
  <p className="footnote">Scores apply to their listed task. Raw responses do not represent calibrated probabilities.</p>
  {!!result.calibration?.missing_models.length&&<p>Missing required models: {result.calibration.missing_models.join(', ')}</p>}
  {Array.from(new Set(runs.map(row=>row.specialization))).map(task=><section key={task}>
   <h3>{task}</h3><div className="table-scroll"><table><thead><tr><th>Detector</th><th>Prediction</th><th>Raw score</th><th>Calibrated</th><th>Execution</th></tr></thead>
   <tbody>{runs.filter(row=>row.specialization===task).map(row=><tr key={row.name}><td>{row.name}<small className="model-meta mono">{row.architecture} {row.checkpoint_revision}</small></td>
    <td>{row.predicted_class??'Unavailable'}</td><td>{row.raw_score?.toFixed(4)??'Unavailable'}</td><td>{row.calibrated_probability==null?'Unavailable':percent(row.calibrated_probability)}</td>
    <td>{row.status.replaceAll('_',' ')} {row.device} {row.inference_seconds!=null&&`${row.inference_seconds.toFixed(2)} s`}{row.error&&<small className="model-meta">{row.error}</small>}</td></tr>)}</tbody></table></div>
  </section>)}
 </details>;
 const stack = result.calibration?.method==='logistic_stack';
 return <details>
  <summary>Model scores</summary>
  <p className="footnote">Recorded ensemble {percent(result.p_fake)}. Compare responses within the same task. Synthesis, face manipulation and localization look for different evidence.</p>
  <div className="table-scroll"><table>
   <thead><tr><th>Detector</th><th>Raw score</th><th>Task</th><th>Calibrated</th><th>{stack?'Coefficient':'Weight'}</th><th>Runtime</th></tr></thead>
   <tbody>{Object.entries(result.models).map(([name,value])=>{
    const metadata = result.model_metadata?.[name] as {scope?:string;revision?:string;architecture?:string}|undefined;
    const runtime=result.detector_telemetry?.[name];
    const calibrated = result.calibration?.calibrated_probabilities[name];
    const coefficient = result.calibration?.coefficients?.[name];
    const weight = result.calibration?.weights[name];
    return <tr key={name}><td>{name}<small className="model-meta mono">{metadata?.architecture} {metadata?.revision?.slice(0,10)}</small></td><td>{percent(value)}</td>
     <td>{metadata?.scope==='image'?'Global generation':metadata?.scope==='face'?'Facial integrity':'Configured image classifier'}</td>
     <td>{calibrated==null?'Unavailable':percent(calibrated)}</td>
     <td>{coefficient!=null?coefficient.toFixed(3):weight!=null?percent(weight):'—'}</td>
     <td>{runtime?`${runtime.device} · ${runtime.seconds.toFixed(2)} s`:'Not recorded'}{runtime?.peak_bytes!=null&&<small className="model-meta">{Math.round(runtime.peak_bytes/1048576)} MiB CUDA peak</small>}</td></tr>;
   })}</tbody>
  </table></div>
  {['image','face'].map(scope=>{
   const group=Object.entries(result.models).filter(([name])=>(result.model_metadata?.[name] as {scope?:string})?.scope===scope);
   if(group.length<2)return null;
   return <div className="consensus-strip" key={scope}><h3>{scope==='image'?'Global generation responses':'Facial detector responses'}</h3>{group.map(([name,value])=><div key={name}><span>{name}</span><span className="measurement-track"><span style={{width:percent(value)}}/></span><span className="mono">{percent(value)}</span></div>)}</div>;
  })}
 </details>;
}

function ExplanationControls({p,result}:{p:Props;result:Result}) {
 return <div className="panel-body">
  <h3>Model explanation</h3>
  <div className="control-grid">
   <label>Region<select value={p.face} onChange={event=>{p.setFace(+event.target.value);p.resetOverlay();}}>
    {result.faces.map((region,i)=><option key={i} value={i}>Region {i+1} · {region.full_image?'Full image':'Face'}</option>)}
   </select></label>
   <label>Detector<select value={p.model} onChange={event=>{p.setModel(event.target.value);p.resetOverlay();}}>
    {explanationModels(result,p.face).map(name=><option key={name}>{name}</option>)}
   </select></label>
   <label>Method<select value={p.method} onChange={event=>{p.setMethod(event.target.value);p.resetOverlay();}}>
    <option value="gradcam">Grad-CAM</option><option value="rollout">Attention rollout</option><option value="shap">SHAP (slow)</option>
   </select></label>
  </div>
  <label className="range-label">Generated overlay opacity <span>{percent(p.opacity)}</span>
   <input type="range" min=".1" max=".9" step=".05" value={p.opacity} onChange={event=>{p.setOpacity(+event.target.value);p.resetOverlay();}}/>
  </label>
  <button className="primary" disabled={p.explaining||!p.model} onClick={p.explain}>{p.explaining?'Computing…':'Generate explanation'}</button>
  {p.method==='shap'&&<p className="footnote">SHAP runs repeated masked predictions and can take several minutes on CPU.</p>}
  <p className="footnote">Heatmaps show model focus. They cannot establish whether a region was manipulated.</p>
 </div>;
}

function CaseDetails({open,result,device,close,exportReport}:{open:boolean;result:Result;device:string;close:()=>void;exportReport:Props['exportReport']}) {
 const dialog = useRef<HTMLDialogElement>(null);
 useEffect(()=>{
  const node=dialog.current;
  if(!node || typeof node.showModal!=='function') return;
  if(open&&!node.open) node.showModal();
  if(!open&&node.open) node.close();
 },[open]);
 const calibration=result.calibration;
 return <dialog ref={dialog} className="case-details" aria-labelledby="case-details-heading" onCancel={event=>{event.preventDefault();close();}}>
  <div className="drawer-heading"><h2 id="case-details-heading">Case details</h2><button className="quiet" onClick={close}>Close</button></div>
  <div className="button-row"><button className="secondary" onClick={()=>exportReport()}>JSON report</button><button className="secondary" onClick={()=>exportReport(true)}>CSV scores</button></div>
  <dl className="run-summary"><div><dt>Device</dt><dd>{device.toUpperCase()}</dd></div><div><dt>Original verdict</dt><dd>{result.verdict}</dd></div><div><dt>Ensemble score</dt><dd>{percent(result.p_fake)}</dd></div><div><dt>Run time</dt><dd>{result.elapsed.toFixed(1)} s</dd></div>{calibration?.artifact_id&&<div><dt>Calibration version</dt><dd>{calibration.artifact_id}</dd></div>}</dl>
  <FileProperties properties={result.file_properties} expanded/>
  <h3>Label mapping</h3>
  {Object.entries(result.labels).map(([name,mapping])=>{
   const metadata=result.model_metadata?.[name] as {revision?:string}|undefined;
   return <div className="label-detail" key={name}><strong>{name}</strong><div><code>{mapping}</code>{metadata?.revision&&<p className="footnote">Revision <code>{metadata.revision}</code></p>}</div></div>;
  })}
  {calibration&&<><h3 className="mt">Ensemble calibration</h3><p className="footnote">{calibration.dataset} · {calibration.status}</p>{calibration.limitations?.map(reason=><p className="footnote" key={reason}>{reason}</p>)}</>}
  <details><summary>Configuration and provenance</summary><pre>{JSON.stringify({
   evidence:result.evidence,performance:result.performance,detector_results:result.detector_results,
   options:result.options,models:result.model_metadata,calibration,input_scope:result.input_scope,
   local_edits:result.local_edits?{...result.local_edits,original:undefined,anomaly_map:undefined,reliability_map:undefined,detectors:result.local_edits.detectors?.map(m=>({name:m.name,score:m.score,coefficient:m.coefficient,analyzed_size:m.analyzed_size}))}:undefined,
   review_policy:result.review_policy_version,
  },null,2)}</pre></details>
  {result.errors.map((error,index)=><p className="notice-text" key={index}>{error.model}: {error.error}<br/>Replacement models: {error.replacements.join(', ')}</p>)}
 </dialog>;
}

export function ResultsPanel(p:Props) {
 const [viewerShare,setViewerShare]=useState(60);
 const result=p.job?.result;
 if(!result) {
  const running=p.job && ['running','queued'].includes(p.job.status);
  return <section className="case-file">
   <div className="section-label"><h2>Case file</h2></div>
   <div className="empty-result">
    <h3>{running?'Analysis in progress.':p.job?.status==='failed'?'Analysis failed.':p.job?.status==='cancelled'?'Analysis cancelled.':'Awaiting a specimen.'}</h3>
    {running?<><p>{p.job!.events.at(-1)?.message||'Waiting for processing'}</p><progress aria-label="Analysis progress" max="1" value={p.job!.progress}/><button className="quiet" onClick={p.cancel}>Cancel run</button></>:<p>{p.job?.error||'Scores and evidence appear here after analysis.'}</p>}
   </div>
  </section>;
 }
 const isVideo=result.media_type==='video';
 const chooseRegion=(index:number)=>{
  p.setFace(index);
  p.resetOverlay();
 };
 const oldProfile=p.currentEditProfile&&result.media_type==='image'&&result.local_edits?.profile_id!==p.currentEditProfile;
 return <div className="case-spread" style={{'--viewer-share':viewerShare+'fr','--finding-share':(100-viewerShare)+'fr'} as CSSProperties} data-testid="analysis-result">
  <div className="specimen-column">
   <SpecimenStage key={p.job?.id} result={result} originalUrl={p.originalUrl} face={p.face} tab={p.tab} overlay={p.overlay} onFrame={chooseRegion}/>
   <details className="specimen-brief">
    <summary>Specimen details and tools</summary>
    <label className="viewer-width">Viewer width <input type="range" min="45" max="68" value={viewerShare} onChange={event=>setViewerShare(+event.target.value)}/></label>
   {result.file_properties&&<dl className="run-summary"><div><dt>Format</dt><dd>{result.file_properties.format}</dd></div><div><dt>Dimensions</dt><dd>{result.file_properties.width} × {result.file_properties.height}</dd></div><div><dt>File size</dt><dd>{(result.file_properties.size_bytes/1048576).toFixed(2)} MiB</dd></div><div><dt>pHash</dt><dd>{result.file_properties.phash??'Unavailable'}</dd></div></dl>}
   <h3>Tools</h3><div className="tool-links"><button className="secondary" onClick={()=>p.setTab('Explanation')}>Model explanation</button><a className="secondary" href={'/api/jobs/'+p.job?.id+'/pdf'} download>Download PDF</a></div>
   <details><summary>External lookup</summary><p className="footnote">These links open external services. JANE AI sends no image. Use a service's upload control only if you choose to share the file.</p><div className="tool-links"><a href="https://tineye.com/" rel="noreferrer" target="_blank">TinEye</a><a href="https://search.google/ways-to-search/lens/" rel="noreferrer" target="_blank">Google Lens</a></div></details>
   </details>
  </div>
  <section className="case-file">
   <InspectorSummary job={p.job}/><div className="section-label"><h2>Analysis findings</h2><button className="quiet" onClick={()=>p.exportReport()}>Export JSON</button></div>
   <nav className="tabs" aria-label="Case views">
    {['Overview','Explanation',...(isVideo?['Timeline']:[]),'Details'].map(tab=><button key={tab} aria-pressed={p.tab===tab} className={p.tab===tab?'active':''} onClick={()=>p.setTab(tab)}>{tab}</button>)}
   </nav>
   {p.tab==='Explanation'?<ExplanationControls p={p} result={result}/>:p.tab==='Timeline'&&isVideo?
     <div className="panel-body"><h3>Video timeline</h3><p className="footnote">{result.aggregation_note}</p><p>Choose a sampled frame on the specimen stage.</p></div>:
     <div className="case-findings">
      {p.job?.phase==='partially_completed'&&<p className="notice-text">Partial analysis. Check the failed detector records in Details.</p>}
      <CaseSummary result={result}/>
      {oldProfile&&<p className="notice-text" role="status">This result used an earlier local editing model. Upload the original again to run the updated models.</p>}
      {!!result.review_reasons?.length&&<div className="review-box"><strong>Manual review required</strong><ul>{result.review_reasons.map(reason=><li key={reason}>{reason}</li>)}</ul></div>}
      <ModelScores result={result}/>
      <details><summary>Metadata</summary>
       <FileProperties properties={result.file_properties}/>
       <ContentCredentials credentials={result.file_properties?.credentials}/>
       <ProvenanceTimeline evidence={result.forensic_evidence}/>
       {result.file_properties?.source_attribution&&<div className="notice-text"><strong>Generator attribution</strong><p>{result.file_properties.source_attribution.family&&<>Possible match: {result.file_properties.source_attribution.family}. </>}{result.file_properties.source_attribution.message}</p></div>}
      </details>
      <ForensicEvidence result={result}/>
      <details><summary>Local editing models and maps</summary><LocalEditEvidence evidence={result.local_edits}/></details>
      {!!result.faces.length&&<details><summary>Analyzed regions</summary><div className="region-grid">{result.faces.map((item,index)=><button className="region" key={index} onClick={()=>{chooseRegion(index);p.setTab('Explanation');}}><img src={item.image} alt={`Analyzed region ${index+1}`}/><div><span>{item.full_image?'Full image':'Face region'} · </span><strong>{percent(item.p_fake)}</strong></div><small>{isVideo?`${item.timestamp.toFixed(2)} s · `:''}{item.verdict}</small></button>)}</div></details>}
      {result.warnings?.map(warning=><p className="notice-text" key={warning}>{warning}</p>)}
     </div>}
   <CaseDetails open={p.tab==='Details'} result={result} device={p.device} close={()=>p.setTab('Overview')} exportReport={p.exportReport}/>
  </section>
 </div>;
}

