'use client';

import { useEffect, useState } from 'react';
import { api, download, type Model, type Settings } from '@/lib/api';

export type CaseAnnotation = {kind:string;payload:{event_id?:string;evidence_id?:string;run_id?:string;box?:number[];text?:string;review?:string;revision_of?:string}};
export type CaseMetadata = {
 title:string; description:string; investigator:string; status:string; priority:string; tags:string[];
};
type Evidence = { id:string; filename:string; sha256:string; duplicate:boolean; display_size:[number,number];
 last_integrity_check?:{state:string;checked_at:number|null};
 runs:{id:string;created:number}[]; properties?:Record<string,unknown> };
type Analysis = { id:string; phase:string; options:Settings; result?:{assessment?:unknown;detector_results?:unknown};
 artifacts:{id:string;type:string;field:string;mime:string}[] };
type Batch = { id:string; finished:boolean; counts:Record<string,number>;
 items:{evidence_id:string;status:string;run_id:string|null;error:string|null}[] };
type Check = { audit_chain:string; assets:{id:string;state:string;type:string}[] };
type Match = { id:string;case_id:string;filename:string;relationship:string;distances:{phash:number;dhash:number} };
type Comparison = {reference:string;candidate:string;difference?:string;ssim?:number;alignment:{status:string;reason?:string}};

function send<T>(path:string, body:unknown, method='POST') {
 return api<T>(path,{method,headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
}

export function CaseVault({caseId, metadata, settings, models, annotations, onChanged, onDeleted}:{
 caseId:string;metadata?:CaseMetadata;settings:Settings;models:Model[];annotations:CaseAnnotation[];onChanged:()=>void;onDeleted:()=>void;
}) {
 const path='/cases/'+caseId;
 const [edit,setEdit]=useState(metadata),[evidence,setEvidence]=useState<Evidence[]>([]);
 const [picked,setPicked]=useState(''),[reference,setReference]=useState(''),[run,setRun]=useState<Analysis>();
 const [previous,setPrevious]=useState<Analysis>(),[integrity,setIntegrity]=useState<Check>();
 const [matches,setMatches]=useState<Match[]>([]),[threshold,setThreshold]=useState(8),[cross,setCross]=useState(false);
 const [comparison,setComparison]=useState<Comparison>(),[note,setNote]=useState(''),[box,setBox]=useState('');
 const [selected,setSelected]=useState<string[]>([]),[batches,setBatches]=useState<Batch[]>([]);
 const [files,setFiles]=useState<File[]>([]),[mode,setMode]=useState<Settings['scan_mode']>(settings.scan_mode??'deep');
 const [selectedModels,setSelectedModels]=useState(settings.models);
 const [error,setError]=useState(''),[busy,setBusy]=useState(false);
 const [zoom,setZoom]=useState(100),[revision,setRevision]=useState<string>(),[review,setReview]=useState('unreviewed');
 const selectedEvidence=evidence.find(item=>item.id===picked);
 const superseded=new Set(annotations.map(event=>event.payload.revision_of).filter(Boolean));
 const savedAnnotations=annotations.filter(event=>event.payload.evidence_id===picked&&!superseded.has(event.payload.event_id));
 const quickModels=models.filter(item=>item.available&&['bfree','dda'].includes(item.architecture));
 const archived=metadata?.status==='archived';
 const batchActive=batches.some(item=>!item.finished);

 async function refresh() {
  const [saved,recent]=await Promise.all([api<Evidence[]>(path+'/evidence'),api<Batch[]>(path+'/batches')]);
  setEvidence(saved);setBatches(recent);
 }
 useEffect(()=>{
  let live=true;
  void Promise.all([api<Evidence[]>(path+'/evidence'),api<Batch[]>(path+'/batches')]).then(([saved,recent])=>{
   if(live){setEvidence(saved);setBatches(recent);}
  }).catch(exc=>{if(live)setError(String(exc));});
  return ()=>{live=false;};
 },[path]);
 useEffect(()=>{
  if(!batchActive)return;
  const timer=setInterval(()=>void refresh().catch(exc=>setError(String(exc))),2000);
  return ()=>clearInterval(timer);
 },[batchActive,path]);

 async function act(action:()=>Promise<void>){
  setBusy(true);setError('');
  try{await action();}catch(exc){setError(exc instanceof Error?exc.message:String(exc));}
  finally{setBusy(false);}
 }
 async function loadAnalysis(id:string, older=false) {
  if(!id){if(older)setPrevious(undefined);else setRun(undefined);return;}
  const value=await api<Analysis>(path+'/evidence/'+picked+'/runs/'+id);
  if(older)setPrevious(value);else setRun(value);
 }
 return <section className="tool-surface" aria-label="Evidence vault">
   {error&&<p role="alert" className="notice">{error}</p>}
   {edit&&<details><summary>Investigation metadata</summary>
    <form className="tool-controls" onSubmit={event=>{event.preventDefault();void act(async()=>{await send(path,edit,'PATCH');onChanged();});}}>
     <label>Title<input required maxLength={160} value={edit.title} onChange={e=>setEdit({...edit,title:e.target.value})}/></label>
     <label>Description<textarea maxLength={4000} value={edit.description} onChange={e=>setEdit({...edit,description:e.target.value})}/></label>
     <label>Local investigator<input maxLength={160} value={edit.investigator} onChange={e=>setEdit({...edit,investigator:e.target.value})}/></label>
     <label>Workflow status<select value={edit.status} onChange={e=>setEdit({...edit,status:e.target.value})}>
      {['open','under_review','completed','archived'].map(value=><option key={value} value={value}>{value.replaceAll('_',' ')}</option>)}
     </select></label>
     <label>Priority<select value={edit.priority} onChange={e=>setEdit({...edit,priority:e.target.value})}>
      {['low','normal','high','urgent'].map(value=><option key={value}>{value}</option>)}
     </select></label>
     <label>Tags, comma separated<input defaultValue={edit.tags.join(', ')} onChange={e=>setEdit({...edit,tags:e.target.value.split(',').map(tag=>tag.trim()).filter(Boolean)})}/></label>
     <button className="secondary" disabled={busy}>Save investigation metadata</button>
    </form>
    <button className="secondary" disabled={busy||batchActive} onClick={()=>{
     if(window.confirm('Delete this investigation and its evidence associations?'))void act(async()=>{
      await api(path+'?confirm='+caseId,{method:'DELETE'});onDeleted();
     });
    }}>Delete investigation</button>
   </details>}
   <h3>Saved evidence</h3>
   <div className="tool-controls">
    <label>Original files<input type="file" multiple accept=".png,.jpg,.jpeg,.webp,.bmp" disabled={archived||busy}
     onChange={e=>{setFiles(Array.from(e.target.files??[]));e.target.value='';}}/></label>
    <button className="secondary" disabled={busy||archived||!files.length} onClick={()=>void act(async()=>{
     const form=new FormData();for(const file of files)form.append('files',file);
     await api(path+'/evidence',{method:'POST',body:form});setFiles([]);await refresh();onChanged();
    })}>Save {files.length||''} original files</button>
    <button className="secondary" disabled={busy} onClick={()=>void act(async()=>{setIntegrity(await send(path+'/verify',{}));await refresh();onChanged();})}>Verify investigation</button>
    <a className="secondary" href={'/api'+path+'/export'} download>Export portable package</a>
   </div>
   {integrity&&<details open><summary>Integrity results · {integrity.audit_chain}</summary><ul>
    {integrity.assets.map(item=><li key={item.id}>{item.type} {item.id} · {item.state.replaceAll('_',' ')}</li>)}</ul></details>}
   {!!evidence.length&&<label>Saved image<select value={picked} onChange={e=>{
    setPicked(e.target.value);setRun(undefined);setPrevious(undefined);setMatches([]);setComparison(undefined);setIntegrity(undefined);
   }}><option value="">Select retained evidence</option>{evidence.map(item=><option key={item.id} value={item.id}>{item.filename} · {item.id.slice(0,8)}</option>)}</select></label>}
   {selectedEvidence&&<>
    <p className="mono break-hash">SHA-256 {selectedEvidence.sha256}</p>
    <p>Last integrity check ? {selectedEvidence.last_integrity_check?.state.replaceAll('_',' ')??'Unavailable'}</p>
    <label>Evidence zoom<input type="range" min={100} max={400} step={25} value={zoom} onChange={e=>setZoom(+e.target.value)}/>{zoom}%</label>
    <div className="specimen-viewport" tabIndex={0} aria-label="Saved evidence viewport">
    <div className="region-overlay" style={{width:zoom+'%',maxWidth:zoom*4}}>
     <img src={'/api'+path+'/evidence/'+picked+'/original'} alt="Retained evidence" style={{width:'100%',height:'auto',display:'block'}}/>
     {savedAnnotations.map(event=>event.payload.box&&<span key={event.payload.event_id} className="change-box"
      aria-label={event.payload.text} style={annotationStyle(event.payload.box.join(','),selectedEvidence.display_size)}/>)}
     {boxPattern.test(box)&&annotationStyle(box,selectedEvidence.display_size)&&
      <span className="change-box" aria-label="Draft investigator annotation" style={annotationStyle(box,selectedEvidence.display_size)}/>}
    </div>
    </div>
    {selectedEvidence.properties&&<details><summary>Evidence properties</summary><pre>{JSON.stringify(selectedEvidence.properties,null,2)}</pre></details>}
    <div className="tool-controls">
     <button className="secondary" disabled={busy} onClick={()=>void act(async()=>{setIntegrity(await send(path+'/verify',{evidence_id:picked}));await refresh();onChanged();})}>Verify selected evidence</button>
     <button className="secondary" disabled={busy||archived||batchActive} onClick={()=>{
      if(window.confirm('Remove this evidence association and its saved runs?'))void act(async()=>{
       await api(path+'/evidence/'+picked+'?confirm='+picked,{method:'DELETE'});setPicked('');await refresh();onChanged();
      });
     }}>Remove evidence</button>
    </div>
    {!!selectedEvidence.runs.length&&<details><summary>Analysis history</summary>
     <div className="tool-controls">{[false,true].map(older=><label key={String(older)}>{older?'Compare run':'Saved run'}
      <select disabled={busy} onChange={e=>void act(()=>loadAnalysis(e.target.value,older))}><option value="">Select a run</option>
       {selectedEvidence.runs.map(item=><option key={item.id} value={item.id}>{new Date(item.created*1000).toISOString()} · {item.id.slice(0,8)}</option>)}
      </select>
     </label>)}</div>
     {run&&<><p>{run.phase}</p><pre>{JSON.stringify({settings:run.options,assessment:run.result?.assessment,detectors:run.result?.detector_results},null,2)}</pre>
      <ul>{run.artifacts.map(item=><li key={item.id}><a href={'/api'+path+'/artifacts/'+item.id} download>{item.field}</a>
       <button className="secondary" disabled={busy} onClick={()=>void act(async()=>setIntegrity(await send(path+'/verify',{artifact_id:item.id})))}>Verify artifact</button></li>)}</ul></>}
     {run&&previous&&<><h4>Recorded settings differences</h4><pre>{JSON.stringify(Object.keys(run.options??{}).flatMap(key=>{
      const name=key as keyof Settings;
      return JSON.stringify(run.options[name])===JSON.stringify(previous.options?.[name])?[]:
       [{setting:key,first:run.options[name],second:previous.options?.[name]}];
     }),null,2)}</pre><pre>{JSON.stringify({comparedAssessment:previous.result?.assessment,comparedDetectors:previous.result?.detector_results},null,2)}</pre></>}
    </details>}
    <details><summary>Annotate retained evidence</summary>
     {savedAnnotations.map(event=><p key={event.payload.event_id}>{event.payload.text} ? {event.payload.review}
      {!event.payload.run_id&&<button className="secondary" disabled={archived||!!run} onClick={()=>{
       setRevision(event.payload.event_id);setNote(event.payload.text??'');setBox(event.payload.box?.join(',')??'');setReview(event.payload.review??'unreviewed');
      }}>Revise</button>}</p>)}
     <label>Review status<select value={review} onChange={e=>setReview(e.target.value)}><option>unreviewed</option><option>flagged</option><option>reviewed</option></select></label>
     <label>Investigator note<textarea value={note} maxLength={4000} onChange={e=>setNote(e.target.value)}/></label>
     <label>Oriented region (left, top, right, bottom)<input value={box} onChange={e=>setBox(e.target.value)}/></label>
     <button className="secondary" disabled={busy||archived||!note.trim()||!!box&&!boxPattern.test(box)} onClick={()=>void act(async()=>{
      await send(path+'/annotations',{text:note,evidence_id:picked,run_id:run?.id,revision_of:revision,review,box:box?box.split(',').map(Number):null});
      setNote('');setBox('');setRevision(undefined);onChanged();
     })}>{revision?'Save revision':'Save annotation'}</button>
    </details>
    <details><summary>Find fingerprint matches and compare originals</summary>
     <div className="tool-controls"><label>Hamming threshold<input type="number" value={threshold} min={0} max={64} onChange={e=>setThreshold(+e.target.value)}/></label>
      <label className="checkbox-label"><input type="checkbox" checked={cross} onChange={e=>setCross(e.target.checked)}/>Search across local cases</label>
      <button className="secondary" disabled={busy} onClick={()=>void act(async()=>setMatches(await api(path+'/evidence/'+picked+'/similar?threshold='+threshold+'&cross_case='+cross)))}>Search</button></div>
     <ul>{matches.map(item=><li key={item.id}>{item.filename} · {item.relationship.replaceAll('_',' ')} · pHash {item.distances.phash}, dHash {item.distances.dhash}
      {item.case_id===caseId&&<button className="secondary" onClick={()=>setReference(item.id)}>Select match</button>}</li>)}</ul>
     <p className="footnote">Visual fingerprint proximity suggests similarity. Source attribution needs independent evidence.</p>
     <label>Comparison evidence<select value={reference} onChange={e=>setReference(e.target.value)}><option value="">Select comparison</option>
      {evidence.filter(item=>item.id!==picked).map(item=><option key={item.id} value={item.id}>{item.filename}</option>)}</select></label>
     <button className="secondary" disabled={busy||!reference||reference===picked} onClick={()=>void act(async()=>setComparison(await send(path+'/compare',{reference:picked,candidate:reference})))}>Compare original files</button>
     <button className="secondary" disabled={busy||archived||!reference||reference===picked} onClick={()=>void act(async()=>{
      await send(path+'/relationships',{reference:picked,candidate:reference,type:'reference'});onChanged();
     })}>Record investigator-declared reference</button>
     {comparison&&<><p>{comparison.alignment.status} · SSIM {comparison.ssim?.toFixed(3)??'unavailable'} · {comparison.alignment.reason}</p>
      <div className="image-pair"><img src={comparison.reference} alt="Reference"/><img src={comparison.difference??comparison.candidate} alt="Comparison output"/></div></>}
    </details>
   </>}
   <details><summary>Batch analysis</summary>
    {evidence.map(item=><label className="checkbox-label" key={item.id}><input type="checkbox" checked={selected.includes(item.id)}
     onChange={e=>setSelected(ids=>e.target.checked?[...ids,item.id]:ids.filter(id=>id!==item.id))}/>{item.filename}</label>)}
    <label>Analysis mode<select value={mode} onChange={e=>setMode(e.target.value as Settings['scan_mode'])}>
     <option value="quick">Quick Scan</option><option value="deep">Deep Scan</option><option value="forensic">Forensic Investigation</option>
    </select></label>
    {mode==='forensic'&&<label>Optional reference image<select value={reference} onChange={e=>setReference(e.target.value)}>
     <option value="">No reference</option>{evidence.map(item=><option key={item.id} value={item.id}>{item.filename}</option>)}
    </select></label>}
    {mode==='quick'?<p>Quick Scan uses {quickModels.map(item=>item.name).join(' and ')||'the unavailable B-Free and DDA pair'}.</p>:models.filter(item=>item.available).map(({name:model})=><label className="checkbox-label" key={model}><input type="checkbox" checked={selectedModels.includes(model)}
     onChange={e=>setSelectedModels(items=>e.target.checked?[...items,model]:items.filter(item=>item!==model))}/>{model}</label>)}
    <button className="primary" disabled={busy||archived||batchActive||!selected.length||(mode==='quick'?quickModels.length!==2:!selectedModels.length)} onClick={()=>void act(async()=>{
     const options={...settings,models:mode==='quick'?quickModels.map(item=>item.name):selectedModels,scan_mode:mode,
      ...(mode==='quick'?{fusion:'combined_vote',native_tiles:false}:{}),
      ...(mode==='forensic'?{native_tiles:settings.native_tiles??true}:{})};
     await send(path+'/batches',{evidence_ids:selected,options,reference_evidence_id:mode==='forensic'?reference||null:null});await refresh();onChanged();
    })}>Submit batch</button>
    {batches.map(batch=><details key={batch.id} open={!batch.finished}><summary>{batch.finished?'Finished':'In progress'} · {batch.id.slice(0,8)}</summary>
     <p>{Object.entries(batch.counts).map(([state,count])=>state.replaceAll('_',' ')+' '+count).join(' · ')}</p>
     <ul>{batch.items.map(item=><li key={item.evidence_id}>{evidence.find(file=>file.id===item.evidence_id)?.filename??item.evidence_id} · {item.status} {item.error}</li>)}</ul>
     <button className="secondary" disabled={busy||batch.finished} onClick={()=>void act(async()=>{await send(path+'/batches/'+batch.id+'/cancel',{});await refresh();onChanged();})}>Cancel remaining work</button>
     <button className="secondary" disabled={busy||archived||batchActive||!batch.finished||!batch.counts.failed}
      onClick={()=>void act(async()=>{await send(path+'/batches/'+batch.id+'/retry',{});await refresh();onChanged();})}>Retry failed items</button>
     <button className="secondary" onClick={()=>download('JANE AI batch '+batch.id+'.json',JSON.stringify(batch,null,2))}>Export batch summary</button>
    </details>)}
   </details>
  </section>;
}

const boxPattern=/^\d+,\s*\d+,\s*\d+,\s*\d+$/;
function annotationStyle(value:string,[width,height]:[number,number]){
 const [left,top,right,bottom]=value.split(',').map(Number);
 if(left>=right||top>=bottom||right>width||bottom>height)return undefined;
 return {left:left/width*100+'%',top:top/height*100+'%',width:(right-left)/width*100+'%',height:(bottom-top)/height*100+'%'};
}
