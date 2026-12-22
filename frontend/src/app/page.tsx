'use client';
import { useCallback, useEffect, useRef, useState } from 'react';
import { AnimatePresence, motion, MotionConfig } from 'motion/react';
import { Upload, ScanLine, SlidersHorizontal, ImagePlus, Cpu, FileImage, Search, Trash2, X } from 'lucide-react';
import { DetectorScorecard } from '@/components/detector-scorecard';
import { BenchmarkView, CasesView, CheckpointManager, ComparisonView, InspectorView, ReportsView } from '@/components/investigation-tools';
import { ResultsPanel } from '@/components/results-panel';
import { RunningSpecimen } from '@/components/specimen-stage';
import { api, ApiError, defaults, download, reportCsv, explanationModels, type Job, type Model, type Settings } from '@/lib/api';

import { WorkstationShell, useAppearance, AppearanceSelector } from '@/components/workstation-shell';
import { InspectorSummary, EvidenceDesk } from '@/components/evidence-desk';
import { SessionRuns, RecentCases } from '@/components/session-runs';

const navigation = [
  ['Overview','Overview'], ['Workspace','Image Analysis'],
  ['Comparison','Image Comparison'], ['Inspector','Forensic Inspector'],
  ['Cases','Investigation Cases'], ['Batch','Batch Analysis'], ['History','Analysis History'],
  ['Models','Model Manager'], ['Benchmarks','Research'],
  ['Reports','Reports'], ['Settings','Settings'],
] as const;
type LocalModel={name:string;feature:string;available:boolean;source:string;coefficient:number|null;selected:boolean;description:string};
const pct=(n:number)=>`${(n*100).toFixed(1)}%`;
const active=(j:Job)=>['queued','running'].includes(j.status);
import { SessionGate, AccountPanel } from '@/components/session-gate';

export default function Page(){
  return <SessionGate><Workspace/></SessionGate>;
}

function Workspace(){
  const [models,setModels]=useState<Model[]>([]),[settings,setSettings]=useState<Settings>(defaults),[jobs,setJobs]=useState<Job[]>([]);
  const [selected,setSelected]=useState<string|null>(null),[files,setFiles]=useState<File[]>([]),[view,setView]=useState('Workspace'),[tab,setTab]=useState('Overview');
  const [online,setOnline]=useState(false),[device,setDevice]=useState('Connecting'),[stacking,setStacking]=useState(false),[calibrated,setCalibrated]=useState(false),[drag,setDrag]=useState(false),[sending,setSending]=useState(false);
  const [error,setError]=useState(''),[query,setQuery]=useState('');
  const [modal,setModal]=useState<'commands'|'settings'|null>(null);
  const commandDialog=useRef<HTMLDivElement>(null),settingsDialog=useRef<HTMLElement>(null);
  const modalOpener=useRef<HTMLElement|null>(null);
  const hasModal=modal!==null;
  const openModal=(kind:'commands'|'settings')=>{
    if(!hasModal)modalOpener.current=document.activeElement instanceof HTMLElement?document.activeElement:null;
    if(kind==='commands')setQuery('');
    setModal(kind);
  };
  const closeModal=()=>setModal(null);
  const [autoAnalyze,setAutoAnalyze]=useState(true);
  const {theme,mode:appearanceMode,change:changeTheme}=useAppearance();
  const toggleTheme=()=>changeTheme(appearanceMode==='dark'?'light':'dark');
  const [combined,setCombined]=useState(false);
  const [retention,setRetention]=useState(30);
  const [runtime,setRuntime]=useState<{gpu_name?:string;gpu_vram_gb?:number;versions?:Record<string,string>}>({});
  const originalFiles=useRef(new Map<string,File>());
  const [originalUrl,setOriginalUrl]=useState<string>();
  const [localModels,setLocalModels]=useState<LocalModel[]>([]);
  const [localProfile,setLocalProfile]=useState<string|null>(null);
  const [localModelError,setLocalModelError]=useState<string|null>(null);
  const attemptedUploads=useRef(new WeakSet<File>()),submitting=useRef(false);
  const [face,setFace]=useState(0),[explainModel,setExplainModel]=useState(''),[method,setMethod]=useState('gradcam'),[opacity,setOpacity]=useState(.45),[overlay,setOverlay]=useState<{overlay:string; method:string; target:string}|null>(null),[explaining,setExplaining]=useState(false);
  const initialized=useRef(false),fileInput=useRef<HTMLInputElement>(null);
  const [preview,setPreview]=useState<string|null>(null);
  const [activeMedia,setActiveMedia]=useState<{id:string;file:File}|null>(null);
  const job=jobs.find(j=>j.id===selected), result=job?.result, running=jobs.some(active);
  const currentRun=job&&active(job)?job:undefined;
  const previewFile=currentRun&&activeMedia?.id===currentRun.id?activeMedia.file:files[0];
  const originalFile=job&&originalFiles.current.get(job.id);
  useEffect(()=>{const u=originalFile&&!/\.(mp4|mov|avi|mkv|webm)$/i.test(originalFile.name)?URL.createObjectURL(originalFile):undefined;setOriginalUrl(u);return()=>{if(u)URL.revokeObjectURL(u);};},[originalFile]);
  const runSettings=job?.result?.options||job?.options||settings;
  const explanationContext=useRef('');
  explanationContext.current=JSON.stringify([selected,face,explainModel,method,opacity]);
  const connect=useCallback(async()=>{try{const [health,registry]=await Promise.all([api<{device:string;retention_minutes?:number;gpu_name?:string;gpu_vram_gb?:number;versions?:Record<string,string>}>('/health'),api<{models:Model[]; local_edits?:{models:LocalModel[];error:string|null;profile_id:string|null}; stacking:boolean; calibration?:{status:string}; combined?:{status:string}; defaults:Partial<Settings>}>('/models')]);setOnline(true);setDevice(health.device);setRetention(health.retention_minutes??30);setRuntime(health);setModels(registry.models);setLocalModels(registry.local_edits?.models||[]);setLocalModelError(registry.local_edits?.error||null);setLocalProfile(registry.local_edits?.profile_id||null);setStacking(registry.stacking);setCalibrated(!!registry.calibration);setCombined(!!registry.combined);if(!initialized.current){setSettings(s=>({...s,...registry.defaults,models:registry.models.filter(m=>m.enabled&&m.available).map(m=>m.name)}));initialized.current=true;}}catch{setOnline(false);setDevice('Offline');}},[]);
  useEffect(()=>{void connect();const t=setInterval(connect,15000);return()=>clearInterval(t);},[connect]);
  useEffect(()=>{const timer=setInterval(()=>setJobs(prev=>prev.filter(j=>Date.now()/1000-j.created<retention*60)),30000);return()=>clearInterval(timer);},[retention]);
  useEffect(()=>{for(const id of originalFiles.current.keys())if(!jobs.some(item=>item.id===id))originalFiles.current.delete(id);},[jobs]);
  const pendingIds=jobs.filter(active).map(j=>j.id).join(',');
  useEffect(()=>{
    if(!pendingIds)return;
    let disposed=false;
    const poll=async()=>{
      await Promise.all(pendingIds.split(',').map(async id=>{
        try{
          const updated=await api<Job>(`/jobs/${id}`,{signal:AbortSignal.timeout(15000)});
          if(!disposed)setJobs(prev=>prev.map(p=>p.id===id?updated:p));
        }catch(e){
          if(disposed)return;
          const message=e instanceof ApiError&&e.status===404?'This investigation was cleared or the backend restarted. Upload the image again.':`Unable to receive results: ${(e as Error).message}. Retrying…`;
          setError(message);
          if(e instanceof ApiError&&e.status===404)setJobs(prev=>prev.map(p=>p.id===id?{...p,status:'failed',error:message}:p));
        }
      }));
      if(!disposed)timer=setTimeout(poll,1200);
    };
    let timer:ReturnType<typeof setTimeout>;
    void poll();
    return()=>{disposed=true;clearTimeout(timer);};
  },[pendingIds]);
  useEffect(()=>{setFace(0);setOverlay(null);setExplainModel(result?explanationModels(result,0)[0]||'':'');},[selected,result?.filename]);
  useEffect(()=>{if(result&&!explanationModels(result,face).includes(explainModel)){setExplainModel(explanationModels(result,face)[0]||'');setOverlay(null);}},[face,result,explainModel]);
  useEffect(()=>{
    const listener=(event:KeyboardEvent)=>{
      if((event.metaKey||event.ctrlKey)&&event.key.toLowerCase()==='k'){
        event.preventDefault();
        if(modal==='commands')closeModal();else openModal('commands');
      }
      if(event.key==='Escape'&&modal)closeModal();
    };
    window.addEventListener('keydown',listener);
    return()=>window.removeEventListener('keydown',listener);
  },[modal]);
  useEffect(()=>{
    if(!hasModal)return;
    const overflow=document.body.style.overflow;
    document.body.style.overflow='hidden';
    return()=>{
      document.body.style.overflow=overflow;
      if(modalOpener.current?.isConnected)modalOpener.current.focus();
    };
  },[hasModal]);
  useEffect(()=>{
    const dialog=modal==='commands'?commandDialog.current:modal==='settings'?settingsDialog.current:null;
    if(!dialog)return;
    const focusable=()=>Array.from(dialog.querySelectorAll<HTMLElement>(
      'button:not(:disabled), input:not(:disabled):not([type="hidden"]), select:not(:disabled), [tabindex="0"]'
    ));
    focusable()[0]?.focus();
    const trap=(event:KeyboardEvent)=>{
      if(event.key!=='Tab')return;
      const items=focusable();
      const edge=event.shiftKey?items[0]:items.at(-1);
      if(document.activeElement!==edge&&dialog.contains(document.activeElement))return;
      event.preventDefault();
      (event.shiftKey?items.at(-1):items[0])?.focus();
    };
    document.addEventListener('keydown',trap);
    return()=>document.removeEventListener('keydown',trap);
  },[modal]);
  useEffect(()=>{const url=previewFile?URL.createObjectURL(previewFile):null;setPreview(url);return()=>{if(url)URL.revokeObjectURL(url);};},[previewFile]);
  useEffect(()=>{
    if(activeMedia&&!jobs.some(item=>item.id===activeMedia.id&&active(item)))setActiveMedia(null);
  },[activeMedia,jobs]);
  const addFiles=(incoming:File[])=>{setError('');const valid=incoming.filter(f=>/\.(png|jpe?g|webp|bmp|mp4|mov|avi|mkv|webm)$/i.test(f.name)&&f.size<=100*1024*1024);if(valid.length!==incoming.length)setError('Some files were skipped. Use supported images or videos under 100 MB.');if(files.length+valid.length>4)setError("Four files per queue. Additional files were skipped.");setFiles(prev=>[...prev,...valid].slice(0,4));if(valid.length){setSelected(null);setTab('Overview');}setView(v=>v==='Batch'?'Batch':'Workspace');};
  const analyze=async(batch:File[]=files)=>{
    if(submitting.current||!batch.length)return;
    submitting.current=true;setSending(true);setError('');setTab('Overview');setView(v=>v==='Batch'?'Batch':'Workspace');
    try{
      if(!settings.models.length)throw new Error('Select at least one model in Pipeline settings.');
      for(const [index,file] of batch.entries()){
        const body=new FormData();body.append('file',file);body.append('options',JSON.stringify(settings));
        const next=await api<Job>('/jobs',{method:'POST',body,signal:AbortSignal.timeout(120000)});
        originalFiles.current.set(next.id,file);
        setJobs(prev=>[next,...prev]);if(index===0){setSelected(next.id);setActiveMedia({id:next.id,file});}
        setFiles(prev=>prev.filter(item=>item!==file));
      }
    }catch(e){setError((e as Error).message);}finally{submitting.current=false;setSending(false);}
  };
  useEffect(()=>{
    if(!autoAnalyze||!online||sending||running||!settings.models.length)return;
    const batch=files.filter(file=>!attemptedUploads.current.has(file));
    if(!batch.length)return;
    batch.forEach(file=>attemptedUploads.current.add(file));
    void analyze(batch);
  },[files,online,sending,running,autoAnalyze,settings.models.length]);
  const clear=async(id:string)=>{try{await api(`/jobs/${id}`,{method:'DELETE'});setJobs(prev=>prev.filter(j=>j.id!==id));if(selected===id)setSelected(null);}catch(e){setError((e as Error).message);}};
  const explain=async()=>{if(!job)return;const context=explanationContext.current;setExplaining(true);setOverlay(null);setError('');try{const response=await api<{overlay:string;method:string;target:string}>(`/jobs/${job.id}/explain`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({model:explainModel,face,method,opacity})});if(context===explanationContext.current)setOverlay(response);}catch(e){setError((e as Error).message);}finally{setExplaining(false);}};
  const exportReport=(csv=false)=>{if(!result)return;const {faces,...report}=result;const clean={product:'JANE AI',investigation_id:job?.id,processing_events:job?.events,preview:result.local_edits?.original??faces.find(face=>face.full_image)?.image,...report,exported_at:new Date().toISOString(),faces:faces.map(({image,...region})=>region)};download(`JANE AI - ${result.filename}-report.${csv?'csv':'json'}`,csv?reportCsv(result):JSON.stringify(clean,null,2),csv?'text/csv':'application/json');};
  const chooseMode=(mode:NonNullable<Settings['scan_mode']>)=>{
    setSettings(previous=>{
      const names=models.filter(item=>item.enabled&&item.available).map(item=>item.name);
      if(mode==='quick') return {...previous,scan_mode:mode,fusion:'combined_vote',native_tiles:false,mvssnet:false,models:models.filter(item=>item.available&&['bfree','dda'].includes(item.architecture)).map(item=>item.name)};
      return {...previous,scan_mode:mode,fusion:combined?'combined_vote':previous.fusion,native_tiles:mode==='forensic',models:names.length?names:previous.models};
    });
  };
  const navigate=(target:string)=>{if(target==='Settings')openModal('settings');else setView(target);};
  const section=navigation.find(([key])=>key===view)?.[1]??'Methods';
  useEffect(()=>{document.title=(modal==='settings'?'Settings':section)+' | JANE AI';},[section,modal]);
  const commands=[...navigation.map(([key,label])=>({label,detail:'Workspace',action:()=>navigate(key)})),{label:'New analysis',detail:'Upload images or video',action:()=>fileInput.current?.click()},{label:'Inspect models',detail:'Models and label mappings',action:()=>setView('Models')},{label:'Analysis settings',detail:'Fusion, thresholds, sampling',action:()=>openModal('settings')},{label:'Export JSON report',detail:'Current investigation',action:()=>exportReport()},{label:'View history',detail:'Session results',action:()=>setView('History')}].filter(c=>c.label.toLowerCase().includes(query.toLowerCase()));
  return <MotionConfig reducedMotion="user"><div className="app-shell">
    <div className="main-shell" inert={hasModal}>
    <WorkstationShell view={view} title={section} online={online} device={device} theme={appearanceMode} onTheme={toggleTheme} go={navigate} commands={()=>openModal('commands')}/>
    <main id="work-area"><div className="station-heading"><div><h1>{section}</h1>{view==='Workspace'&&<p>Inspect image origin, local edits and provenance.</p>}</div>
    {view==='Workspace'&&<button className="secondary" onClick={()=>openModal('settings')}><SlidersHorizontal size={15}/>Pipeline settings</button>}</div>
    <input ref={fileInput} type="file" multiple accept=".png,.jpg,.jpeg,.webp,.bmp,.mp4,.mov,.avi,.mkv,.webm" className="hidden" onChange={event=>{addFiles(Array.from(event.target.files||[]));event.target.value='';}}/>
    {!online&&device!=='Connecting'&&<div className="notice" role="status"><div><strong>Backend unavailable</strong><p>Start the local API on port 8000, then reconnect.</p></div><button className="secondary" onClick={()=>void connect()}>Reconnect</button></div>}
    {error&&<div className="notice" role="alert"><span>{error}</span><button className="icon-button" aria-label="Dismiss error" onClick={()=>setError('')}><X size={17}/></button></div>}
    {view==='Workspace'&&<>
      <div className="analysis-toolbar"><div className="mode-control" aria-label="Scan mode">{(['quick','deep','forensic'] as const).map((mode,i)=><button key={mode} aria-pressed={(settings.scan_mode??'deep')===mode} disabled={mode==='quick'&&(!combined||!models.some(m=>m.architecture==='bfree'&&m.available))} onClick={()=>chooseMode(mode)}>{['Quick Scan','Deep Scan','Forensic Investigation'][i]}</button>)}</div>
      <button className="quiet" onClick={()=>openModal('settings')}><Cpu size={15}/>{settings.models.length} detectors</button>
      <button className="primary" onClick={()=>fileInput.current?.click()}><Upload size={15}/>{job||files.length?'Select new evidence':'Upload evidence'}</button></div>
      <div className={`workspace-content ${result?'':'pending-layout'} ${drag?'dragging':''}`}
       onDragOver={event=>{if(event.dataTransfer.types.includes('Files')){event.preventDefault();setDrag(true);}}}
       onDragLeave={event=>{if(!(event.relatedTarget instanceof Node)||!event.currentTarget.contains(event.relatedTarget))setDrag(false);}}
       onDrop={event=>{event.preventDefault();setDrag(false);addFiles(Array.from(event.dataTransfer.files));}}>
      {currentRun&&<RunningSpecimen job={currentRun} preview={preview} video={!!previewFile&&/\.(mp4|mov|avi|mkv|webm)$/i.test(previewFile.name)}/>}
      {!currentRun&&(!result||files.length>0)&&<section className="upload-panel">
       <div className="section-label"><h2><ScanLine size={16}/> Image viewer</h2><span>Original</span></div>
       <button className="dropzone" onClick={()=>fileInput.current?.click()}>
        <i className="upload-target"><ImagePlus size={35}/></i><strong>{files[0]?.name??'Drop evidence here'}</strong>
        <small>Images and short videos · Up to 100 MiB per file</small><span><Upload size={14}/> Browse files</span>
       </button>
       {files.length>0&&<div className="file-queue">{files.map((file,index)=><div className="queued-file" key={file.name+index}>{index===0&&preview&&file.type.startsWith('image/')?<img src={preview} alt="Upload preview"/>:<FileImage size={16}/>}<div><strong>{file.name}</strong><span>{(file.size/1024/1024).toFixed(2)} MB</span></div><button className="icon-button" aria-label={`Remove ${file.name}`} onClick={()=>setFiles(previous=>previous.filter((_,position)=>position!==index))}><X size={16}/></button></div>)}</div>}
       <div className="upload-footer"><label className="checkbox-label"><input type="checkbox" checked={autoAnalyze} onChange={event=>setAutoAnalyze(event.target.checked)}/>Analyze automatically on upload</label><button className="primary" disabled={!files.length||!online||sending||!settings.models.length} onClick={()=>void analyze()}>{sending?'Uploading…':'Analyze'}</button></div>
      </section>}
      {!result&&!currentRun&&!job?.error&&job?.status!=='cancelled'&&<InspectorSummary job={job}/>}
      {(result||currentRun||job?.error||job?.status==='cancelled')&&<ResultsPanel originalUrl={originalUrl} currentEditProfile={localProfile} job={job} device={device} tab={tab} setTab={setTab} face={face} setFace={setFace} model={explainModel} setModel={setExplainModel} method={method} setMethod={setMethod} opacity={opacity} setOpacity={setOpacity} overlay={overlay} resetOverlay={()=>setOverlay(null)} explaining={explaining} explain={()=>void explain()} exportReport={exportReport} cancel={()=>{if(job)void api<Job>(`/jobs/${job.id}/cancel`,{method:'POST'}).then(updated=>setJobs(prev=>prev.map(item=>item.id===updated.id?updated:item))).catch(e=>setError(e.message));}}/>}
      </div>
      <EvidenceDesk job={job}/>
      <div className="tool-links"><button className="quiet" onClick={()=>navigate('Comparison')}>Compare reference image</button><button className="quiet" onClick={()=>navigate('Inspector')}>Open region inspector</button></div>
      {job&&<details className="processing-log"><summary>Processing log</summary>
       <dl className="run-summary"><div><dt>Fusion</dt><dd>{runSettings.fusion==='combined_vote'?'Image + face checks':runSettings.fusion==='calibrated_vote'?'Fitted face ensemble':runSettings.fusion.replaceAll('_',' ')}</dd></div><div><dt>Selected detectors</dt><dd>{runSettings.models.length}</dd></div><div><dt>Threshold</dt><dd>{runSettings.threshold.toFixed(2)}</dd></div><div><dt>Review band</dt><dd>{runSettings.uncertain_low.toFixed(2)} – {runSettings.uncertain_high.toFixed(2)}</dd></div></dl>
       <div className="event-feed">{job.events.map((event,index)=><div className={`event ${event.level}`} key={index}><time>{new Date(event.time*1000).toLocaleTimeString([],{hour:'2-digit',minute:'2-digit',second:'2-digit'})}</time><p>{event.message}</p></div>)}</div>
      </details>}
    </>}
    {view==='Overview'&&<section className="tool-surface"><h2>Investigation overview</h2><p>Analyze a specimen, compare related images, or continue a saved investigation. Processing is local.</p>
      <dl className="run-summary metric-summary"><div><dt>Engine</dt><dd>{online?device.toUpperCase():'Offline'}</dd></div><div><dt>GPU</dt><dd>{runtime.gpu_name??'Unavailable'}</dd></div><div><dt>VRAM</dt><dd>{runtime.gpu_vram_gb==null?'Unavailable':runtime.gpu_vram_gb+' GiB'}</dd></div><div><dt>Session analyses</dt><dd>{jobs.length}</dd></div></dl>
      <div className="button-row"><button className="primary" onClick={()=>navigate('Workspace')}>Open image analysis</button><button className="secondary" onClick={()=>navigate('Cases')}>Open investigations</button></div>
      {runtime.versions&&<details><summary>Runtime versions</summary><dl className="run-summary">{Object.entries(runtime.versions).map(([name,value])=><div key={name}><dt>{name}</dt><dd>{value}</dd></div>)}</dl></details>}
    </section>}
    {view==='Comparison'&&<ComparisonView/>}
    {view==='Inspector'&&<InspectorView evidence={result}/>}
    {view==='Cases'&&<CasesView jobs={jobs} settings={settings} models={models}/>}
    {view==='Reports'&&<ReportsView jobs={jobs} select={id=>{setSelected(id);setTab('Overview');navigate('Workspace');}}/>}
    {view==='Benchmarks'&&<><div className='research-status'><strong>Development evidence</strong><p>Independent calibration and validation are pending. Stage 5C.1B recorded zero admitted independent families.</p><small>Source · Phase 5C.1B enrollment dashboard</small></div><BenchmarkView models={models}/></>}
    {view==='Models'&&<CheckpointManager models={models}/>}
    {(view==='Models'||view==='Benchmarks')&&<DetectorScorecard/>}
    {view==='Models'&&<div className="model-grid">{models.map(model=><section className="panel model-card" key={model.name}><div className="model-card-heading"><Cpu size={20}/><label className="checkbox-label"><input type="checkbox" disabled={!model.available} checked={settings.models.includes(model.name)} onChange={()=>setSettings(previous=>({...previous,models:previous.models.includes(model.name)?previous.models.filter(name=>name!==model.name):[...previous.models,model.name]}))}/>{settings.models.includes(model.name)?'Selected':'Off'}</label></div><h2>{model.name}</h2><p>{model.description||(model.available?'Local image classifier. Performance depends on the input domain.':'Local checkpoint not installed.')}</p><code>{model.source}</code>{model.paper_url&&<a className="model-paper" href={model.paper_url} target="_blank" rel="noreferrer">Paper and implementation</a>}<div className="model-status">{model.loaded?'Loaded':model.cached?'Weights cached':model.available?'Loads on first use':'Not available'}{model.parameters!=null?' · '+model.parameters.toLocaleString()+' parameters':''}</div></section>)}</div>}
    {view==='Models'&&<section className="panel local-edit-evidence"><div className="panel-heading"><h2>Local editing models</h2><span>Still images</span></div><div className="panel-body"><p className="footnote">Separate from the synthesis/face ensemble. Fitted coefficients determine which models contribute; zero coefficients are excluded. Installed files are checksum-checked when loaded.</p>{localModelError&&<p className="notice-text">{localModelError}</p>}<div className="table-scroll"><table><thead><tr><th>Detector</th><th>Use</th><th>Coefficient</th><th>Weights</th></tr></thead><tbody>{localModels.map(m=><tr key={m.feature}><td><a href={m.source} target="_blank" rel="noreferrer">{m.name}</a><p className="footnote">{m.description}</p></td><td>{m.selected?'Automatic check':'Excluded from fitted score'}</td><td>{m.coefficient==null?'Independent':m.coefficient.toFixed(3)}</td><td>{m.available?'Installed':'Missing'}</td></tr>)}</tbody></table></div></div></section>}
    {(view==='History'||view==='Batch'||view==='Overview')&&<>
     {view==='Overview'&&<RecentCases open={()=>navigate('Cases')}/>}
     {view==='Batch'&&<section className="tool-surface"><h2>Batch queue</h2><p>Queue up to four images or short videos. Clear previous jobs in Settings to free your four account slots.</p><div className="button-row"><button className="secondary" onClick={()=>fileInput.current?.click()}>Add batch files</button><button className="primary" disabled={!online||!files.length||sending||!settings.models.length} onClick={()=>void analyze()}>Run queued files ({files.length})</button></div>{files.map((f,i)=><p key={i}>{f.name} · Queued <button onClick={()=>setFiles(old=>old.filter((_,n)=>n!==i))}>Remove</button></p>)}</section>}
     <SessionRuns jobs={jobs} open={id=>{setSelected(id);setView('Workspace');}} clear={clear}/></>}
    {view==='About'&&<div className="method-grid">{[{title:'Detection',text:'Whole-image detectors check synthesis while MTCNN locates faces for separate manipulation checks. Images without faces retain the whole-image check. Videos use individual sampled frames.'},{title:'Local editing',text:'Still images receive independent local editing checks with actual manipulation maps. Each detector is shown with its fitted coefficient. Only TruFor supplies a reliability map. Strong evidence requires review without changing the ensemble score. It can miss clothes/background changes and skin retouching, and cannot identify whether AI was used.'},{title:'Ensemble',text:'A fitted stack combines whole-image and face evidence using separate public fitting and test sources. The study is experimental; performance varies by generator, compression and content.'},{title:'Review policy',text:'Near-boundary scores, missing required models, unsupported input quality, and strong local editing signals require review. Videos have no video-level validation. A confident model score does not establish authenticity.'},{title:'Explanations and privacy',text:'Grad-CAM, attention rollout, and SHAP describe model behavior. They are not forensic proof. Uploaded media stays local, temporary video files are deleted, and in-memory results expire after 30 minutes.'}].map(item=><section className="panel method-card" key={item.title}><h2>{item.title}</h2><p>{item.text}</p></section>)}</div>}
    </main>
    <footer className="station-footer"><span>Local processing · Session retention · {retention} min</span><nav aria-label="Workspace"><button className="quiet" onClick={()=>setView('History')}>History</button><button className="quiet" onClick={()=>setView('Models')}>Models</button><button className="quiet" onClick={()=>setView('Reports')}>Reports</button><button className="quiet" onClick={()=>setView('About')}>Method</button></nav></footer></div>

    <AnimatePresence>{modal==='settings'&&<div className="modal-backdrop" onClick={()=>closeModal()}><motion.aside ref={settingsDialog} className="settings-drawer" initial={{x:30,opacity:0}} animate={{x:0,opacity:1}} exit={{x:30,opacity:0}} transition={{duration:.15}} onClick={event=>event.stopPropagation()} role="dialog" aria-modal="true" aria-label="Analysis settings"><div className="drawer-heading"><h2>Settings</h2><button className="icon-button" aria-label="Close settings" onClick={()=>closeModal()}><X size={19}/></button></div><AccountPanel/><AppearanceSelector theme={theme} change={changeTheme}/><button className="secondary" onClick={()=>{closeModal();navigate('Models');}}>Models and availability</button><p className="muted">Changes apply to the next run. Compute device and offline model access are configured on the local server.</p><p className="footnote">Selected detectors: {settings.models.join(', ')||'None'}.</p><p className="footnote">Still images also receive an independent local editing check. Strong manipulation evidence requires review; the synthesis/face score stays separate.</p><label>Scan mode<select value={settings.scan_mode??'deep'} onChange={event=>chooseMode(event.target.value as NonNullable<Settings['scan_mode']>)}>
       <option value="quick" disabled={!combined||!models.some(model=>model.architecture==='bfree'&&model.available)}>Quick Scan</option><option value="deep">Deep Scan</option><option value="forensic">Forensic Investigation</option>
      </select></label><h3>Detectors</h3>{models.map(model=><label className="model-check" key={model.name}><input type="checkbox" disabled={!model.available} checked={settings.models.includes(model.name)} onChange={()=>setSettings(previous=>({...previous,models:previous.models.includes(model.name)?previous.models.filter(name=>name!==model.name):[...previous.models,model.name]}))}/><span>{model.name}<small>{model.available?model.architecture.replaceAll('_',' '):'Checkpoint not installed'}</small></span></label>)}<label>Fusion<select value={settings.fusion} onChange={event=>setSettings(previous=>({...previous,fusion:event.target.value}))}>{combined&&<option value="combined_vote">Whole image + faces (experimental)</option>}{calibrated&&<option value="calibrated_vote">Fitted ensemble (exploratory)</option>}<option value="weighted_vote">Configured weighted mean</option><option value="soft_vote">Equal-weight mean</option>{stacking&&<option value="stacking">Stacking</option>}</select></label>{[{key:'threshold',label:'Decision threshold',min:0,max:1,step:.01},{key:'uncertain_low',label:'Review band minimum',min:0,max:settings.uncertain_high,step:.01},{key:'uncertain_high',label:'Review band maximum',min:settings.uncertain_low,max:1,step:.01},{key:'frames',label:'Sampled video frames',min:4,max:48,step:2}].map(control=><label className="range-label" key={control.key}>{control.label}<span>{settings[control.key as 'frames']}</span><input type="range" min={control.min} max={control.max} step={control.step} value={settings[control.key as 'frames']} onChange={event=>setSettings(previous=>({...previous,[control.key]:+event.target.value}))}/></label>)}<label>Video aggregation<select value={settings.aggregation} onChange={event=>setSettings(previous=>({...previous,aggregation:event.target.value}))}><option value="mean">Frame mean</option><option value="topk_mean">Top 25% frame mean</option></select></label>{settings.fusion!=='combined_vote'&&<label className="model-check"><input type="checkbox" checked={settings.full_image} onChange={event=>setSettings(previous=>({...previous,full_image:event.target.checked}))}/><span>Full-image fallback<small>Return scores when no face is found; the decision will require review.</small></span></label>}{settings.fusion==='combined_vote'&&<p className="footnote">The whole image is checked for synthesis, even when no face is detected. Detected faces receive separate manipulation checks.</p>}<h3>Additional image evidence</h3>
       {settings.scan_mode!=='quick'&&<label>Raw region display threshold<input type="number" min={0.01} max={0.99} step={0.01} value={settings.localization_threshold??0.5} onChange={e=>{const n=+e.target.value;if(n>0&&n<1)setSettings(s=>({...s,localization_threshold:n}));}}/></label>}
       {settings.scan_mode!=='quick'&&<label>Local manipulation checks<select value={settings.localizers?.join(',')??'default'} onChange={event=>{const choice=event.target.value;setSettings(s=>({...s,localizers:choice==='default'?undefined:choice===''?[]:choice.split(',') as ('trufor'|'catnet')[]}));}}>
        <option value="default">Existing fitted stack</option><option value="trufor,catnet">TruFor and CAT-Net v2</option><option value="trufor">TruFor only</option><option value="catnet">CAT-Net v2 only (JPEG)</option><option value="">Skip localizers</option></select></label>}
       <label className="model-check"><input type="checkbox" checked={!!settings.mvssnet} onChange={event=>setSettings(previous=>({...previous,mvssnet:event.target.checked}))}/><span>MVSS-Net<small>Requires the optional official checkpoint. Adds a traditional manipulation map.</small></span></label>
       <label className="model-check"><input type="checkbox" checked={!!settings.native_tiles} onChange={event=>setSettings(previous=>({...previous,native_tiles:event.target.checked}))}/><span>Native-scale TruFor tiles<small>Runs overlapping crops and can add processing time.</small></span></label>
       <h3>Uploads</h3><label className="model-check"><input type="checkbox" checked={autoAnalyze} onChange={event=>setAutoAnalyze(event.target.checked)}/>Analyze automatically on upload</label>
       <button className="primary full-width" onClick={()=>closeModal()}>Done</button></motion.aside></div>}</AnimatePresence>
    <AnimatePresence>{modal==='commands'&&<div className="modal-backdrop command-backdrop" onClick={()=>closeModal()}><motion.div ref={commandDialog} className="command-modal" initial={{opacity:0,y:-5}} animate={{opacity:1,y:0}} exit={{opacity:0}} transition={{duration:.12}} onClick={event=>event.stopPropagation()} role="dialog" aria-modal="true" aria-label="Commands"><div className="command-search"><Search size={18}/><input aria-label="Search commands" value={query} onChange={event=>setQuery(event.target.value)} placeholder="Search commands"/><button className="quiet" onClick={()=>closeModal()}>Esc</button></div>{commands.map(command=><button className="command-option" key={command.label} onClick={()=>{closeModal();command.action();setQuery('');}}><span>{command.label}<small>{command.detail}</small></span></button>)}{!commands.length&&<p className="muted">No matching commands.</p>}</motion.div></div>}</AnimatePresence>
  </div></MotionConfig>;
}
