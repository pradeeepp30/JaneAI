
'use client';
import { ScientificBenchmark, type ScientificRun } from './scientific-benchmark';
import { useEffect, useRef, useState, type ReactNode } from 'react';
import { CaseVault, type CaseMetadata, type CaseAnnotation } from './case-vault';
import { RasterLens } from './raster-lens';
import { api, download, type Job, type Model, type Settings } from '@/lib/api';

const IMAGE_TYPES='.jpg,.jpeg,.png,.webp,.bmp';
const percent=(n:number)=>`${(n*100).toFixed(2)}%`;
type Fingerprints={sha256:string;phash:string};
type Comparison={reference:string;candidate:string;aligned?:string;difference?:string;ssim?:number;phash_distance:number;exact_duplicate:boolean;fingerprints:Fingerprints[];regions?:number[][];region_threshold?:number;map_size?:number[];alignment:{method?:string;matrix?:number[][];status:string;reason?:string;inliers?:number;overlap?:number};limitations:string};
type Lens={statistics?:{mean_absolute_residual:number;luminance_std:number};jpeg_quantization_tables?:Record<string,number[]>;pixel:number[];box:number[];size:number[];maps:Record<string,string>;fingerprints:Fingerprints;limitations:string};
type CaseEvent={kind:string;seq:number;timestamp:number;digest:string;payload:{title?:string;text?:string;box?:number[];filename?:string;result?:NonNullable<Job['result']>}};
type Archive={case_id:string;metadata?:CaseMetadata;events:CaseEvent[]};
type CaseRow={case_id:string;created:number;title:string};
type BenchmarkRow={cohort:string;model:string;positives:number;negatives:number;missed:number;false_alarms:number;precision:number|null;recall:number|null;f1:number|null;auroc:number|null;mask_iou:number|null;auprc?:number;pixel_f1?:number;median_seconds:number|null};
type Stress={model:string;device:string;rows:{variant:string;score:number;delta:number;seconds:number}[];limitations:string};

function Table({columns,rows}:{columns:string[];rows:ReactNode[][]}) {
 return <div className="table-scroll"><table><thead><tr>{columns.map(name=><th scope="col" key={name}>{name}</th>)}</tr></thead>
  <tbody>{rows.map((row,index)=><tr key={index}>{row.map((cell,i)=><td key={i}>{cell}</td>)}</tr>)}</tbody></table></div>;
}
function Failure({message}:{message:string}) { return message?<p className="notice" role="alert">{message}</p>:null; }
function archivePreview(result:Job['result']) {
 const image=result?.local_edits?.original??result?.faces.find(face=>face.full_image)?.image;
 return image&&/^data:image\/(jpeg|png);base64,/.test(image)?image:undefined;
}
function textError(error:unknown){return error instanceof Error?error.message:String(error);}
function useLocalImage(file:File|null) {
 const [url,setUrl]=useState('');
 useEffect(()=>{
  const next=file?URL.createObjectURL(file):'';
  setUrl(next);
  return ()=>{if(next)URL.revokeObjectURL(next);};
 },[file]);
 return url;
}

function RegionalResponse({src,box,size,label}:{src:string;box:number[];size:number[];label:string}) {
 const canvas=useRef<HTMLCanvasElement>(null);
 useEffect(()=>{
  const image=new Image();
  image.onload=()=>{
   const target=canvas.current;
   const context=target?.getContext('2d');
   if(!target||!context)return;
   const [left,top,right,bottom]=box;
   const [width,height]=size;
   const sx=image.naturalWidth/width, sy=image.naturalHeight/height;
   context.drawImage(image,left*sx,top*sy,(right-left)*sx,(bottom-top)*sy,0,0,target.width,target.height);
  };
  image.src=src;
  return ()=>{image.onload=null;};
 },[src,box,size]);
 return <figure><canvas className="lens-pixels" ref={canvas} role="img" aria-label={label} width={box[2]-box[0]} height={box[3]-box[1]}/><figcaption>{label} · resampled evidence</figcaption></figure>;
}

export function ComparisonView(){
 const [reference,setReference]=useState<File|null>(null),[candidate,setCandidate]=useState<File|null>(null);
 const [result,setResult]=useState<Comparison|null>(null),[mode,setMode]=useState('Side by side'),[split,setSplit]=useState(50);
 const [busy,setBusy]=useState(false),[error,setError]=useState('');
 async function measure(){
  if(!reference||!candidate)return;
  setBusy(true);setError('');setResult(null);
  const body=new FormData();body.set('reference',reference);body.set('candidate',candidate);
  try{setResult(await api<Comparison>('/forensics/compare',{method:'POST',body}));}
  catch(exc){setError(textError(exc));}finally{setBusy(false);}
 }
 return <div className="tool-surface"><p>Compare two related photographs. Files are processed locally.</p>
  <div className="tool-controls">
   <label>Reference<input type="file" accept={IMAGE_TYPES} onChange={event=>{setReference(event.target.files?.[0]??null);setResult(null);}}/></label>
   <label>Comparison image<input type="file" accept={IMAGE_TYPES} onChange={event=>{setCandidate(event.target.files?.[0]??null);setResult(null);}}/></label>
   <button className="primary" disabled={busy||!reference||!candidate} onClick={()=>void measure()}>{busy?'Aligning…':'Compare images'}</button>
  </div><Failure message={error}/>
  {result&&<>
   <dl className="run-summary metric-summary"><div><dt>Alignment</dt><dd>{result.alignment.status}</dd></div><div><dt>SSIM in overlap</dt><dd>{result.ssim?.toFixed(4)??'Unavailable'}</dd></div><div><dt>pHash distance</dt><dd>{result.phash_distance} bits</dd></div><div><dt>File identity</dt><dd>{result.exact_duplicate?'Exact SHA-256 match':'Different SHA-256 hashes'}</dd></div></dl>
   {result.difference&&<RasterLens original={result.reference} layer={result.difference} label="Aligned RGB difference"/>}
   {result.alignment.method&&<details><summary>Alignment geometry</summary><p>{result.alignment.method}. Valid overlap {((result.alignment.overlap??0)*100).toFixed(1)}%. Matrix maps comparison preview pixels into the reference preview.</p><code>{JSON.stringify(result.alignment.matrix)}</code></details>}
   {result.alignment.reason&&<p className="notice-text">{result.alignment.reason} Pixel differences require reliable alignment.</p>}
   <div className="tool-controls">
    {['Side by side','Split','Difference'].map(view=><button className="secondary" aria-pressed={mode===view} key={view} disabled={view!=='Side by side'&&!result.aligned} onClick={()=>setMode(view)}>{view}</button>)}
   </div>
   {mode==='Split'&&result.aligned?<><div className="tool-split"><img src={result.reference} alt="Reference"/><img src={result.aligned} alt="Aligned comparison image" style={{clipPath:`inset(0 0 0 ${split}%)`}}/></div><label className="range-label">Comparison reveal <input type="range" min={0} max={100} value={split} onChange={event=>setSplit(+event.target.value)}/></label></>:
    mode==='Difference'&&result.difference?<><div className="tool-split"><img src={result.difference} alt="Aligned pixel difference map"/>{result.map_size&&result.regions?.map(([x,y,w,h],i)=><span className="change-box" key={i} style={{left:`${x/result.map_size![0]*100}%`,top:`${y/result.map_size![1]*100}%`,width:`${w/result.map_size![0]*100}%`,height:`${h/result.map_size![1]*100}%`}}/>)}</div><p className="footnote">{result.regions?.length} displayed regions above the {result.region_threshold} mean absolute RGB difference threshold.</p></>:
    <div className="image-pair"><figure><img src={result.reference} alt="Reference"/><figcaption>Reference</figcaption></figure><figure><img src={result.aligned??result.candidate} alt="Comparison image"/><figcaption>{result.aligned?'Aligned comparison':'Original comparison'}</figcaption></figure></div>}
   <p className="footnote">{result.limitations}</p>
  </>}
 </div>;
}

export function InspectorView({evidence}:{evidence?:Job['result']}){
 const [file,setFile]=useState<File|null>(null), url=useLocalImage(file);
 const [position,setPosition]=useState([0,0]),[result,setResult]=useState<Lens|null>(null),[mode,setMode]=useState('RGB'),[busy,setBusy]=useState(false),[error,setError]=useState('');
 const [radius,setRadius]=useState(48),[quality,setQuality]=useState(90),[filter,setFilter]=useState('median'),[magnification,setMagnification]=useState(2);
 const matched = !!result && result.fingerprints.sha256===evidence?.file_properties?.sha256;
 async function inspect(x=position[0],y=position[1]){
  if(!file||busy)return;
  setBusy(true);setError('');setPosition([x,y]);
  const body=new FormData();body.set('file',file);body.set('x',String(x));body.set('y',String(y));body.set('radius',String(radius));body.set('quality',String(quality));body.set('residual_filter',filter);
  try{setResult(await api<Lens>('/forensics/lens',{method:'POST',body}));setMode('RGB');}
  catch(exc){setError(textError(exc));}finally{setBusy(false);}
 }
 return <div className="tool-surface"><p>Select an image and click a pixel, or enter oriented pixel coordinates.</p>
  <div className="tool-controls"><label>Specimen<input disabled={busy} type="file" accept={IMAGE_TYPES} onChange={event=>{setFile(event.target.files?.[0]??null);setPosition([0,0]);setResult(null);}}/></label>
  {position.map((value,i)=><label key={i}>{i?'Y':'X'}<input type="number" min="0" step="1" value={value} onChange={event=>setPosition(previous=>previous.map((item,index)=>index===i?+event.target.value:item))}/></label>)}
  <label>Region radius (px)<input type="number" min={4} max={128} value={radius} onChange={e=>setRadius(+e.target.value)}/></label>
  <label>ELA JPEG quality<input type="number" min={1} max={100} value={quality} onChange={e=>setQuality(+e.target.value)}/></label>
  <label>Residual filter<select value={filter} onChange={e=>setFilter(e.target.value)}><option>median</option><option>gaussian</option></select></label>
  <button className="primary" disabled={!file||busy} onClick={()=>void inspect()}>{busy?'Reading pixels…':'Inspect region'}</button></div>
  <Failure message={error}/>
  <div className="image-pair">{url&&<img className="lens-source" src={url} alt="Source specimen for pixel selection" onClick={event=>{
    const image=event.currentTarget, rectangle=image.getBoundingClientRect();
    void inspect(Math.min(image.naturalWidth-1,Math.floor((event.clientX-rectangle.left)*image.naturalWidth/rectangle.width)),
                 Math.min(image.naturalHeight-1,Math.floor((event.clientY-rectangle.top)*image.naturalHeight/rectangle.height)));
  }}/>}
  {result&&<div><label>Lens view<select value={mode} onChange={event=>setMode(event.target.value)}>{Object.keys(result.maps).map(name=><option key={name}>{name}</option>)}</select></label>
   <label>Magnification<input type="range" min="1" max="6" value={magnification} onChange={e=>setMagnification(+e.target.value)}/>{magnification}x</label>
   {result.statistics&&<p>Mean absolute residual {result.statistics.mean_absolute_residual.toFixed(2)} levels. Luminance standard deviation {result.statistics.luminance_std.toFixed(2)} levels.</p>}
   {result.jpeg_quantization_tables&&<details><summary>Source JPEG quantization tables</summary>{Object.entries(result.jpeg_quantization_tables).map(([id,table])=><p key={id}>Table {id}: {table.join(', ')}</p>)}</details>}
   <img className="lens-pixels" style={{width:(result.box[2]-result.box[0])*magnification,maxWidth:'100%',height:'auto'}} src={result.maps[mode]} alt={mode+' magnified region'}/><p className="mono">RGB {result.pixel.join(' / ')} · Crop {result.box.join(', ')}</p>
   <p className="footnote">{result.limitations}</p></div>}</div>
  {matched&&result&&<details><summary>Analyzed model responses at this region</summary><div className="local-edit-maps">
   {Object.entries(evidence?.multistream_assessment?.localizations??{}).map(([name,map])=><RegionalResponse key={name} src={map.raw_map??map.heatmap} box={result.box} size={result.size} label={name+' model response'}/>)}
   {Object.entries(evidence?.multistream_assessment?.localizations??{}).map(([name,map])=>map.reliability&&<RegionalResponse key={name+'-reliability'} src={map.reliability} box={result.box} size={result.size} label={name+' reliability'}/>)}
   {evidence?.local_edits?.reliability_map&&<RegionalResponse src={evidence.local_edits.reliability_map} box={result.box} size={result.size} label="Model reliability"/>}
  </div></details>}
 </div>;
}

export function CasesView({jobs,settings,models}:{jobs:Job[];settings:Settings;models:Model[]}){
 const [cases,setCases]=useState<CaseRow[]>([]),[current,setCurrent]=useState<Archive|null>(null);
 const [title,setTitle]=useState(''),[note,setNote]=useState(''),[job,setJob]=useState(''),[region,setRegion]=useState(''),[asset,setAsset]=useState(''),[error,setError]=useState(''),[busy,setBusy]=useState(false);
 const [chosen,setChosen]=useState<string[]>([]),[comparison,setComparison]=useState<Comparison|null>(null);
 const [query,setQuery]=useState(''),[status,setStatus]=useState(''),[sort,setSort]=useState('modified');
 const [verifiedPackage,setVerifiedPackage]=useState('');
 const [attachmentRevision,setAttachmentRevision]=useState(0);
 const load=()=>api<CaseRow[]>('/cases?'+new URLSearchParams({q:query,sort,...(status?{status}:{})})).then(setCases).catch(exc=>setError(textError(exc)));
 useEffect(()=>{void load();},[query,status,sort]);
 async function perform(action:()=>Promise<Archive>, refresh=false){
  setError('');setBusy(true);
  try{setCurrent(await action());if(refresh)await load();}
  catch(exc){setError(textError(exc));}finally{setBusy(false);}
 }
 const send=(path:string,body:unknown)=>api<Archive>(path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
 const save=(value:unknown)=>current&&perform(async()=>{
  const response=await send('/cases/'+current.case_id,value);
  if(value&&typeof value==='object'&&'job_id' in value)setAttachmentRevision(n=>n+1);
  return response;
 });
 const analyses=current?.events.filter(item=>item.kind==='analysis')??[];
 useEffect(()=>{setChosen([]);setComparison(null);},[current?.case_id]);
 async function compareAttached(){
  const images=chosen.map(digest=>archivePreview(analyses.find(event=>event.digest===digest)?.payload.result??null));
  if(images.length!==2||images.some(image=>!image))return;
  setBusy(true);setError('');setComparison(null);
  try{
   const blobs=await Promise.all(images.map(image=>fetch(image!).then(response=>response.blob())));
   const body=new FormData();
   body.set('reference',blobs[0],'reference-preview.png');
   body.set('candidate',blobs[1],'comparison-preview.png');
   setComparison(await api<Comparison>('/forensics/compare',{method:'POST',body}));
  }catch(exc){setError(textError(exc));}finally{setBusy(false);}
 }
 const duplicates=analyses.flatMap((left,i)=>analyses.slice(i+1).flatMap(right=>{
  const a=left.payload.result?.file_properties,b=right.payload.result?.file_properties;
  if(!a?.sha256||!b?.sha256)return [];
  const exact = a.sha256===b.sha256;
  if(!exact&&(!a.phash||!b.phash||!/^[a-f0-9]{16}$/.test(a.phash)||!/^[a-f0-9]{16}$/.test(b.phash)))return [];
  const distance=exact?0:(BigInt('0x'+a.phash)^BigInt('0x'+b.phash)).toString(2).replaceAll('0','').length;
  return distance<=8?[{key:left.digest+right.digest,label:`${left.payload.filename} / ${right.payload.filename}`,description:exact?'Exact file match':`Possible near duplicate · ${distance} pHash bits apart`}]:[];
 }));
 return <div className="tool-surface"><p>Attached analysis snapshots and investigator notes persist in the local case database.</p>
  <Failure message={error}/>
  <form className="tool-controls" onSubmit={event=>{event.preventDefault();void perform(()=>send('/cases',{title}),true);}}>
   <label>Case title<input value={title} onChange={event=>setTitle(event.target.value)} required maxLength={160}/></label><button className="primary" disabled={busy||!title.trim()}>Create case</button>
   <label>Reopen exported case<input disabled={busy} type="file" accept=".json" onChange={event=>{const file=event.target.files?.[0];if(file)void perform(async()=>api<Archive>('/cases/import',{method:'POST',headers:{'Content-Type':'application/json'},body:await file.text()}),true);event.target.value='';}}/></label>
  </form>
  <div className="tool-controls">
   <label>Search investigations<input type="search" value={query} onChange={e=>setQuery(e.target.value)}/></label>
   <label>Workflow filter<select value={status} onChange={e=>setStatus(e.target.value)}><option value="">All states</option>
    {['open','under_review','completed','archived'].map(item=><option key={item} value={item}>{item.replaceAll('_',' ')}</option>)}</select></label>
   <label>Sort<select value={sort} onChange={e=>setSort(e.target.value)}><option value="modified">Last modified</option><option value="created">Created</option></select></label>
   <label>Verify a portable package<input type="file" accept=".json" onChange={e=>{
    const file=e.target.files?.[0];e.target.value='';setVerifiedPackage('');
    if(file)void file.text().then(body=>api<{assets:number}>('/cases/packages/verify',{method:'POST',headers:{'Content-Type':'application/json'},body}))
     .then(result=>setVerifiedPackage(result.assets+' assets verified')).catch(exc=>setError(textError(exc)));
   }}/></label>{verifiedPackage&&<p role="status">{verifiedPackage}</p>}
  </div>
  <label>Open saved case<select value={current?.case_id??''} disabled={busy} onChange={event=>{setAsset('');const id=event.target.value;if(id)void perform(()=>api<Archive>('/cases/'+id));else setCurrent(null);}}><option value="">Select a case</option>{cases.map(item=><option value={item.case_id} key={item.case_id}>{item.title}</option>)}</select></label>
  {current&&<>
   <h2>{current.metadata?.title??current.events[0].payload.title}</h2><p className="mono">{current.case_id}</p>
   <div className="tool-controls"><label>Completed analysis<select value={job} onChange={event=>setJob(event.target.value)}><option value="">Select a run</option>{jobs.filter(item=>item.status==='completed').map(item=><option key={item.id} value={item.id}>{item.filename}</option>)}</select></label><button className="secondary" disabled={busy||!job} onClick={()=>void save({job_id:job})}>Attach analysis</button></div>
   <label>Investigator notes<textarea value={note} maxLength={4000} onChange={event=>setNote(event.target.value)}/></label>
   <div className="tool-controls">
    <button className="secondary" disabled={busy||!note.trim()} onClick={()=>{void save({note});}}>Append note</button>
    {!!analyses.length&&<><label>Attached image<select value={asset} onChange={event=>setAsset(event.target.value)}><option value="">Select evidence for a region tag</option>{analyses.map(item=><option key={item.digest} value={item.digest}>{item.payload.filename}</option>)}</select></label>
    <label>Region (left, top, right, bottom)<input value={region} onChange={event=>setRegion(event.target.value)}/></label><button className="secondary" disabled={busy||!asset||!note.trim()||!/^\d+,\s*\d+,\s*\d+,\s*\d+$/.test(region)} onClick={()=>void save({note,evidence_digest:asset,region:region.split(',').map(Number)})}>Tag region</button></>}
   </div>
   <div className="button-row"><button className="secondary" onClick={()=>download('JANE AI '+current.case_id+'.json',JSON.stringify(current,null,2))}>Export event history JSON</button><a className="secondary" href={'/api/cases/'+current.case_id+'/pdf'} download>Download case PDF</a></div>
   {!!duplicates.length&&<details><summary>Fingerprint matches</summary><ul>{duplicates.map(item=><li key={item.key}>{item.label} · {item.description}</li>)}</ul><p className="footnote">The visual screening radius is eight bits. Similar fingerprints can occur across different images.</p></details>}
   {analyses.length>1&&<details><summary>Compare attached previews</summary><p className="footnote">This compares recorded previews. Use Image Comparison to analyze original files.</p>
    {[0,1].map(index=><label key={index}>{index===0?'Reference preview':'Comparison preview'}<select value={chosen[index]??''} onChange={event=>setChosen(previous=>Object.assign([...previous],{[index]:event.target.value}))}>
      <option value="">Select attached evidence</option>{analyses.filter(item=>archivePreview(item.payload.result??null)).map(item=><option value={item.digest} key={item.digest}>{item.payload.filename}</option>)}
     </select></label>)}
    <button className="secondary" disabled={busy||!chosen[0]||!chosen[1]||chosen[0]===chosen[1]} onClick={()=>void compareAttached()}>Compare previews</button>
    {comparison&&<><p className="footnote">Alignment {comparison.alignment.status} · SSIM {comparison.ssim?.toFixed(4)??'unavailable'} · pHash distance {comparison.phash_distance} bits.</p>
    <div className="image-pair"><img src={comparison.reference} alt="Reference case preview"/><img src={comparison.difference??comparison.aligned??comparison.candidate} alt={comparison.difference?'Case preview difference map':'Comparison case preview'}/></div></>}
   </details>}
   <CaseVault key={current.case_id+':'+attachmentRevision} caseId={current.case_id} metadata={current.metadata} settings={settings} models={models} annotations={current.events.filter(item=>['note','region'].includes(item.kind)) as CaseAnnotation[]}
    onChanged={()=>{void api<Archive>('/cases/'+current.case_id).then(setCurrent).catch(exc=>setError(textError(exc)));void load();}}
    onDeleted={()=>{setCurrent(null);void load();}}/>
   <h3>Evidence timeline</h3>
   <ol className="audit-sequence">{current.events.map(item=><li key={item.digest}>
    <strong>{item.kind.replaceAll('_',' ')}</strong> <time>{new Date(item.timestamp*1000).toLocaleString()}</time>
    <p>{item.payload.title??item.payload.filename??item.payload.text}{item.payload.box?` · ${item.payload.box.join(', ')}`:''}</p>
    {item.payload.result?.file_properties&&<p className="mono break-hash">SHA-256 {item.payload.result.file_properties.sha256}</p>}
    {item.payload.result&&<details><summary>Recorded analysis</summary><p>{item.payload.result.verdict}</p>{archivePreview(item.payload.result)&&<img className="case-preview" src={archivePreview(item.payload.result)} alt="Attached analysis preview"/>}<p className="mono break-hash">pHash {item.payload.result.file_properties?.phash??'Unavailable'}</p></details>}
    <p className="mono break-hash">{item.digest}</p>
   </li>)}</ol><p className="footnote">The event hashes detect changes relative to a retained copy. The local chain has no external timestamp or certification.</p>
  </>}
 </div>;
}

export function ReportsView({jobs,select}:{jobs:Job[];select:(id:string)=>void}){
 const completed=jobs.filter(item=>item.result);
 return <div className="tool-surface"><p>Reports describe observed model responses, provenance and uncertainty. Saved investigations can also be exported from Investigation Cases.</p>
 {completed.length?<Table columns={['Specimen','Recorded verdict','PDF','Workspace']} rows={completed.map(item=>[
  item.filename,item.result?.verdict,<a key="pdf" href={'/api/jobs/'+item.id+'/pdf'} download>Download PDF</a>,
  <button key="open" className="table-link" onClick={()=>select(item.id)}>Open for JSON or CSV</button>,
 ])}/>:<p className="footnote">No completed analyses in the current session.</p>}
 </div>;
}

export function CheckpointManager({models}:{models:Model[]}){
 const [states,setStates]=useState<Record<string,{status:string;error?:string;files_done?:number;files_total?:number;weight_bytes?:number}>>({}),[error,setError]=useState('');
 const refresh=()=>api<typeof states>('/model-downloads').then(setStates).catch(exc=>setError(textError(exc)));
 useEffect(()=>{void refresh();const timer=setInterval(refresh,2500);return()=>clearInterval(timer);},[]);
 async function cache(name:string){
  try{await api('/model-downloads',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({name})});await refresh();}
  catch(exc){setError(textError(exc));}
 }
 return <div className="tool-surface"><h2>Revision-pinned checkpoint downloads</h2><p className="footnote">Downloads cache model files locally and use server-side authentication if configured. B-Free and TruFor have research-use restrictions. Refer to the model sources for redistribution terms.</p><Failure message={error}/>
  <Table columns={['Model','Revision','Local weight file','Download']} rows={models.filter(m=>m.revision&&!m.source.startsWith('checkpoints/')).map(item=>[
   item.name,<code key="rev" title={item.revision}>{item.revision!.slice(0,12)}</code>,item.weight_bytes?Math.round(item.weight_bytes/1048576)+' MiB on disk':item.cached?'Cached':'Unconfirmed',<span key="cache"><button className="secondary" onClick={()=>void cache(item.name)} disabled={states[item.name]?.status==='downloading'}>{states[item.name]?.status==='downloading'?'Downloading…':states[item.name]?.status==='completed'?'Check cache again':'Cache checkpoint'}</button> {states[item.name]?.error??states[item.name]?.status}{states[item.name]?.files_total!=null&&<span> ? {states[item.name]?.files_done??0}/{states[item.name]?.files_total} files</span>}</span>,
  ])}/></div>;
}

export function BenchmarkView({models}:{models:Model[]}){
 const [reports,setReports]=useState<Record<string,unknown>|null>(null),[file,setFile]=useState<File|null>(null),[model,setModel]=useState(''),[error,setError]=useState(''),[result,setResult]=useState<Stress|null>(null),[busy,setBusy]=useState(false);
 useEffect(()=>{api<{reports:Record<string,unknown>}>('/benchmarks').then(value=>setReports(value.reports)).catch(exc=>setError(textError(exc)));},[]);
 const probe=reports?.['Hybrid probe'] as {metrics?:BenchmarkRow[];limitations?:string[]}|undefined;
 const ablation=reports?.['Multi-stream development'] as {profiles?:Record<string,{status?:string;test?:{coverage:number;macro_auroc:number;accepted_error:number|null}}>;limitations?:string[]}|undefined;
 const combined=reports?.['Combined detector evaluation'] as {test?:Record<string,Record<string,{n:number;accuracy:number;precision:number;recall:number;f1:number;roc_auc:number}>>}|undefined;
 const stress=reports?.['Robustness benchmark'] as Record<string,string>[]|undefined;
 async function run(){
  if(!file||!model)return;
  setBusy(true);setError('');setResult(null);
  const body=new FormData();body.set('file',file);body.set('model',model);
  try{setResult(await api<Stress>('/forensics/stress',{method:'POST',body}));}
  catch(exc){setError(textError(exc));}finally{setBusy(false);}
 }
 const number=(n:number|null)=>Number.isFinite(n)?n!.toFixed(3):'—';
 const scientific=reports?.['Scientific development experiments'] as ScientificRun[]|undefined;
 return <div className="tool-surface"><h2>Scientific development experiments</h2>
  {scientific?.length?scientific.map(s=><ScientificBenchmark key={s.id} run={s}/>):<p className="footnote">{reports?'No completed scientific experiment summary is installed.':'Reading research summaries…'}</p>}
  <h2>Development manipulation probe</h2>
  {probe?.metrics?<><p className="footnote">{probe.limitations?.join(' ')}</p><Table columns={['Cohort','Detector','TP / FN / FP / TN','Accuracy','Precision','Recall','F1','AUROC','AUPRC','FPR','FNR','Mask IoU','Pixel F1','Median s']} rows={probe.metrics.map(m=>{
   const tp=m.positives-m.missed,tn=m.negatives-m.false_alarms;
   return [m.cohort,m.model,`${tp} / ${m.missed} / ${m.false_alarms} / ${tn}`,m.positives&&m.negatives?number((tp+tn)/(m.positives+m.negatives)):'—',number(m.precision),number(m.recall),number(m.f1),number(m.auroc),number(m.auprc??null),m.negatives?number(m.false_alarms/m.negatives):'?',m.positives?number(m.missed/m.positives):'?',number(m.mask_iou),number(m.pixel_f1??null),number(m.median_seconds)];
  })}/></>:<p className="footnote">{reports?'No held-out manipulation report is installed.':'Loading saved reports…'}</p>}
  {ablation?.profiles&&<details><summary>Multi-stream ablation results</summary><p className="footnote">{ablation.limitations?.join(' ')}</p><Table columns={['Profile','Macro AUROC','Coverage','Accepted error']} rows={Object.entries(ablation.profiles).map(([name,row])=>[name,number(row.test?.macro_auroc??null),number(row.test?.coverage??null),number(row.test?.accepted_error??null)])}/></details>}
  {combined?.test&&<details><summary>Archived cross-dataset results</summary><Table columns={['Consumed partition','Model','N','Accuracy','Precision','Recall','F1','AUROC']} rows={Object.entries(combined.test).flatMap(([domain,models])=>Object.entries(models).map(([name,row])=>[domain,name,row.n,number(row.accuracy),number(row.precision),number(row.recall),number(row.f1),number(row.roc_auc)]))}/></details>}
  {stress&&<details><summary>Saved robustness benchmark</summary><Table columns={['Transformation','Accuracy','AUROC','Decision flips','Mean absolute shift']} rows={stress.map(item=>[item.variant,number(+item.accuracy),number(+item.roc_auc),item.decision_flips_vs_original,number(+item.mean_absolute_score_shift)])}/></details>}
  <h2>Detector stability run</h2><p>Compare one whole-image model across derived copies of the same upload. The evidence file is preserved.</p>
  <div className="tool-controls"><label>Image<input type="file" accept={IMAGE_TYPES} disabled={busy} onChange={event=>setFile(event.target.files?.[0]??null)}/></label>
   <label>Detector<select value={model} onChange={event=>setModel(event.target.value)}><option value="">Choose model</option>{models.filter(m=>m.available&&['bfree','dda'].includes(m.architecture)).map(m=><option key={m.name}>{m.name}</option>)}</select></label>
   <button className="primary" disabled={busy||!file||!model} onClick={()=>void run()}>{busy?'Measuring model responses…':'Run robustness checks'}</button></div>
  <Failure message={error}/>
  {result&&<><p className="footnote">{result.model} · {result.device} · {result.limitations}</p><Table columns={['Transformation','Raw response','Change vs reference','Seconds']} rows={result.rows.map(row=>[row.variant,percent(row.score),percent(row.delta),row.seconds.toFixed(3)])}/></>}
 </div>;
}

