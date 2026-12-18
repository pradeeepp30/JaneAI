import type { Result } from '@/lib/api';

const percent = (score:number) => `${(score*100).toFixed(1)}%`;
type Signal = {name:string; status:'Ran'|'Not applicable'|'Not run'|'Failed'; score?:number; value?:string; note?:string};

export function displayVerdict(result:Result) {
 const category=assessmentCategory(result);
 if(result.verdict==='Likely Fake'){
  if(category==='Fully AI-generated') return 'Likely AI-generated.';
  if(hasEditFinding(category)||(!category&&result.faces.some(face=>!face.full_image&&face.verdict==='Likely Fake'))) return 'Likely edited / manipulated.';
 }
 if(result.verdict==='Likely Real'&&!result.local_edits?.review_required&&(!category||category==='Likely authentic')) {
  const hasRawRegions=Object.values(result.multistream_assessment?.localizations??{}).some(layer=>layer.raw_regions?.length);
  if(hasRawRegions && result.local_edits?.status==='completed') return 'No image-level edit flag.';
  return 'No manipulation indicators found.';
 }
 return 'Inconclusive.';
}

function assessmentCategory(result:Result) {
 const classifications=[result.multistream_assessment?.classification,result.hybrid_assessment?.classification];
 return classifications.find(value=>value&&value!=='Inconclusive');
}

function hasEditFinding(category?:string) {
 return category==='Locally manipulated'||category==='Mixed manipulation'||category==='AI-edited'||category==='Traditionally manipulated';
}

function explanation(result:Result, verdict:string) {
 if(verdict==='No image-level edit flag.') return 'The image-level checks stayed below their review thresholds. Local detectors highlighted regions. Inspect the raw response maps under Localisation.';
 if(verdict==='Likely AI-generated.') return 'The fitted assessment identified a whole-image synthesis signal.';
 if(verdict==='Likely edited / manipulated.') return 'The analysis detected signals consistent with manipulation.';
 if(verdict==='No manipulation indicators found.') return 'The checks that ran found no strong manipulation signal.';
 if(result.local_edits?.review_required) return 'Local checks found possible edits. This case needs review.';
 if(result.verdict==='Likely Fake') return 'A detector flagged the image. The results do not establish whether it was generated or edited.';
 return result.review_reasons?.[0] ?? 'The available signals do not support a clear finding.';
}

function signalList(result:Result):Signal[] {
 const signals:Signal[] = Object.entries(result.models).map(([name, score])=>({name,score,status:'Ran'}));
 const add = (item:Signal) => { if(!signals.some(existing=>existing.name===item.name)) signals.push(item); };
 result.errors.forEach(item=>add({name:item.model,status:'Failed',note:item.error}));
 result.options.models.forEach(name=>add({name,status:'Not run',note:'This model returned no score for the selected input.'}));
 result.local_edits?.detectors?.forEach(item=>add({name:item.name,score:item.score,status:'Ran'}));
 result.local_edits?.errors?.forEach(item=>add({name:item.model,status:'Failed',note:item.error}));
 const streams = result.multistream_assessment?.streams;
 const names = {trufor:'TruFor',catnet:'CAT-Net v2',srm:'SRM model',agreement:'Local map overlap'};
 for(const [key,name] of Object.entries(names)) {
  const stream=streams?.[key];
  if(!stream) continue;
  const score=stream.features?.image_score ?? stream.features?.top_patch_mean ?? stream.features?.soft_overlap;
  add({name,score,note:stream.reason,status:stream.status==='available'?'Ran':stream.status==='unsupported'?'Not applicable':key==='srm'||key==='agreement'?'Not run':'Failed'});
 }
 const forensic = result.forensics;
 [...forensic?.items ?? [], ...forensic?.optional_models ?? []].forEach(item=>{
  const measurement = Object.entries(item.measurements??{})[0];
  add({name:item.name,score:item.score,status:item.map||item.measurements?'Ran':'Failed',note:item.description,
   value:measurement ? `${measurement[1].toPrecision(3)}` : undefined});
 });
 if(forensic?.jpeg_error_level_available===false) add({name:'JPEG error level',status:'Not applicable',note:'Requires JPEG.'});
 if(result.media_type==='image'&&!result.options.native_tiles) add({name:'TruFor native tiles',status:'Not run',note:'Enable native tiles in Settings for the next run.'});
 if(result.media_type==='image'&&!result.options.mvssnet) add({name:'MVSS-Net',status:'Not run',note:'Optional model. Enable it in Settings for the next run.'});
 const properties=result.file_properties;
 if(properties){
  add({name:'EXIF',status:'Ran',value:`${Object.keys(properties.exif).length} fields`});
  const credentials = properties.credentials;
  add({name:'Content Credentials',status:!credentials||credentials.status==='unavailable'?'Failed':credentials.status==='unsupported'?'Not applicable':'Ran',note:credentials?.message});
 }
 return signals;
}

function Measurement({label,description,value,flag}:{label:string;description:string;value?:number|null;flag?:boolean}) {
 return <div className="measurement">
  <div><strong>{label}</strong><span className="mono">{value==null?'Not available':percent(value)}</span></div>
  <span className="measurement-track" aria-hidden="true">{value!=null&&<span data-flag={!!flag} style={{width:percent(value)}}/>}</span>
  <small>{description}</small>
 </div>;
}

export function CaseSummary({result}:{result:Result}) {
 const verdict = displayVerdict(result);
 const probabilities=result.multistream_assessment?.probabilities;
 const dda=Object.entries(result.model_metadata??{}).find(([,data])=>(data as {architecture?:string}).architecture==='dda')?.[0];
 const globalScore=probabilities?.['Fully AI-generated'] ?? (dda?result.models[dda]:undefined);
 const editScore=probabilities?.['Locally manipulated'] ?? result.local_edits?.score;
 const signals=signalList(result);
 const skipped=signals.filter(item=>item.status!=='Ran');
 const fusion=result.multistream_assessment;
 const category=assessmentCategory(result);
 const origin=category==='Fully AI-generated'?'Likely generated':
   category==='Likely authentic'?'Consistent with a photograph':'Uncertain';
 const integrity=hasEditFinding(category)||result.local_edits?.review_required
   ?'Suspected manipulation':verdict==='No manipulation indicators found.'?'No detected manipulation':'Inconclusive';
 const facial=result.faces.filter(face=>!face.full_image);
 const facialStatus=!facial.length?'Not applicable':facial.some(face=>face.verdict==='Likely Fake')?'Suspected face manipulation':
   facial.some(face=>face.verdict==='Uncertain')?'Inconclusive':'No detected face manipulation';
 const credential=result.file_properties?.credentials?.status;
 const provenance=credential==='trusted'?'Verified signer':credential==='valid'?'Valid signature; signer unconfirmed':
   credential==='invalid'?'Invalid':credential==='unsupported'?'Unsupported':'Unavailable';
 return <>
  <div className="assessment">
   <h1>{verdict}</h1>
   <p>{explanation(result,verdict)}</p>
  </div>
  <div className="measurements">
   <Measurement label="AI-generated" value={globalScore} description={probabilities?'Calibrated synthesis class':globalScore!=null?'DDA whole-image response':'No standalone synthesis response returned'} flag={verdict==='Likely AI-generated.'}/>
   <Measurement label="Edited" value={editScore} description={probabilities?'Calibrated local manipulation class':editScore!=null?'Local review strength':'No local edit score returned'} flag={result.local_edits?.review_required}/>
  </div>
  <section className="evidence-ledger" aria-label="Evidence list">
   <div className="section-heading"><h3>Evidence</h3><span>Based on {signals.length-skipped.length} of {signals.length} checks</span></div>
   <div role="table" aria-label="Detector and forensic evidence">
   <div className="evidence-row evidence-head" role="row"><span role="columnheader">Signal</span><span role="columnheader">Score</span><span role="columnheader">Status</span></div>
   <ul role="rowgroup">
    {signals.map(item=><li className="evidence-row" key={item.name} role="row">
     <span role="rowheader">{item.name}</span><span className="evidence-value" role="cell">
      {item.score!=null&&<span className="measurement-track" aria-hidden="true"><span style={{width:percent(item.score)}}/></span>}
      <span className="mono">{item.score!=null?percent(item.score):item.value??'—'}</span>
     </span><span className="evidence-status" role="cell">{item.status}</span>
    </li>)}
   </ul>
   </div>
   {!!skipped.length&&<details><summary>Skipped or incomplete checks</summary><ul className="skipped-list">{skipped.map(item=><li key={item.name}><strong>{item.name}.</strong> {item.note??item.status}</li>)}</ul></details>}
  </section>
  <details><summary>Assessment breakdown</summary>
  <dl className="run-summary assessment-dimensions">
   <div><dt>Image origin</dt><dd>{result.assessment?.origin??origin}</dd></div><div><dt>Image integrity</dt><dd>{result.assessment?.integrity??integrity}</dd></div>
   <div><dt>Facial integrity</dt><dd>{result.assessment?.facial_integrity??facialStatus}</dd></div><div><dt>Provenance</dt><dd>{result.assessment?.provenance??provenance}</dd></div>
   <div><dt>Editing method</dt><dd>{fusion?.editing_method==='Undetermined'||!fusion?.editing_method?'Unknown':fusion.editing_method}</dd></div>
  </dl>
  {result.assessment?.reasons.map(reason=><p key={reason}>{reason}</p>)}
  </details>
 </>;
}
