'use client';
import { useState } from 'react';
import { ScanEye, Fingerprint, ShieldCheck, ScanFace, Database, ChevronDown, ListFilter } from 'lucide-react';
import type { Job } from '@/lib/api';
import { FileProperties } from './file-properties';
import { ContentCredentials } from './content-credentials';
import { ProvenanceTimeline } from './provenance-timeline';

export function InspectorSummary({job}:{job?:Job}){
 const a=job?.result?.assessment;
 return <details className="inspector-summary" open><summary><ScanEye size={16}/>Evidence inspector<ChevronDown size={14}/></summary><div>{([['Origin assessment',a?.origin,ScanEye],['Local integrity',a?.integrity,Fingerprint],['Facial integrity',a?.facial_integrity,ScanFace],['Provenance',a?.provenance,ShieldCheck]] as const).map(([label,value,Icon])=><section key={label}><Icon size={16}/><div><strong>{label}</strong><small>{value?.replaceAll('_',' ')??(job?.result?'Unavailable':'Awaiting analysis')}</small></div></section>)}</div></details>;
}
export function EvidenceDesk({job}:{job?:Job}){
 const [tab,setTab]=useState('Detectors');const r=job?.result, props=r?.file_properties;
 return <details open className="evidence-desk"><summary><Database size={16}/>Technical evidence<ChevronDown size={14}/></summary><nav aria-label="Technical evidence">{['Detectors','Metadata','Provenance','Fingerprints','Run log'].map(t=><button key={t} aria-pressed={tab===t} onClick={()=>setTab(t)}>{t}</button>)}</nav><div className="desk-body">
 {tab==='Detectors'&&(r?.detector_results?.length?<div className="table-scroll"><table><thead><tr>{['Detector','Status','Raw score','Revision','Elapsed','Localization'].map(x=><th key={x}>{x}</th>)}</tr></thead><tbody>{r.detector_results.map((d,i)=><tr key={i}><td>{d.name}{d.error&&<small>{d.error}</small>}</td><td>{d.status}</td><td>{d.raw_score?.toFixed(4)??'Unavailable'}</td><td>{d.checkpoint_revision??'Unreported'}</td><td>{d.inference_seconds==null?'Unreported':d.inference_seconds.toFixed(2)+' s'}</td><td>{Object.keys(r.multistream_assessment?.localizations??{}).some(k=>k.toLowerCase()===d.name.toLowerCase())?'Available':'See evidence layers'}</td></tr>)}</tbody></table></div>:<div className="desk-empty"><ListFilter size={18}/>{job?'No detector records returned.':'Run an analysis to inspect detector outputs.'}</div>)}
 {tab==='Metadata'&&(props?<FileProperties properties={props} expanded/>:<p>No file properties available.</p>)}
 {tab==='Provenance'&&(r?<><ContentCredentials credentials={props?.credentials}/><ProvenanceTimeline evidence={r.forensic_evidence}/></>:<p>No provenance evidence available.</p>)}
 {tab==='Fingerprints'&&<dl className="run-summary">{[['SHA-256',props?.sha256],['Perceptual hash',props?.phash],['Difference hash',props?.dhash]].map(([name,value])=><div key={name}><dt>{name}</dt><dd><code>{value??'Unavailable'}</code></dd></div>)}</dl>}
 {tab==='Run log'&&(job?<><code>{job.id}</code>{job.events.map((e,i)=><p key={i}><time>{new Date(e.time*1000).toLocaleTimeString()}</time> · {e.message}</p>)}<details><summary>Run configuration and warnings</summary><pre>{JSON.stringify({options:r?.options??job.options,errors:r?.errors,warnings:r?.warnings,performance:r?.performance},null,2)}</pre></details></>:<p>No run selected.</p>)}</div></details>;
}
