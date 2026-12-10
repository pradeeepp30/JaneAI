import type { ForensicEvidence } from '@/lib/api';

const labels = {
 local_record:'Locally recorded',
 trusted_signed_claim:'Trusted signed declaration',
 untrusted_signed_claim:'Signed declaration, signer untrusted',
 unverified_declaration:'Unverified declaration',
};

export function ProvenanceTimeline({evidence}:{evidence?:ForensicEvidence}) {
 if(!evidence?.timeline.length) return null;
 return <details><summary>Provenance timeline</summary>
  <ol className="audit-sequence">
   {evidence.timeline.map((item,index)=><li key={index}>
    <strong>{item.type.replaceAll('_',' ')}</strong>
    <p>{labels[item.verification]} ? {item.evidence_source}</p>
    {item.timestamp?<time>{item.timestamp}</time>:<span>Time unavailable</span>}
    {typeof item.details.name==='string'&&<p>{item.details.name} ? {String(item.details.status)}</p>}
    {typeof item.details.action==='object'&&item.details.action!==null&&
     <p>{String((item.details.action as {action?:string}).action??'Declared action')}</p>}
   </li>)}
  </ol>
  <p className="footnote">Dates are shown as recorded. A date without a timezone uses the declaring source?s local time.</p>
 </details>;
}
