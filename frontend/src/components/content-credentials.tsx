import type {Credentials} from '@/lib/api';

const statuses: Record<string,string> = {
 trusted:'Trusted signature', valid:'Valid signature · signer trust unconfirmed',
 invalid:'Invalid credential', not_present:'No embedded credential', unverified:'Unverified credential',
 unavailable:'Verification unavailable', unsupported:'Unsupported format',
};

export function ContentCredentials({credentials}: {credentials?:Credentials}) {
 if (!credentials) return null;
 const signer = [credentials.signer_name, credentials.signer].filter(Boolean).join(' · ');
 return <details className="file-properties">
  <summary>Content Credentials · {statuses[credentials.status] ?? credentials.status}</summary>
  <p>{credentials.message}</p>
  <dl className="run-summary">{Object.entries({Manifest:credentials.manifest_presence,'Asset binding':credentials.asset_integrity,Signature:credentials.signature_validity,'Signer trust':credentials.signer_trust}).map(([key,value])=>value&&<div key={key}><dt>{key}</dt><dd>{value.replaceAll('_',' ')}</dd></div>)}</dl>
  {credentials.reason&&<p className="footnote">{credentials.reason.replaceAll('_',' ')}</p>}
  {!!credentials.ingredients?.length&&<details><summary>Declared source relationships</summary>{credentials.ingredients.map((item,i)=><p key={i}>{[item.relationship,item.format,item.document_id??item.instance_id].filter(Boolean).join(' ? ')}</p>)}</details>}
  {credentials.certificate?.alg&&<p className="footnote">Certificate algorithm {credentials.certificate.alg}</p>}
  {signer && <p><strong>Signer certificate</strong> {signer}</p>}
  {!!credentials.claim_tools?.length && <p><strong>Declared claim software</strong> {credentials.claim_tools.join(', ')}</p>}
  {!!credentials.actions?.length && <><h3>Recorded actions</h3><ol>
   {credentials.actions.map((entry,i)=><li key={i}>
    {[entry.action, entry.when, entry.digitalSourceType, ...entry.tools].filter(Boolean).join(' · ')}
   </li>)}
  </ol></>}
  {!!credentials.validation_codes?.length && <p className="footnote">{credentials.validation_codes.join(', ')}</p>}
  {!!credentials.warnings?.length&&<p className="footnote">{credentials.warnings.join(', ')}</p>}
  <p className="footnote">Verification runs offline on the original bytes. Signed declarations describe recorded claims about the asset.</p>
 </details>;
}
