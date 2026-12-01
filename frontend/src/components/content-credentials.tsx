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
  {signer && <p><strong>Signer certificate</strong> {signer}</p>}
  {!!credentials.claim_tools?.length && <p><strong>Declared claim software</strong> {credentials.claim_tools.join(', ')}</p>}
  {!!credentials.actions?.length && <><h3>Recorded actions</h3><ol>
   {credentials.actions.map((entry,i)=><li key={i}>
    {[entry.action, entry.when, entry.digitalSourceType, ...entry.tools].filter(Boolean).join(' · ')}
   </li>)}
  </ol></>}
  {!!credentials.validation_codes?.length && <p className="footnote">{credentials.validation_codes.join(', ')}</p>}
  <p className="footnote">Verification uses the original file and runs offline. The signer attests to the recorded declarations.</p>
 </details>;
}
