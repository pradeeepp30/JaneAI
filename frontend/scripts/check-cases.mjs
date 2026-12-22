/** Exercise Phase 4 through the production Next.js proxy and a temporary SQLite vault. */
import assert from 'node:assert/strict';
import { readFile, writeFile } from 'node:fs/promises';

const base = process.env.JANE_APP_URL ?? 'http://127.0.0.1:3000';
const source = process.argv[2];
const pdfOutput = process.argv[3];
assert(source, 'Pass a local PNG fixture path.');
const png = await readFile(source);
async function request(path, init) {
  const headers=new Headers(init?.headers);
  if(process.env.JANE_SMOKE_COOKIE)headers.set('cookie',process.env.JANE_SMOKE_COOKIE);
  const response = await fetch(base+'/api'+path, {...init,headers});
  assert(response.ok, path+' '+response.status+' '+(!response.ok?await response.text():''));
  return response;
}
const json = (method,body) => ({method,headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
const created = await request('/cases',json('POST',{title:'Phase 4 proxy smoke',investigator:'Local verification'})).then(r=>r.json());
const path = '/cases/'+created.case_id;
try {
  await request(path,json('PATCH',{status:'under_review'}));
  const found = await request('/cases?q=Phase%204&status=under_review').then(r=>r.json());
  assert(found.some(row=>row.case_id===created.case_id));
  const form = new FormData();
  form.append('files',new File([png],'sample.png',{type:'image/png'}));
  const evidence = await request(path+'/evidence',{method:'POST',body:form}).then(r=>r.json());
  const id = evidence.evidence_ids[0];
  const original = await request(path+'/evidence/'+id+'/original');
  assert.deepEqual(Buffer.from(await original.arrayBuffer()),png);
  await request(path+'/annotations',json('POST',{text:'Sample annotation',box:[0,0,4,4],evidence_id:id}));
  const options = await request('/models').then(r=>r.json());
  const models = options.models.filter(item=>item.available&&['bfree','dda'].includes(item.architecture)).map(item=>item.name);
  assert.equal(models.length,2);
  let batch = await request(path+'/batches',json('POST',{evidence_ids:[id],options:{models,scan_mode:'quick',fusion:'combined_vote'}})).then(r=>r.json());
  const deadline=Date.now()+90_000;
  while(!batch.finished&&Date.now()<deadline){
    await new Promise(resolve=>setTimeout(resolve,300));
    batch=await request(path+'/batches/'+batch.id).then(r=>r.json());
  }
  assert.equal(batch.counts.completed,1,JSON.stringify(batch));
  const run = await request(path+'/evidence/'+id+'/runs/'+batch.items[0].run_id).then(r=>r.json());
  assert.equal(Object.keys(run.result.models).length,2);
  const integrity = await request(path+'/verify',json('POST',{})).then(r=>r.json());
  assert.equal(integrity.audit_chain,'verified');
  assert(integrity.assets.every(item=>item.state==='verified'));
  const pdf = Buffer.from(await request(path+'/pdf').then(r=>r.arrayBuffer()));
  assert.equal(pdf.subarray(0,5).toString(),'%PDF-');
  if (pdfOutput) await writeFile(pdfOutput,pdf);
  const archive = await request(path+'/export').then(r=>r.text());
  const verified = await request('/cases/packages/verify',{method:'POST',headers:{'Content-Type':'application/json'},body:archive}).then(r=>r.json());
  assert.equal(verified.state,'verified');
  console.log('PASS: case lifecycle, original byte retrieval, annotations, genuine batch inference, integrity checks, PDF, and package verification through the production proxy.');
} finally {
  await request(path+'?confirm='+created.case_id,{method:'DELETE'});
}
