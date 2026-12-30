/** Exercise the actual viewer and summary with a completed nonfinal Deep Scan. */
import assert from 'node:assert/strict';
import { JSDOM } from 'jsdom';
import { act, createElement } from 'react';
import { createRoot } from 'react-dom/client';
import { CaseSummary } from '../src/components/case-summary';
import { SpecimenStage } from '../src/components/specimen-stage';
import type { Job, MultiStreamAssessment } from '../src/lib/api';

async function main() {
 const id=process.argv[2];
 assert(id,'Pass a completed photographic Deep Scan job with raw regions and no image-level edit flag.');
 const response=await fetch('http://127.0.0.1:3000/api/jobs/'+encodeURIComponent(id));
 assert(response.ok);
 const {result}=await response.json() as Job;
 assert(result?.assessment?.origin==='Photographic' && result.local_edits?.review_required===false);
 const dom=new JSDOM('<div id="root"></div>',{url:'http://localhost'});
 const doc=dom.window.document;
 for(const key of ['window','document','Image','HTMLInputElement'])Object.defineProperty(globalThis,key,{configurable:true,value:(dom.window as unknown as Record<string,unknown>)[key]});
 Object.assign(globalThis,{IS_REACT_ACT_ENVIRONMENT:true});
 const root=createRoot(doc.getElementById('root')!);
 try {
  await act(async()=>root.render(createElement('div',null,createElement(CaseSummary,{result}),createElement(SpecimenStage,{result,face:0,overlay:null,tab:'Overview',onFrame:()=>{}}))));
  const layer=Array.from(doc.querySelectorAll('button')).find(b=>b.textContent==='Localisation');
  assert(layer&&!layer.disabled);
  await act(async()=>layer.click());
  const select=doc.querySelector<HTMLSelectElement>('.stage-select select');
  assert(select);
  for(const name of ['trufor','catnet']){
   const artifact: MultiStreamAssessment['localizations'][string] | undefined = result.multistream_assessment?.localizations[name];
   assert(artifact?.raw_map && artifact.raw_regions?.length);
   await act(async()=>{select.value=name+' raw response';select.dispatchEvent(new dom.window.Event('change',{bubbles:true}));});
   assert.equal(doc.querySelector('img.specimen-layer')?.getAttribute('src'),artifact.raw_map);
   assert.equal(doc.querySelectorAll('.change-box').length,artifact.raw_regions.length);
  }
  console.log('Both raw map sources and region box counts matched the completed job. Headline:',doc.querySelector('h1')?.textContent);
  assert.equal(doc.querySelector('h1')?.textContent,'No image-level edit flag.');
  assert(doc.querySelector('.assessment p')?.textContent?.includes('Localisation'));
 } finally { await act(async()=>root.unmount());dom.window.close(); }
}
main().catch(e=>{console.error(e);process.exitCode=1;});
