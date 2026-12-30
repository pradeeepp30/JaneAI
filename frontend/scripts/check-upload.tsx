/** Exercise the actual upload UI against a running local API, without mocked predictions.
 * npm run test:upload -- path/to/image.png
 */
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { basename } from 'node:path';
import { JSDOM } from 'jsdom';
import type { Job } from '../src/lib/api';

async function main() {
  const imagePath=process.argv[2];
  assert(imagePath,'Pass an image fixture path. Start node scripts/dev.mjs first.');
  const base=process.env.JANE_APP_URL||'http://127.0.0.1:3000';
  const dom=new JSDOM('<!doctype html><html><body><div id="root"></div></body></html>',{url:base,pretendToBeVisual:true});
  for(const key of ['window','document','navigator','HTMLElement','HTMLInputElement','Element','Node','MutationObserver','getComputedStyle']){
    Object.defineProperty(globalThis,key,{configurable:true,value:(dom.window as unknown as Record<string,unknown>)[key]});
  }
  Object.defineProperty(globalThis,'IS_REACT_ACT_ENVIRONMENT',{value:true,configurable:true});
  dom.window.matchMedia=()=>({matches:true,media:'(prefers-reduced-motion: reduce)',onchange:null,addEventListener(){},removeEventListener(){},addListener(){},removeListener(){},dispatchEvent(){return true;}});
  globalThis.requestAnimationFrame=dom.window.requestAnimationFrame.bind(dom.window);
  globalThis.cancelAnimationFrame=dom.window.cancelAnimationFrame.bind(dom.window);
  const nativeFetch=globalThis.fetch;
  const originalFetch:typeof fetch=(input,init)=>{
    const headers=new Headers(init?.headers);
    if(process.env.JANE_SMOKE_COOKIE && new URL(String(input),base).origin===new URL(base).origin)
      headers.set('cookie',process.env.JANE_SMOKE_COOKIE);
    return nativeFetch(input,{...init,headers});
  };
  const created:string[]=[];
  globalThis.fetch=async(input,init)=>{
    const url=typeof input==='string'?new URL(input,base):input;
    const response=await originalFetch(url,init);
    if(init?.method==='POST'&&String(url).endsWith('/api/jobs')&&response.ok){created.push((await response.clone().json()).id);}
    return response;
  };
  const {act,createElement,StrictMode}=await import('react');
  const {createRoot}=await import('react-dom/client');
  const {default:Workspace}=await import('../src/app/page');
  const {displayVerdict}=await import('../src/components/case-summary');
  const root=createRoot(dom.window.document.getElementById('root')!);
  const waitFor=async(predicate:()=>boolean,label:string)=>{
    // WSL bind mounts can take several minutes to read cold checkpoints.
    const deadline=Date.now()+(process.env.JANE_SMOKE_COOKIE?420000:120000);
    while(Date.now()<deadline){
      if(predicate())return;
      await act(async()=>{await new Promise(resolve=>setTimeout(resolve,250));});
    }
    throw new Error(`Timed out: ${label}. UI: ${dom.window.document.body.textContent?.slice(-4000)}`);
  };
  try{
    await act(async()=>{root.render(createElement(StrictMode,null,createElement(Workspace)));});
    await waitFor(()=>!!dom.window.document.body.textContent?.includes('Connected /'),'backend connection');
    assert(dom.window.document.querySelector<HTMLInputElement>('input[type="checkbox"]')?.checked,'Automatic upload analysis should be enabled');
    const input=dom.window.document.querySelector<HTMLInputElement>('input[type="file"]')!;
    const image=new File([await readFile(imagePath)],basename(imagePath),{type:'image/png'});
    Object.defineProperty(input,'files',{configurable:true,value:[image]});
    await act(async()=>{input.dispatchEvent(new dom.window.Event('change',{bubbles:true}));});
    const settingsButton=dom.window.document.querySelector<HTMLButtonElement>('button[aria-label="Settings"]')!;
    await act(async()=>settingsButton.click());
    const choices=Array.from(dom.window.document.querySelectorAll<HTMLInputElement>('input[name="workstation-appearance"]'));
    assert.equal(choices.length,3);
    for(const choice of choices){
      await act(async()=>choice.click());
      assert.equal(dom.window.localStorage.getItem('jane-theme'),choice.value);
      const {theme}=dom.window.document.documentElement.dataset;
      assert.equal(theme,choice.value==='system'?'dark':choice.value);
      assert.equal(dom.window.document.querySelector('input[type="file"]'),input);
      assert.equal(input.files?.[0],image);
    }
    await act(async()=>dom.window.dispatchEvent(new dom.window.KeyboardEvent('keydown',{key:'Escape',bubbles:true})));
    await waitFor(()=>!!dom.window.document.querySelector('[data-testid="analysis-result"]'),'real result displayed after upload');
    assert.equal(created.length,1,'A file selection must submit exactly one job, including in StrictMode');
    const response=await originalFetch(`${base}/api/jobs/${created[0]}`);
    assert(response.ok);
    const {result}=await response.json() as Job;
    assert(result);
    const unresolved={...result,verdict:'Likely Fake',faces:[],hybrid_assessment:undefined,multistream_assessment:undefined};
    assert.equal(displayVerdict(unresolved),'Inconclusive.','The combined flag does not identify the manipulation type');
    assert.equal(displayVerdict({...unresolved,faces:[{...result.faces[0],full_image:false,verdict:'Likely Fake'}]}),'Likely edited / manipulated.');
    const properties=dom.window.document.querySelector<HTMLDetailsElement>('[data-testid="file-properties"]');
    assert(properties,'Original file properties must be displayed');
    assert(properties.textContent?.includes(basename(imagePath)));
    assert(properties.textContent?.includes('SHA-256'));
    assert(properties.textContent?.includes('Filenames and metadata are editable'));
    await act(async()=>properties.querySelector('summary')!.click());
    assert(properties.open,'File-property details should expand');
    assert(properties.querySelector('input[type="search"]'),'Metadata filter should render');
    assert(properties.querySelector('[aria-label="Copy Difference hash"]'),'dHash should be copyable');
    assert(dom.window.document.body.textContent?.includes('Provenance timeline'));
    assert(dom.window.document.body.textContent?.includes('Asset binding'));
    const evidenceResponse=await originalFetch(`${base}/api/jobs/${created[0]}/evidence`);
    assert(evidenceResponse.ok);
    const evidence=await evidenceResponse.json();
    assert.equal(evidence.fingerprints.sha256,result.file_properties?.sha256);
    const zoom=Array.from(dom.window.document.querySelectorAll('button')).find(element=>element.textContent==='Zoom in')!;
    await act(async()=>zoom.click());
    const viewport=dom.window.document.querySelector<HTMLElement>('.specimen-viewport')!;
    assert(viewport.querySelector('[data-zoomed="true"]'));
    let scroll:number[]=[];
    viewport.scrollBy=(x?:number|ScrollToOptions,y?:number)=>{if(typeof x==='number'&&y!==undefined)scroll=[x,y];};
    await act(async()=>viewport.dispatchEvent(new dom.window.KeyboardEvent('keydown',{key:'ArrowRight',bubbles:true})));
    assert.deepEqual(scroll,[36,0]);
    assert(dom.window.document.body.textContent?.includes('Model scores'));
    assert(dom.window.document.body.textContent?.includes('Content Credentials'));
    assert(dom.window.document.body.textContent?.includes('Generator attribution'));
    assert(dom.window.document.body.textContent?.includes('Hybrid assessment'));
    const fusion=dom.window.document.querySelector('[data-testid="multistream-evidence"]');
    assert(fusion?.textContent?.includes('Whole-image synthesis'));
    assert(fusion?.textContent?.includes('Top patch mean'));
    assert(result.multistream_assessment?.localizations.trufor.raw_map?.startsWith('data:image/png;base64,'));
    assert(result.multistream_assessment?.localizations.trufor.reliability?.startsWith('data:image/png;base64,'));
    const artifact=result.multistream_assessment?.localizations.trufor.artifacts?.anomaly;
    assert(artifact);
    const raster=await originalFetch(base+'/api'+artifact);
    assert(raster.ok);
    assert.equal(Buffer.from(await raster.arrayBuffer()).subarray(1,6).toString(),'NUMPY');
    assert(dom.window.document.body.textContent?.includes('Inspect selected raster'));
    assert(fusion?.querySelector('img[alt="TruFor heatmap on the original"]'));
    assert(dom.window.document.body.textContent?.includes('Digital forensic measurements'));
    assert(dom.window.document.body.textContent?.includes('SIFT copy-move'));
    const local=dom.window.document.querySelector('[data-testid="local-edit-evidence"]');
    assert(local?.textContent?.includes('Local editing check'));
    assert((local?.textContent?.includes('Review strength')||local?.textContent?.includes('Manipulation score')),'Actual local detector must complete');
    assert((local?.querySelectorAll('img').length||0)>=2,'Input and actual selected manipulation map must render');
    const selector=local?.querySelector('select');
    if(selector){
      assert(local?.textContent?.includes('Fitted coefficient'));
      await act(async()=>{selector.value='TruFor';selector.dispatchEvent(new dom.window.Event('change',{bubbles:true}));});
      assert(local?.querySelector('img[alt^="TruFor reliability map"]'),'TruFor must retain its genuine reliability map');
      assert(local?.querySelector('img[alt="TruFor manipulation overlay"]'),'The selected model must expose its overlay');
    }
    const reviewBox=dom.window.document.querySelector('.review-box');
    assert.equal(!!reviewBox,!!result.review_reasons?.length);
    if(reviewBox){
      assert(reviewBox.textContent?.includes('Manual review required'));
      for(const reason of result.review_reasons??[])assert(reviewBox.textContent?.includes(reason));
    }
    assert.equal(!!dom.window.document.querySelector('.region-grid')?.textContent?.includes('Full image'),
      result.faces.some(region=>region.full_image));
    assert(dom.window.document.body.textContent?.includes('Whole-image detectors check synthesis'));
    assert(!dom.window.document.body.textContent?.includes('Investigation agent'));
    const button=(text:string)=>Array.from(dom.window.document.querySelectorAll('button')).find(element=>element.getAttribute('aria-label')===text||element.textContent?.trim()===text);
    await act(async()=>button('Settings')!.click());
    assert(dom.window.document.querySelector('[role="dialog"][aria-label="Analysis settings"]'));
    assert(dom.window.document.body.textContent?.includes('TruFor and CAT-Net v2'));
    assert(dom.window.document.body.textContent?.includes('Fitted ensemble (exploratory)'));
    await act(async()=>dom.window.dispatchEvent(new dom.window.KeyboardEvent('keydown',{key:'Escape',bubbles:true})));
    await act(async()=>button('History')!.click());
    assert(dom.window.document.body.textContent?.includes(basename(imagePath)));
    await act(async()=>button(basename(imagePath))!.click());
    await act(async()=>button('Explanation')!.click());
    await act(async()=>button('Generate explanation')!.click());
    await waitFor(()=>!!dom.window.document.querySelector('img[alt="Grad-CAM heatmap"]'),'real explanation rendered');
    assert.equal(created.length,1,'Viewing history and explanations must not resubmit the upload');
    if(selector){
      await act(async()=>button('Models')!.click());
      assert(dom.window.document.body.textContent?.includes('FUSED So-Fake'));
      assert(dom.window.document.body.textContent?.includes('Local editing models'));
      assert(dom.window.document.body.textContent?.includes('Detector scorecard'));
      const cohort=Array.from(dom.window.document.querySelectorAll('select')).find(
        select=>Array.from(select.options).some(option=>option.text.includes('JPEG quality 50')),
      );
      assert(cohort,'Scorecard should offer a compression cohort');
      const compressed=Array.from(cohort.options).find(option=>option.text.includes('JPEG quality 50'))!;
      await act(async()=>{cohort.value=compressed.value;cohort.dispatchEvent(new dom.window.Event('change',{bubbles:true}));});
      assert(cohort.closest('section')?.textContent?.includes('False alarms'));
      assert(cohort.closest('section')?.textContent?.includes('Community Forensics'));
    }
    console.log('PASS: Automatic upload, fitted results, review reasons, settings, keyboard dismissal, history, and real Grad-CAM rendering. One job submitted.');
  }finally{
    await act(async()=>root.unmount());
    for(const id of created)await originalFetch(`${base}/api/jobs/${id}`,{method:'DELETE'});
    globalThis.fetch=nativeFetch;
    dom.window.close();
  }
}
main().catch(error=>{console.error(error);process.exitCode=1;});
