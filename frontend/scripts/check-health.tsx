/** Render the real account panel using an ephemeral local integration session. */
import assert from 'node:assert/strict';
import {JSDOM} from 'jsdom';

async function test(){
  const base='http://127.0.0.1:3165';
  const cookie=process.env.JANE_SMOKE_COOKIE;
  assert(cookie);
  const dom=new JSDOM('<main></main>',{url:base,pretendToBeVisual:true});
  for(const key of ['window','document','navigator','HTMLElement','Element','Node','MutationObserver','getComputedStyle']){
    Object.defineProperty(globalThis,key,{value:Reflect.get(dom.window,key),configurable:true});
  }
  const original=globalThis.fetch;
  globalThis.fetch=(input,init)=>{
    const url=new URL(String(input),base);
    assert.equal(url.origin,base);
    return original(url,{...init,headers:{cookie}});
  };
  const {createRoot}=await import('react-dom/client');
  const {createElement}=await import('react');
  const {AccountPanel}=await import('../src/components/session-gate');
  const root=createRoot(document.querySelector('main')!);
  async function waitFor(predicate:()=>boolean){
    for(let n=0;n<100;n++){
      if(predicate())return;
      await new Promise(resolve=>setTimeout(resolve,100));
    }
    throw Error('Expected health panel state did not render');
  }
  try{
    root.render(createElement(AccountPanel));
    await waitFor(()=>!!document.querySelector('.session-account b'));
    const panel=document.querySelector<HTMLDetailsElement>('.system-health');
    if(process.argv[2]==='admin'){
      assert(panel);
      panel.querySelector('summary')!.click();
      await waitFor(()=>!!panel.textContent?.includes('API online / Worker ready'));
      assert(panel.textContent?.includes('OpenFake attribution'));
      assert(panel.textContent?.includes('Disk free'));
    }else assert.equal(panel,null);
  }finally{
    root.unmount();
    dom.window.close();
  }
}
test().catch(error=>{console.error(error);process.exitCode=1;});
