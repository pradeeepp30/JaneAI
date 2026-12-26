import { spawn } from 'node:child_process';
import { existsSync } from 'node:fs';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const root=resolve(fileURLToPath(new URL('..',import.meta.url)));
const windows=process.platform==='win32';
const production=process.argv.includes('--production');
const python=process.env.DETECTOR_PYTHON || resolve(root,windows?'.venv/Scripts/python.exe':'.venv/bin/python');
if(!existsSync(python)){console.error('Create .venv and install requirements-api.txt first. See README.');process.exit(1);}
if(production&&!existsSync(resolve(root,'frontend/.next/BUILD_ID'))){console.error('Run npm --prefix frontend run build before production startup.');process.exit(1);}
const children=[];
function launch(command,args,cwd){const child=spawn(command,args,{cwd,stdio:'inherit',shell:false,env:{...process.env,NEXT_TELEMETRY_DISABLED:'1',OMP_NUM_THREADS:process.env.OMP_NUM_THREADS||'4',MKL_NUM_THREADS:process.env.MKL_NUM_THREADS||'4'}});children.push(child);child.on('error',error=>{console.error(error);stop(1);});child.on('exit',code=>{if(!stopping)stop(code||0);});}
let stopping=false;
function stop(code=0){if(stopping)return;stopping=true;for(const child of children){if(windows)spawn('taskkill',['/pid',String(child.pid),'/T','/F'],{stdio:'ignore'});else child.kill('SIGTERM');}setTimeout(()=>process.exit(code),500);}
process.on('SIGINT',()=>stop());process.on('SIGTERM',()=>stop());
launch(python,['-m','uvicorn','deploy.observed:app','--no-access-log','--no-proxy-headers','--host','127.0.0.1','--port','8000'],root);
const readyDeadline=Date.now()+90_000;
let apiReady=false;
while(!stopping&&Date.now()<readyDeadline){
  try{const response=await fetch('http://127.0.0.1:8000/health',{signal:AbortSignal.timeout(1500)});if(response.ok){apiReady=true;break;}}catch{}
  await new Promise(resolve=>setTimeout(resolve,500));
}
if(!apiReady){console.error('The inference API did not become ready on port 8000.');stop(1);}
else if(!stopping){
launch(process.execPath,[resolve(root,'frontend/node_modules/next/dist/bin/next'),production?'start':'dev','--hostname','127.0.0.1'],resolve(root,'frontend'));
}
