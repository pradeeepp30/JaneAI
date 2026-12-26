'use client';
import {useEffect,useState} from 'react';

type Value=number|null;
type Sample={cpu:Value;ram:Value;gpu:Value;vram:Value;vram_total:Value;temperature:Value;disk_free:number;rss:number;
  at:number;warnings:string[];cgroup:Record<string,Value>};
type Health={ready:boolean;queue:{depth:number;active:number;capacity:number};resources:Partial<Sample>;
  peaks:Record<string,number>;counters:Record<string,number>;failure_rate:Value;
  latency:Record<string,{n:number;mean:Value}>;available:Record<string,boolean>;
  detectors:Record<string,{status:string;load:Value;inference:Value}>;failures:{time:number;code:string}[]};
const fmt=(n:Value|undefined,unit='',scale=1)=> n==null?'Unavailable':(n/scale).toFixed(1)+unit;
const gib=(n?:Value)=>fmt(n,' GiB',2**30);

export function SystemHealth(){
  const [open,setOpen]=useState(false);
  const [data,setData]=useState<Health>();
  const [error,setError]=useState(false);
  useEffect(()=>{
    if(!open)return;
    const controller=new AbortController();
    let timer:number;
    async function refresh(){
      try{
        const reply=await fetch('/api/system/health',{cache:'no-store',signal:controller.signal});
        if(!reply.ok)throw new Error();
        const next:Health=await reply.json();
        if(!controller.signal.aborted){setData(next);setError(false);}
      }catch{if(!controller.signal.aborted){setData(undefined);setError(true);}}
      finally{if(!controller.signal.aborted)timer=window.setTimeout(refresh,15000);}
    }
    void refresh();
    return ()=>{controller.abort();window.clearTimeout(timer);};
  },[open]);
  const r=data?.resources;
  return <details className="system-health" onToggle={e=>setOpen(e.currentTarget.open)}>
    <summary>System Health</summary>
    {error?<p role="alert">Health service unavailable. Retrying.</p>:!data||!r?<p>Reading system health…</p>:<>
      <strong>API online / Worker {data.ready?'ready':'unavailable'}</strong>
      <p>{data.queue.active} active · {data.queue.depth} queued · capacity {data.queue.capacity}</p>
      <small>{r.at?'Sampled '+new Date(r.at*1000).toLocaleTimeString():'Waiting for first sample'}</small>
      {r.warnings?.map(w=><p role="alert" key={w}>Warning — {w}</p>)}
      <dl>{Object.entries({
        'CPU / RAM':fmt(r.cpu,'%')+' / '+fmt(r.ram,'%'),
        'API process':gib(r.rss),'Container RAM':gib(r.cgroup?.['memory.current'])+' / '+gib(r.cgroup?.['memory.max']),
        'GPU / temperature':fmt(r.gpu,'%')+' / '+fmt(r.temperature,' °C'),
        'VRAM':fmt(r.vram,' MiB')+' / '+fmt(r.vram_total,' MiB'),
        'Disk free':gib(r.disk_free),'Peak process RAM':gib(data.peaks.rss),
        'Cache hits / evictions':(data.counters.cache_hits??0)+' / '+(data.counters.evictions??0),
        'Failed or partial':data.failure_rate==null?'No runs':fmt(data.failure_rate*100,'%')
      }).map(([label,value])=><div key={label}><dt>{label}</dt><dd>{value}</dd></div>)}
      {Object.entries(data.latency).map(([label,v])=><div key={label}><dt>{label} mean ({v.n})</dt><dd>{fmt(v.mean,' s')}</dd></div>)}</dl>
      <h3>Detector files</h3>
      <ul>{Object.entries(data.available).map(([name,ok])=><li key={name}>{name} — {ok?'present':'missing'}</li>)}</ul>
      <h3>Latest executions</h3>
      {Object.keys(data.detectors).length===0&&<p>No detector runs yet.</p>}
      {Object.entries(data.detectors).map(([name,row])=><p key={name}>{name} — {row.status.replaceAll('_',' ')}<br/>
        <small>Load {fmt(row.load,' s')} · Inference {fmt(row.inference,' s')}</small></p>)}
      <h3>Recent operational events</h3>
      {!data.failures.length&&<p>No recorded incidents.</p>}
      {data.failures.map((item,i)=><p key={i}>{new Date(item.time*1000).toLocaleTimeString()} · {item.code.replaceAll('_',' ')}</p>)}
    </>}
  </details>;
}
