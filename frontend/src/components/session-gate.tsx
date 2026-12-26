'use client';
import {useEffect, useState, type ReactNode, type FormEvent} from 'react';
import {SystemHealth} from './system-health';
import {LockKeyhole} from 'lucide-react';
import {useAppearance} from './workstation-shell';

type Account={username:string;tenant:string;role:string};
export function SessionGate({children}:{children:ReactNode}){
  useAppearance();
  const [user,setUser]=useState<Account|null>();
  const [message,setMessage]=useState('');
  const [busy,setBusy]=useState(false);
  useEffect(()=>{
    let active=true;
    const channel=typeof BroadcastChannel==='function'?new BroadcastChannel('jane-auth'):null;
    const refresh=async()=>{
      try{
        const response=await fetch('/api/auth/session',{cache:'no-store'});
        const account=response.ok?await response.json():null;
        if(!active)return;
        if(user && (account?.username!==user.username || account?.tenant!==user.tenant)) {
          window.location.reload();
          return;
        }
        if(!user)setUser(account);
      }catch{
        if(active){setUser(null);setMessage('Local API unavailable. Check the workstation service.');}
      }
    };
    const logout=async()=>{
      try{
        const response=await fetch('/api/auth/logout',{method:'POST'});
        if(!response.ok)throw new Error();
        channel?.postMessage('reset');
        window.location.reload();
      }catch{setUser(null);setMessage('Sign-out could not be confirmed. Close this browser and revoke the session locally.');}
    };
    if(channel) channel.onmessage=()=>window.location.reload();
    if(user===undefined)void refresh();
    const timer=user?window.setInterval(refresh,15000):undefined;
    if(user)window.addEventListener('focus',refresh);
    const expire=()=>{setUser(null);setMessage('Session ended. Sign in again.');};
    window.addEventListener('jane-expired',expire);
    window.addEventListener('jane-logout',logout);
    return ()=>{
      active=false;
      channel?.close();
      window.clearInterval(timer);
      window.removeEventListener('focus',refresh);
      window.removeEventListener('jane-expired',expire);
      window.removeEventListener('jane-logout',logout);
    };
  },[user]);
  async function signIn(event:FormEvent<HTMLFormElement>){
    event.preventDefault();
    const form=event.currentTarget;
    const fields=new FormData(form);
    setBusy(true);setMessage('');
    try{
      const response=await fetch('/api/auth/login',{method:'POST',headers:{'Content-Type':'application/json'},
        body:JSON.stringify(Object.fromEntries(fields))});
      if(!response.ok){
        setMessage(response.status===429?'Too many attempts. Wait one minute.':response.status===401?'Invalid username or password.':'Sign-in unavailable. Check the local API.');
        return;
      }
      setUser(await response.json());
      if(typeof BroadcastChannel==='function'){
        const channel=new BroadcastChannel('jane-auth');channel.postMessage('reset');channel.close();
      }
    }catch{setMessage('Local API unavailable.');}
    finally{form.reset();setBusy(false);}
  }
  if(user)return <>{children}</>;
  return <main className="session-screen"><form onSubmit={signIn}>
    <strong><LockKeyhole size={20}/> JANE AI / LOCAL WORKSTATION</strong>
    {user===undefined?<p role="status">Checking session…</p>:<>
      <h1>Investigator sign-in</h1>
      <label>Username<input name="username" autoComplete="username" required maxLength={40}/></label>
      <label>Password<input name="password" type="password" autoComplete="current-password" required maxLength={256}/></label>
      {message&&<p role="alert">{message}</p>}
      <button disabled={busy}>{busy?'Signing in…':'Sign in'}</button>
      <small>First time on Windows? Double-click Create JANE Account.cmd in the project folder, then sign in here.</small>
    </>}
  </form></main>;
}

type RetainedJob={id:string;filename:string;phase:string;status:string};
export function AccountPanel(){
  const [account,setAccount]=useState<Account>();
  const [jobs,setJobs]=useState<RetainedJob[]>([]);
  const [message,setMessage]=useState('');
  useEffect(()=>{
    void (async()=>{
      try{
        const user=await fetch('/api/auth/session',{cache:'no-store'});
        if(!user.ok)throw new Error();
        const data:Account=await user.json();
        setAccount(data);
        if(data.role!=='viewer'){
          const list=await fetch('/api/jobs',{cache:'no-store'});
          if(!list.ok)throw new Error();
          setJobs(await list.json());
        }
      }catch{setMessage('Could not load session details.');}
    })();
  },[]);
  async function release(job:RetainedJob){
    if(!window.confirm('Cancel and clear this temporary analysis? Saved case records will remain.'))return;
    try{
      const response=await fetch('/api/jobs/'+job.id,{method:'DELETE'});
      if(!response.ok && response.status!==404)throw new Error();
      setJobs(list=>list.filter(item=>item.id!==job.id));
      setMessage('Temporary job cleared.');
    }catch{setMessage('Could not clear this job.');}
  }
  return <section className="session-account" aria-label="Session">
    {account&&<p><b>{account.username}</b> / {account.tenant} / {account.role}</p>}
    <button onClick={()=>window.dispatchEvent(new Event('jane-logout'))}>Sign out</button>
    {account?.role==='admin'&&<SystemHealth/>}
    {jobs.length>0&&<details><summary>My retained jobs ({jobs.length}/4)</summary>
      {jobs.map(job=><div key={job.id}><span>{job.filename} / {job.phase}</span><button onClick={()=>release(job)}>Clear</button></div>)}
    </details>}
    <span role="status">{message}</span>
  </section>;
}
