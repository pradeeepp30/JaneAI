'use client';
import { useEffect, useState } from 'react';
import { Activity, ScanLine, Layers3, FolderOpen, History, FlaskConical, Settings2, PanelLeftClose, PanelLeftOpen, Sun, Moon, ChevronRight, Command, Monitor, HardDrive } from 'lucide-react';

const destinations = [
 ['Overview','Overview',Activity],['Workspace','Image Analysis',ScanLine],['Batch','Batch Analysis',Layers3],['Cases','Investigations',FolderOpen],['History','Analysis History',History],['Benchmarks','Research',FlaskConical],['Settings','Settings',Settings2]
] as const;
const appearances = ['light', 'dark', 'system'] as const;
type Theme = typeof appearances[number];
type Mode = Exclude<Theme, 'system'>;

export function AppearanceSelector({theme,change}:{theme:Theme;change:(theme:Theme)=>void}){
 return <fieldset className="appearance-picker"><legend>Appearance</legend>
  {appearances.map(key=><label key={key}>
   <input type="radio" name="workstation-appearance" value={key} checked={theme===key} onChange={()=>change(key)}/>
   {key.charAt(0).toUpperCase()+key.slice(1)}
  </label>)}
 </fieldset>;
}
function readStorage(key:string):string|null{try{return typeof window!=='undefined'?window.localStorage.getItem(key):null;}catch{return null;}}
function writeStorage(key:string,value:string){try{if(typeof window!=='undefined')window.localStorage.setItem(key,value);}catch{}}
export function useAppearance(){
 const [theme,setTheme]=useState<Theme>('dark');
 const [systemMode,setSystemMode]=useState<Mode>('dark');
 useEffect(()=>{
  const media=window.matchMedia('(prefers-color-scheme: dark)');
  const sync=()=>setSystemMode(media.matches?'dark':'light');
  sync();
  media.addEventListener('change',sync);
  const saved=readStorage('jane-theme');
  const preference=saved?.replace(/^(warm|contrast)-/,'');
  if(preference==='light'||preference==='dark'||preference==='system'){
   setTheme(preference);
   if(saved!==preference)writeStorage('jane-theme',preference);
  }
  return ()=>media.removeEventListener('change',sync);
 },[]);
 const mode=theme==='system'?systemMode:theme;
 useEffect(()=>{document.documentElement.dataset.theme=mode;},[mode]);
 return {theme,mode,change:(t:Theme)=>{writeStorage('jane-theme',t);setTheme(t);}};
}
export function Mark(){return <svg viewBox="0 0 40 40" width="36" height="36" aria-hidden="true" fill="currentColor">{[0,60,120,180,240,300].map(a=><path key={a} transform={`rotate(${a} 20 20)`} d="M19.5 2 33 9.8 24.2 10 17.5 21 10.7 9.2Z"/>)}</svg>;}
type Props={view:string;title:string;online:boolean;device:string;theme:Theme;onTheme:()=>void;go:(s:string)=>void;commands:()=>void};
export function WorkstationShell({view,title,online,device,theme,onTheme,go,commands}:Props){
 const [compact,setCompact]=useState(false);
 useEffect(()=>setCompact(readStorage('jane-sidebar')==='compact'),[]);
 const toggle=()=>{writeStorage('jane-sidebar',compact?'wide':'compact');setCompact(!compact);};
 return <><a className="skip" href="#work-area">Skip to workspace</a><aside className={'station-rail'+(compact?' compact':'')}><div className="station-brand"><Mark/><div><b>JANE AI</b><small>FORENSIC WORKSTATION</small></div></div><nav aria-label="Main navigation">{destinations.map(([key,label,Icon])=><button type="button" key={key} title={label} aria-label={label} aria-current={view===key?'page':undefined} onClick={()=>go(key)}><Icon size={18}/><span>{label}</span></button>)}</nav><div className="rail-bottom"><button onClick={commands} aria-label="Search commands" title="Command menu (Ctrl or Command + K)"><Command size={17}/><span>Command menu</span><kbd>⌘ K</kbd></button><button onClick={toggle} aria-label={compact?'Expand sidebar':'Collapse sidebar'}>{compact?<PanelLeftOpen size={17}/>:<PanelLeftClose size={17}/>}<span>Collapse sidebar</span></button></div></aside>
 <header className="station-bar"><div className="crumb"><Monitor size={15}/><span>Workstation</span><ChevronRight size={13}/><strong>{title}</strong></div><div className="station-actions"><span role="status" className={'live '+(online?'on':'')}><HardDrive size={14}/>{online?'Connected / '+device.toUpperCase():device==='Connecting'?'Connecting':'Offline'}</span><button type="button" title="End session" onClick={()=>window.dispatchEvent(new Event('jane-logout'))}>Sign out</button><button className="icon-button" aria-label="Switch colour theme" onClick={onTheme}>{theme==='light'?<Moon size={17}/>:<Sun size={17}/>}</button></div></header></>;
}
