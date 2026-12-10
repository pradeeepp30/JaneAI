'use client';

import { useEffect, useRef, useState } from 'react';

type Props = {original:string; layer?:string; label:string; opacity?:number; point?:number[]};

/** Inspect the same normalized rectangle in a source raster and its registered layer. */
export function RasterLens({original,layer,label,opacity=100,point}:Props) {
 const [open,setOpen]=useState(false);
 const [center,setCenter]=useState([0,0]);
 const [scale,setScale]=useState(3);
 const [images,setImages]=useState<HTMLImageElement[]>([]);
 const [error,setError]=useState('');
 const canvas=useRef<HTMLCanvasElement>(null);
 useEffect(()=>{
  let current=true;
  setImages([]);setError('');
  if(open){
   const load=(src:string)=>new Promise<HTMLImageElement>((resolve,reject)=>{
    const image=new Image();
    image.onload=()=>resolve(image);image.onerror=()=>reject(new Error('The selected raster could not be decoded.'));
    image.src=src;
   });
   Promise.all((layer?[original,layer]:[original]).map(load)).then(loaded=>{
    if(current)setImages(loaded);
   }).catch(()=>{if(current)setError('The selected raster could not be decoded.');});
  }
  return ()=>{current=false;};
 },[open,original,layer]);
 const width=images[0]?.naturalWidth??1,height=images[0]?.naturalHeight??1;
 const [x,y]=(point?.length===2?point:center).map((p,i)=>Math.max(0,Math.min((i?height:width)-1,Math.round(p))));
 useEffect(()=>{
  if(!images.length)return;
  const context=canvas.current?.getContext('2d');
  if(!context)return;
  const span=192/scale;
  context.clearRect(0,0,192,192);
  context.imageSmoothingEnabled=false;
  images.forEach((image,i)=>{
   context.globalAlpha=i?opacity/100:1;
   const rx=image.naturalWidth/width, ry=image.naturalHeight/height;
   context.drawImage(image,(x-span/2)*rx,(y-span/2)*ry,span*rx,span*ry,0,0,192,192);
  });
  context.globalAlpha=1;
 },[images,x,y,width,height,opacity,scale]);
 return <details onToggle={e=>setOpen(e.currentTarget.open)}><summary>Inspect selected raster</summary>
  {error&&<p role="alert">{error}</p>}
  {open&&<><p>{label}. Source pixel {x}, {y}.</p>
   {['X','Y'].map((name,i)=><label key={name}>{name} position<input type="number" min={0} max={(i?height:width)-1} value={center[i]} onChange={e=>setCenter(p=>p.map((v,j)=>i===j?Math.max(0,Math.min((i?height:width)-1,+e.target.value)):v))}/></label>)}
   <label>Lens magnification<input type="range" min={1} max={8} value={scale} onChange={e=>setScale(+e.target.value)}/>{scale}x</label>
   <canvas ref={canvas} width={192} height={192} role="img" aria-label={label+' magnified pixels'}/>
  </>}
 </details>;
}
