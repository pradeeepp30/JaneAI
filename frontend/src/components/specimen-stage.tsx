import { RasterLens } from './raster-lens';
import { useRef, useState } from 'react';
import type { Job, Result } from '@/lib/api';

const choices = ['Original', 'Tiles', 'ELA', 'Noise', 'Localisation', 'Copy-move'] as const;
type Layer = typeof choices[number];
type Props = {
 result: Result; originalUrl?:string; face: number; overlay: {overlay:string;method:string;target:string}|null;
 tab: string; onFrame: (index:number) => void;
};

export function SpecimenStage({result, originalUrl, face, overlay, tab, onFrame}: Props) {
 const [layer, setLayer] = useState<Layer>('Original');
 const [regionIndex,setRegionIndex]=useState(-1);
 const [localizer, setLocalizer] = useState('');
 const [reveal, setReveal] = useState(54);
 const [opacity, setOpacity] = useState(75);
 const [size, setSize] = useState<{src:string;ratio:number}>();
 const [zoom,setZoom]=useState(1),[comparison,setComparison]=useState('Split'),[boxes,setBoxes]=useState(true);
 const [pixel,setPixel]=useState<number[]>([]),[viewerError,setViewerError]=useState('');
 const frameRef=useRef<HTMLDivElement>(null);
 const drag=useRef<{x:number;y:number;left:number;top:number}|null>(null);
 const full = result.faces.find(region => region.full_image && region.frame === result.faces[face]?.frame);
 const region = result.faces[face];
 const video = result.media_type === 'video';
 const explanation = tab === 'Explanation';
 const base = explanation ? region?.image : video ? (full ?? region)?.image : originalUrl ?? result.local_edits?.original ?? full?.image ?? result.faces.find(item=>item.full_image)?.image;
 const forensic = [...result.forensics?.items ?? [], ...result.forensics?.optional_models ?? []];
 const findMap = (name:string) => forensic.find(item => item.name === name);
 const localizers:{name:string;src:string;description:string;mask?:string;boxes?:number[][];sourceSize?:number[]}[] = [
  ...Object.entries(result.multistream_assessment?.localizations ?? {}).map(([name, item]) => ({
   name: name === 'catnet' ? 'CAT-Net v2' : name === 'trufor' ? 'TruFor (reliability-weighted)' : name,
   src: item.overlay || item.heatmap, description: item.description, mask:item.heatmap,
   boxes:item.regions.map(region=>region.box), sourceSize:item.original_size,
  })),
  ...(result.multistream_assessment?.spatial_agreement?[{name:'Spatial agreement',src:result.multistream_assessment.spatial_agreement.map,description:'Threshold overlap: black neither, dark gray TruFor only, light gray CAT-Net only, white both. '+result.multistream_assessment.spatial_agreement.both_pixels+' pixels shared.'}]:[]),
  ...Object.entries(result.multistream_assessment?.localizations ?? {}).flatMap(([name,item])=>[
   ...(item.raw_map?[{name:name+' raw response',src:item.raw_map,mask:item.raw_map,boxes:item.raw_regions?.map(r=>r.box),sourceSize:item.original_size,description:'Learned localization. Boxes follow the selected raw-response threshold.'}]:[]),
   ...(item.reliability?[{name:name+' reliability',src:item.reliability,mask:item.reliability,description:'Model reliability for each location.'}]:[]),
  ]),
  ...result.local_edits?.detectors?.filter(item=>item.overlay || item.anomaly_map).map(item=>({
   name:item.name, src:item.overlay || item.anomaly_map, description:'Local editing detector response.', mask:item.anomaly_map,
  })) ?? [],
  ...(!result.local_edits?.detectors?.length && result.local_edits?.anomaly_map
      ? [{name:result.local_edits.model ?? 'Local edit model',src:result.local_edits.anomaly_map,description:'Local editing detector response.',mask:result.local_edits.anomaly_map}] : []),
  ...forensic.filter(item=>item.name==='MVSS-Net'&&item.map).map(item=>({
   name:item.name, src:item.overlay || item.map || '', description:item.description,mask:item.map,
  })),
 ];
 const independent = localizers.find(item => item.name === localizer) ?? localizers[0];
 const layers = {
  Tiles: findMap('TruFor native tiles'), ELA: findMap('JPEG error level'),
  Noise: findMap('Noise residual'), 'Copy-move': findMap('SIFT copy-move'),
 };
 const selectedMap = layer==='Original'||layer==='Localisation' ? undefined : layers[layer];
 const graphic = explanation ? overlay?.overlay : layer==='Localisation' ? independent?.src : selectedMap?.overlay ?? selectedMap?.map;
 const imageAlt = explanation && graphic ? `${overlay?.method} heatmap` : layer==='Original' ? 'Original specimen' : `${layer} layer`;
 const showLayers = !explanation && !video;
 const ratio = size?.src===base ? size?.ratio : undefined;
 return <section className="specimen-stage" aria-label="Specimen stage">
  <div className="section-label"><h2>Specimen</h2><span>{video && region ? `Frame ${region.frame} / ${region.timestamp.toFixed(2)} s` : result.file_properties ? `${result.file_properties.width} × ${result.file_properties.height} px` : result.media_type}</span></div>
  <figure>
   <div className="specimen-frame specimen-viewport" ref={frameRef} tabIndex={0} aria-label="Specimen viewport. Use arrow keys to pan when zoomed."
    onKeyDown={event=>{
     if(zoom<=1||event.target!==event.currentTarget)return;
     const direction:Record<string,[number,number]>={ArrowLeft:[-1,0],ArrowRight:[1,0],ArrowUp:[0,-1],ArrowDown:[0,1]};
     const delta=direction[event.key];
     if(delta){event.preventDefault();event.currentTarget.scrollBy(delta[0]*36,delta[1]*36);}
    }}
    onPointerDown={event=>{
     if(zoom<=1||event.button!==0||event.target instanceof HTMLInputElement||event.pointerType==='touch')return;
     const frame=event.currentTarget;
     drag.current={x:event.clientX,y:event.clientY,left:frame.scrollLeft,top:frame.scrollTop};
     frame.setPointerCapture?.(event.pointerId);
    }}
    onPointerMove={event=>{
     if(!drag.current)return;
     const {x,y,left,top}=drag.current;
     event.currentTarget.scrollTo(left+x-event.clientX,top+y-event.clientY);
    }}
    onLostPointerCapture={()=>{drag.current=null;}} onPointerUp={()=>{drag.current=null;}}
    onPointerCancel={()=>{drag.current=null;}} onPointerLeave={()=>setPixel([])}>
    {base ? <div className="specimen-image" data-zoomed={zoom>1} style={ratio?{width:`min(${zoom*100}%, ${zoom*ratio*(video?48:62)}vh, ${zoom*ratio*720}px)`}:undefined} onPointerMove={event=>{
      const img=event.currentTarget.querySelector('img');
      if(!img||!img.naturalWidth)return;
      const rect=img.getBoundingClientRect();
      setPixel([Math.min(img.naturalWidth-1,Math.max(0,Math.floor((event.clientX-rect.left)*img.naturalWidth/rect.width))),
        Math.min(img.naturalHeight-1,Math.max(0,Math.floor((event.clientY-rect.top)*img.naturalHeight/rect.height)))]);
     }}>
     <img className="specimen-original" src={base} alt={explanation?'Original analyzed region':video?'Sampled frame':'Original specimen'} onLoad={event=>{
      const image=event.currentTarget;
      if(image.naturalHeight) setSize({src:base,ratio:image.naturalWidth/image.naturalHeight});
     }}/>
     {graphic && comparison==='Split' && <>
      <img className="specimen-layer" src={graphic} alt={imageAlt} style={{opacity:opacity/100,clipPath:`inset(0 0 0 ${reveal}%)`}}/>
      <span className="reveal-marker" aria-hidden="true" style={{left:`${reveal}%`}}><span>‹ ›</span></span>
      <input className="reveal-input" type="range" aria-label="Reveal original versus selected layer" aria-valuetext={`${reveal}% original`} value={reveal} min="0" max="100" onChange={event=>setReveal(+event.target.value)}/>
     </>}
     {graphic&&layer==='Localisation'&&!explanation&&comparison==='Split'&&boxes&&independent?.sourceSize&&independent.boxes?.map(([x,y,right,bottom],i)=>{
      if(regionIndex>=0&&regionIndex!==i)return null;
      const [w,h]=independent.sourceSize!;
      return <span className="change-box" key={i} style={{left:`${x/w*100}%`,top:`${y/h*100}%`,width:`${(right-x)/w*100}%`,height:`${(bottom-y)/h*100}%`}}/>;
     })}
    </div> : <p className="muted">The analysis returned no full specimen image for this selection.</p>}
   </div>
   {graphic&&comparison==='Side by side'&&<div className="image-pair viewer-pair"><img src={base} alt="Original specimen"/><img src={graphic} alt={imageAlt} style={{opacity:opacity/100}}/></div>}
   <figcaption className="specimen-caption"><span>{explanation ? overlay?.target || 'Analyzed region' : video ? 'Sampled video frame' : layer==='Original' ? 'Original specimen' : independent && layer==='Localisation' ? independent.name : layer}</span>{pixel.length>0&&<span>Pixel {pixel.join(', ')}</span>}</figcaption>
  </figure>
  <div className="viewer-controls">
   <button className="secondary" type="button" disabled={!base||zoom<=1} onClick={()=>setZoom(level=>Math.max(1,level-.25))}>Zoom out</button>
   <button className="quiet mono" type="button" disabled={!base} onClick={()=>{setZoom(1);frameRef.current?.scrollTo(0,0);}} title="Reset zoom">{Math.round(zoom*100)}%</button>
   <button className="secondary" type="button" disabled={!base||zoom>=4} onClick={()=>setZoom(level=>Math.min(4,level+.25))}>Zoom in</button>
   <button className="secondary" type="button" disabled={!base} onClick={()=>{const active=document.fullscreenElement;if(active){void document.exitFullscreen();return;} if(!frameRef.current?.requestFullscreen){setViewerError('Fullscreen is unavailable in this browser.');return;}void frameRef.current.requestFullscreen().catch(()=>setViewerError('Fullscreen was blocked by this browser.'));}}>Fullscreen</button>
  </div>
  {base&&<RasterLens original={base} layer={graphic} opacity={opacity} point={pixel} label={explanation?'Explanatory saliency':layer==='Original'?'Original pixels':layer==='Localisation'?independent?.name??'Learned localization':'Heuristic '+layer}/>}
  {viewerError&&<p className="footnote" role="status">{viewerError}</p>}
  {showLayers&&<fieldset className="layer-field"><legend>Evidence layers</legend>
   <div className="layer-control" role="group" aria-label="Evidence layer">
    {choices.map(name=>{
     const enabled = name==='Original' || (name==='Localisation' ? !!localizers.length : !!(layers[name]?.map || layers[name]?.overlay));
     return <button type="button" key={name} aria-pressed={layer===name} disabled={!enabled} onClick={()=>setLayer(name)}>{name}</button>;
    })}
   </div>
  </fieldset>}
  {!explanation&&layer==='Localisation'&&localizers.length>1&&<label className="stage-select">Localisation model<select value={independent?.name} onChange={event=>{setLocalizer(event.target.value);setRegionIndex(-1);}}>{localizers.map(item=><option key={item.name}>{item.name}</option>)}</select></label>}
  {layer==='Localisation'&&!!independent?.boxes?.length&&<label>Inspect bounding region<select value={regionIndex} onChange={e=>{setRegionIndex(+e.target.value);setBoxes(true);}}><option value={-1}>All regions</option>{independent.boxes.map((box,i)=><option key={i} value={i}>Region {i+1} ({box.join(', ')})</option>)}</select></label>}
  {graphic&&<label className="opacity-control"><span>Layer opacity</span><input type="range" min="0" max="100" value={opacity} onChange={event=>setOpacity(+event.target.value)}/><span className="mono">{opacity}%</span></label>}
  {graphic&&<div className="viewer-controls"><label>Comparison<select value={comparison} onChange={event=>setComparison(event.target.value)}><option>Split</option><option>Side by side</option></select></label>
    {layer==='Localisation'&&independent?.mask&&<><label className="checkbox-label"><input type="checkbox" checked={boxes} onChange={event=>setBoxes(event.target.checked)}/>Region boxes</label><a className="secondary" href={independent.mask} download="JANE AI - model response.png">Download response map</a></>}
  </div>}
  {layer==='Localisation'&&result.local_edits?.reliability_map&&<details><summary>Model reliability map</summary><img className="case-preview" src={result.local_edits.reliability_map} alt="Local detector reliability"/><p className="footnote">Reliability describes model confidence in its response.</p></details>}
  {layer!=='Original'&&!explanation&&<p className="footnote">{layer==='Localisation'?independent?.description:selectedMap?.description}</p>}
  {video&&<Filmstrip result={result} selected={region?.frame} onFrame={onFrame}/>}
 </section>;
}

export function Filmstrip({result,selected,onFrame}:{result:Result;selected?:number;onFrame:(index:number)=>void}) {
 return <section className="filmstrip" aria-label="Sampled video timeline">
  <div className="section-label"><h2>Sampled frames</h2><span>{result.timeline.length} frames{result.duration!=null?` / ${result.duration.toFixed(1)} s`:''}</span></div>
  <ol>{result.timeline.map(item=>{
   const whole=result.faces.findIndex(face=>face.frame===item.frame && face.full_image);
   const index=whole>=0?whole:result.faces.findIndex(face=>face.frame===item.frame);
   return <li key={item.frame}><button disabled={index<0} aria-pressed={item.frame===selected} onClick={()=>onFrame(index)} aria-label={`Frame at ${item.time.toFixed(2)} seconds, ${item.score==null?'no score':`${(item.score*100).toFixed(1)} percent`}`}>
    {index>=0?<img src={result.faces[index].image} alt=""/>:<span className="missing-frame">No region</span>}
    <span className="frame-tick" data-tone={item.score==null?'missing':item.score<result.options.uncertain_low?'low':item.score>result.options.uncertain_high&&item.score>=result.options.threshold?'high':'review'} style={{width:`${(item.score??0)*100}%`}}/>
    <time>{item.time.toFixed(2)} s</time>
   </button></li>;
  })}</ol>
 </section>;
}

export function RunningSpecimen({job, preview, video}:{job:Job;preview?:string|null;video:boolean}) {
 const check = job.events.findLast(item=>/^(Running|Loading|Decoding|Checking|Tracing|Measuring|Collecting)/i.test(item.message));
 return <section aria-label="Specimen being analyzed">
  <div className="section-label"><h2>Specimen</h2><span>{job.status}</span></div>
  <div className="specimen-frame running-frame">
   {preview ? video?<video src={preview} muted playsInline preload="metadata"/>:<img src={preview} alt="Specimen being analyzed"/> : <p>Examining {job.filename}</p>}
   <span key={check?.time ?? job.created} className="scan-line" aria-hidden="true"/>
  </div>
  <p className="run-message mono" role="status">{job.events.at(-1)?.message ?? 'Waiting to start'} · {Math.round(job.progress*100)}%</p>
 </section>;
}
