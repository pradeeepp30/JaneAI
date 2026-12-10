import type { Result } from '@/lib/api';

const streamNames:Record<string,string> = {
 global:'Whole-image synthesis', trufor:'TruFor', catnet:'CAT-Net v2',
 srm:'SRM model', agreement:'Local map overlap', provenance:'EXIF and Content Credentials',
};
const featureNames:Record<string,string> = {
 bfree:'B-Free response', dda:'DDA response', image_score:'Image-level response',
 top_patch_mean:'Top patch mean', max_response:'Maximum pixel response',
 active_area:'Area above display cutoff', largest_region:'Largest connected area',
 region_consistency:'Connected-region consistency', soft_overlap:'Spatial overlap',
};

export function ForensicEvidence({result}: {result: Result}) {
 const {forensics, multistream_assessment: fusion} = result;
 const assessment = fusion ?? result.hybrid_assessment;
 if (!forensics && !assessment) return null;
 return <section className="local-edit-evidence">
  {assessment && <><div className="section-heading"><h3>Hybrid assessment</h3><strong>{assessment.classification}</strong></div>
   <p>{assessment.reason}</p>
   {assessment.probabilities && <dl className="run-summary">{Object.entries(assessment.probabilities).map(([label,value])=>
    <div key={label}><dt>{label}</dt><dd>{(value*100).toFixed(1)}%</dd></div>)}</dl>}
  </>}
  {fusion && <details data-testid="multistream-evidence">
   <summary>Multi-stream evidence</summary>
   <p className="footnote">Local maps show model responses. Boxes mark connected regions at a raw display cutoff of 0.5. The editing method is {fusion.editing_method.toLowerCase()}.</p>
   {Object.entries(fusion.streams).map(([key,stream]) => {
    const localization = fusion.localizations[key];
    const selected = fusion.used_streams?.includes(key);
    return <details key={key}>
     <summary>{streamNames[key] ?? key} · {selected?'used in fusion':stream.status}</summary>
     {stream.reason && <p>{stream.reason}</p>}
     {stream.credentials_status && <p>Content Credentials · {stream.credentials_status.replaceAll('_',' ')}</p>}
     {stream.features && <dl className="run-summary">
      {Object.entries(stream.features).map(([name,value]) => <div key={name}>
       <dt>{featureNames[name] ?? name.replaceAll('_',' ')}</dt><dd>{value.toFixed(3)}</dd>
      </div>)}
     </dl>}
     {localization?.jpeg_coefficients&&<p>Source JPEG luminance blocks: {localization.jpeg_coefficients.luminance_blocks}. Nonzero quantized AC coefficients: {(100*localization.jpeg_coefficients.nonzero_quantized_ac_fraction).toFixed(1)}%.</p>}
     {localization?.artifacts&&Object.entries(localization.artifacts).map(([kind,path])=><a key={kind} className="secondary" href={'/api'+path} download>Download continuous {kind} (.npy)</a>)}
     {localization && <div className="local-edit-maps">
      <figure><img src={localization.heatmap} alt={(streamNames[key] ?? key)+' response map'}/><figcaption>Model response</figcaption></figure>
      <figure><div className="region-overlay">
       <img src={localization.overlay} alt={(streamNames[key] ?? key)+' heatmap on the original'}/>
       {localization.regions.map(({box:[x,y,right,bottom]},index) => {
        const [w,h] = localization.original_size;
        return <span key={index} aria-hidden="true" style={{left:`${x/w*100}%`,top:`${y/h*100}%`,width:`${(right-x)/w*100}%`,height:`${(bottom-y)/h*100}%`}}/>;
       })}
      </div><figcaption>Overlay · {localization.regions.length} displayed regions</figcaption></figure>
     </div>}
    </details>;
   })}
  </details>}
  {forensics && <details>
   <summary>Digital forensic measurements</summary>
   <p className="footnote">Review these traces alongside the model maps and Content Credentials. Texture, recompression, and benign edits can affect the measurements.</p>
   {forensics.error && <p>{forensics.error}</p>}
   {forensics.jpeg_error_level_available === false && <p>JPEG error level analysis requires a JPEG upload.</p>}
   {[...forensics.items, ...(forensics.optional_models ?? [])].map(item=><details key={item.name}>
    <summary>{item.name}</summary><p>{item.description}</p>
    {item.measurements && <dl className="run-summary">{Object.entries(item.measurements).map(([key,value])=>
     <div key={key}><dt>{key}</dt><dd>{Number.isInteger(value)?value:value.toPrecision(4)}</dd></div>)}</dl>}
    {item.score != null && <p>Raw model response {item.score.toFixed(4)}</p>}
    {item.artifact&&<a className="secondary" href={'/api'+item.artifact} download>Download tiled response (.npy)</a>}
    {item.map && <div className="local-edit-maps">
     <figure><img src={item.map} alt={item.name + ' map'}/><figcaption>Measurement map</figcaption></figure>
     {item.overlay && <figure><img src={item.overlay} alt={item.name + ' overlay'}/><figcaption>Overlay on image</figcaption></figure>}
    </div>}
   </details>)}
  </details>}
 </section>;
}
