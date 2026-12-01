'use client';
import { type ImageProperties } from '@/lib/api';

const bytes=(value:number)=>value>=1048576?`${(value/1048576).toFixed(2)} MB`:`${(value/1024).toFixed(1)} KB`;
export function FileProperties({properties,expanded=false}:{properties?:ImageProperties|null;expanded?:boolean}) {
  if(!properties)return null;
  const rows:[string,string][]=[
    ['Filename',properties.filename],['File size',`${bytes(properties.size_bytes)} (${properties.size_bytes.toLocaleString()} bytes)`],
    ['Decoded format',`${properties.format} · ${properties.mime_type||'Unknown MIME'}`],
    ['Stored dimensions',`${properties.width.toLocaleString()} × ${properties.height.toLocaleString()} px · ${properties.megapixels} MP`],
    ['Color',`${properties.color_mode} · ${properties.channels} channels${properties.has_transparency?' · transparency':''}`],
    ['Frames',String(properties.frames)],
    ['Extension matches format',properties.extension_matches_format===null?'Unknown':properties.extension_matches_format?'Yes':'No'],
  ];
  if(properties.chroma_subsampling)rows.push(['JPEG sampling',properties.chroma_subsampling]);
  if(properties.jpeg_quantization_mean!==null)rows.push(['JPEG table mean',properties.jpeg_quantization_mean.toFixed(3)]);
  return <details className="file-properties" open={expanded||undefined} data-testid="file-properties">
    <summary>File properties · {properties.format} · {properties.width} × {properties.height}</summary>
    <dl className="run-summary">{rows.map(([label,value])=><div key={label}><dt>{label}</dt><dd>{value}</dd></div>)}</dl>
    <div className="label-detail"><strong>SHA-256</strong><code>{properties.sha256}</code></div>
    {properties.phash&&<div className="label-detail"><strong>Perceptual hash</strong><code>{properties.phash}</code></div>}
    {!!properties.declared_software?.length&&<p className="footnote">Declared software: {properties.declared_software.join(', ')}</p>}
    {(['iptc','xmp'] as const).map(group=>Object.keys(properties[group]??{}).length>0&&<details key={group}><summary>{group.toUpperCase()} declarations</summary>
      <dl className="run-summary">{Object.entries(properties[group]??{}).map(([key,value])=><div key={key}><dt>{key}</dt><dd>{value}</dd></div>)}</dl></details>)}
    {!!properties.metadata_timeline?.length&&<details><summary>Declared timestamps</summary><ol className="audit-sequence">{properties.metadata_timeline.map((item,index)=><li key={index}><time>{item.date}</time><p>{item.source} · {item.field} · unverified</p></li>)}</ol></details>}
    <h3>Filename and metadata clues</h3>
    {properties.findings.length?properties.findings.map((finding,index)=><p className="notice-text" key={index}>{finding.message}</p>):<p className="footnote">No recognized tool-name or AI-source declarations found. This does not establish authenticity.</p>}
    {Object.keys(properties.exif).length>0?<><h3>EXIF declarations</h3><dl className="run-summary">{Object.entries(properties.exif).map(([key,value])=><div key={key}><dt>{key.replaceAll('_',' ')}</dt><dd>{value}</dd></div>)}</dl></>:<p className="footnote">No selected camera or software EXIF fields were found.</p>}
    {Object.keys(properties.embedded_text).length>0&&<details><summary>Embedded text (unverified)</summary>{Object.entries(properties.embedded_text).map(([key,value])=><div className="label-detail" key={key}><strong>{key}</strong><code>{value}</code></div>)}</details>}
    <p className="footnote">{properties.provenance.message}</p>
    {properties.gps_present&&<p className="footnote">GPS metadata is present; coordinates are omitted.</p>}
    {properties.warnings.map((warning,index)=><p className="notice-text" key={index}>{warning}</p>)}
    <p className="footnote">{properties.limitations}</p>
  </details>;
}
