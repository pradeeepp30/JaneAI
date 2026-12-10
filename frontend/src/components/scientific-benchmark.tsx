type Metric = {task:string; cohort:string; model:string; accepted:number; requested:number; unsupported:number; score_only:number; failed:number; abstained:number; auroc:number|null; tp:number; fp:number; tn:number; fn:number};
type Curve = {model:string; cohort:string; task:string; fpr:number[]; tpr:number[]; precision:number[]; recall:number[]};
export type ScientificRun = {id:string; samples:number; worker_runs:number; boundary:string; rows:Metric[]; curves?:Curve[];
  archival_calibration?:{n:number;cohort:string;metrics:Record<string,{brier:number;ece:number;nll:number;bins:{n:number;p:number;observed:number}[]}>};
  cost?:{task:string;model:string;n:number;median_seconds:number;peak_bytes:number|null}[];
  robustness?:{model:string;variant:string;pairs:number;decision_flips:number;abstention_changes:number;mean_abs_delta:number|null}[];
  archival_spatial?:{model:string;cohort:string;label:number;requested:number;masks_with_iou:number;unsupported:number;mean_iou:number|null;false_positive_area:number|null}[]};

const num=(value:number|null)=>value===null?'—':value.toFixed(3);

function Grid({columns,rows}:{columns:string[];rows:(string|number)[][]}){
  return <div style={{overflowX:'auto'}}><table><thead><tr>{columns.map(s=><th key={s} scope="col">{s}</th>)}</tr></thead>
    <tbody>{rows.map((row,i)=><tr key={i}>{row.map((v,j)=><td key={j}>{v}</td>)}</tr>)}</tbody></table></div>;
}

function CurvePlot({x,y,label}:{x:number[];y:number[];label:string}){
  const points=x.map((v,i)=>`${30+v*140},${150-y[i]*130}`).join(' ');
  return <figure style={{display:'inline-block',margin:8}}><figcaption>{label}</figcaption>
    <svg viewBox="0 0 180 174" width="180" role="img" aria-label={label}>
      <path d="M30 20V150H170" fill="none" stroke="currentColor"/><polyline points={points} fill="none" stroke="currentColor" strokeWidth="2"/>
      <g fill="currentColor" fontSize="10"><text x="14" y="23">1</text><text x="23" y="164">0</text><text x="165" y="164">1</text></g>
    </svg></figure>;
}

export function ScientificBenchmark({run:s}:{run:ScientificRun}){
 return <details><summary>{s.samples} research images · {s.worker_runs} worker runs · {s.id.slice(0,12)}</summary>
  <p>{s.boundary} The decision counts use original inputs. Score-only models have no standalone decision rule.</p>
  <Grid columns={['Task','Cohort','Model or policy','Decided / requested','TP / FN / FP / TN','Abstained','Unsupported','Failed','Score only','AUROC']}
   rows={s.rows.map(r=>[r.task,r.cohort,r.model,`${r.accepted} / ${r.requested}`,`${r.tp} / ${r.fn} / ${r.fp} / ${r.tn}`,r.abstained,r.unsupported,r.failed,r.score_only,num(r.auroc)])}/>
  {s.curves?.length ? <details><summary>ROC and precision–recall curves</summary>{s.curves.map(c=><details key={c.task+c.cohort+c.model}><summary>{c.cohort} · {c.model}</summary>
      <CurvePlot x={c.fpr} y={c.tpr} label="ROC · false-positive rate × recall"/><CurvePlot x={c.recall} y={c.precision} label="PR · recall × precision"/></details>)}</details>:null}
  {s.archival_calibration && <details><summary>Archived face calibration · {s.archival_calibration.n} frames</summary>
    <p>{s.archival_calibration.cohort}</p>{Object.entries(s.archival_calibration.metrics).map(([name,m])=><details key={name}><summary>{name} · Brier {num(m.brier)} · ECE {num(m.ece)}</summary>
      <CurvePlot x={m.bins.map(b=>b.p)} y={m.bins.map(b=>b.observed)} label="Mean forecast × observed frequency"/>
      <Grid columns={['Bin size','Mean forecast','Observed frequency']} rows={m.bins.map(b=>[b.n,num(b.p),num(b.observed)])}/></details>)}</details>}
  {s.cost?.length ? <details><summary>Inference cost on decided originals</summary><Grid columns={['Task','Detector','N','Median s','Peak allocated MiB']} rows={s.cost.map(r=>[r.task,r.model,r.n,num(r.median_seconds),r.peak_bytes===null?'—':(r.peak_bytes/1048576).toFixed(0)])}/></details>:null}
  {s.robustness?.length ? <details><summary>Paired origin robustness</summary><Grid columns={['Detector','Variant','Pairs','Decision flips','Abstention changes','Mean absolute score shift']} rows={s.robustness.map(r=>[r.model,r.variant,r.pairs,r.decision_flips,r.abstention_changes,num(r.mean_abs_delta)])}/></details>:null}
  {s.archival_spatial?.length ? <details><summary>Archived Phase 3 map re-evaluation</summary><Grid columns={['Detector','Cohort','Label','Requested','Defined IoU','Unsupported','Mean IoU','Mean false-positive area']} rows={s.archival_spatial.map(r=>[r.model,r.cohort,r.label,r.requested,r.masks_with_iou,r.unsupported,num(r.mean_iou),num(r.false_positive_area)])}/></details>:null}
 </details>;
}
