'use client';

import {useState} from 'react';
import cohorts from '@/lib/detector_scorecard.json';

export function DetectorScorecard() {
 const [index, setIndex] = useState(0);
 const cohort = cohorts[index];
 const rows = [...cohort.rows].sort((a, b) => a.missed/a.positives - b.missed/b.positives ||
   a.false_alarms/a.negatives - b.false_alarms/b.negatives);
 return <section className="panel local-edit-evidence">
  <div className="panel-heading"><h2>Detector scorecard</h2></div>
  <div className="panel-body">
   <label className="range-label">Benchmark cohort
    <select value={index} onChange={event=>setIndex(Number(event.target.value))}>
     {cohorts.map((entry,i)=><option key={entry.name} value={i}>{entry.name}</option>)}
    </select>
   </label>
   <p className="footnote">{cohort.protocol} Compare rows within a cohort, paying attention to both missed images and false alarms. Saved benchmarks reflect the checkpoint and protocol used at evaluation time.</p>
   <div className="table-scroll"><table>
    <thead><tr><th>Detector</th><th>Missed positives</th><th>False alarms</th><th>Cutoff</th></tr></thead>
    <tbody>{rows.map(row=><tr key={row.model}>
     <td>{row.model}</td><td>{row.missed} / {row.positives}</td><td>{row.false_alarms} / {row.negatives}</td>
     <td>{row.cutoff?.toPrecision(9) ?? 'Combined rules'}</td>
    </tr>)}</tbody>
   </table></div>
  </div>
 </section>;
}
