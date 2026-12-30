export type Model = {name:string; source:string; revision?:string; cached?:boolean; parameters?:number|null; weight_bytes?:number|null; architecture:string; enabled:boolean; available:boolean; loaded:boolean; weight:number; description?:string; paper_url?:string};
export type Settings = {models:string[]; fusion:string; threshold:number; uncertain_low:number; uncertain_high:number; frames:number; aggregation:string; full_image:boolean; mvssnet?:boolean; localizers?:('trufor'|'catnet')[]; localization_threshold?:number; native_tiles?:boolean; scan_mode?:'quick'|'deep'|'forensic'};
export type Face = {image:string; confidence:number|null; frame:number; timestamp:number; full_image:boolean; p_fake:number; verdict:string; models:Record<string,number>};
export type Calibration = {status:string;weights:Record<string,number>;calibrated_probabilities:Record<string,number>;missing_models:string[];dataset?:string;artifact_id?:string;limitations?:string[];method?:string;coefficients?:Record<string,number>;logit_contributions?:Record<string,number>};
export type Credentials = {
 manifest_presence?:string;asset_integrity?:string;signature_validity?:string;signer_trust?:string;reason?:string;
 certificate?:Record<string,string>;ingredients?:Record<string,string>[];warnings?:string[];
 status:string; message:string; signer?:string; signer_name?:string; claim_tools?:string[];
 actions?:{action?:string;when?:string;digitalSourceType?:string;tools:string[]}[]; validation_codes?:string[]
};
export type ImageProperties = {dhash?:string;bit_depth?:number|null;aspect_ratio?:number;has_alpha?:boolean;metadata_assessment?:ForensicEvidence['metadata'];phash?:string;xmp?:Record<string,string>;iptc?:Record<string,string>;declared_software?:string[];metadata_timeline?:{source:string;field:string;date:string;verified:boolean}[];credentials?:Credentials;source_attribution?:{status:string;message:string;reason?:string;family?:string;similarity?:number};filename:string;extension:string;size_bytes:number;sha256:string;format:string;mime_type:string|null;width:number;height:number;megapixels:number;color_mode:string;channels:number;has_transparency:boolean;frames:number;progressive:boolean;chroma_subsampling?:string;jpeg_quantization_mean:number|null;extension_matches_format:boolean|null;exif:Record<string,string>;embedded_text:Record<string,string>;gps_present:boolean|null;findings:{source:string;kind:string;value:string;message:string}[];warnings:string[];used_in_model_score:boolean;provenance:{status:string;c2pa_marker_found:boolean;message:string};limitations:string};
export type LocalEdits = {status:string;model?:string;message:string;score?:number|null;review_threshold?:number;review_required?:boolean;original?:string;anomaly_map?:string|null;reliability_map?:string|null;original_size?:number[];analyzed_size?:number[];map_size?:number[];resized?:boolean;label_mapping?:string;profile_id?:string;limitations:string;recovery?:string;used_in_ensemble_score?:boolean;primary_model?:string;review_policy?:string;branches?:Record<string,{score:number;threshold:number;review_required:boolean}>;detectors?:{name:string;score:number;coefficient:number;anomaly_map:string;overlay?:string;reliability_map?:string;analyzed_size:number[]}[];errors?:{model:string;error:string}[]};
export type ForensicMap = {artifact?:string;name:string;description:string;map?:string;overlay?:string;score?:number;measurements?:Record<string,number>};
export type MultiStreamAssessment = {
 classification:string; reason:string; editing_method:string; profile_id?:string;
 probabilities?:Record<string,number>; used_streams?:string[];
 streams:Record<string,{status:string;reason?:string;features?:Record<string,number>;credentials_status?:string}>;
 spatial_agreement?:{iou:number|null;both_pixels:number;trufor_only:number;catnet_only:number;threshold:number;map:string;semantics:string};
 localizations:Record<string,{artifacts?:Record<string,string>;raw_map?:string; reliability?:string; jpeg_coefficients?:{luminance_blocks:number;nonzero_quantized_ac_fraction:number};raw_regions?:{box:number[]}[]; description:string;heatmap:string;overlay:string;original_size:[number,number];
  regions:{box:[number,number,number,number];area_fraction:number;mean_response:number}[]}>;
};
export type ForensicEvidence = {timeline:{type:string;timestamp:string|null;timestamp_source:string;evidence_source:string;verification:'unverified_declaration'|'trusted_signed_claim'|'untrusted_signed_claim'|'local_record';details:Record<string,unknown>}[];metadata:{status:string;indicators:{id:string;source:string;description:string;observed:unknown;expected:string;priority:string;limitations:string}[]}};
export type DetectorResult = {name:string;architecture:string;specialization:string;predicted_class?:string|null;raw_score?:number|null;calibrated_probability?:number|null;inference_seconds?:number|null;checkpoint_revision?:string|null;device?:string|null;status:string;error?:string|null};
export type Result = {forensic_evidence?:ForensicEvidence;evidence?:{id:string;sha256:string;duplicate:boolean};performance?:Record<string,unknown>;detector_results?:DetectorResult[];assessment?:{origin:string;integrity:string;facial_integrity:string;provenance:string;reasons:string[]};detector_telemetry?:Record<string,{device:string;seconds:number;peak_bytes:number|null;fallback?:boolean}>;multistream_assessment?:MultiStreamAssessment;forensics?:{items:ForensicMap[];optional_models?:ForensicMap[];jpeg_error_level_available?:boolean;error?:string};hybrid_assessment?:{classification:string;reason:string;probabilities?:Record<string,number>};filename:string; media_type:string; p_fake:number; verdict:string; disagreement:number; models:Record<string,number>; labels:Record<string,string>; faces:Face[]; timeline:{time:number; frame:number; score:number|null}[]; duration:number|null; elapsed:number; options:Settings; errors:{model:string; error:string; replacements:string[]}[]; warnings?:string[];review_reasons?:string[];calibration?:Calibration;model_metadata?:Record<string,unknown>;input_scope?:Record<string,unknown>;review_policy_version?:string; aggregation_note:string;file_properties?:ImageProperties|null;local_edits?:LocalEdits};
export type Job = {phase?:string;id:string; filename:string; created:number; status:string; progress:number; error:string|null; result:Result|null; options?:Settings; events:{message:string; time:number; level:string}[]};
export async function api<T>(path:string, init?:RequestInit):Promise<T> {
  if(init?.method==='POST' && (path==='/jobs'||path.endsWith('/batches')||path.endsWith('/retry'))){
    const headers=new Headers(init.headers);
    if(!headers.has('idempotency-key'))headers.set('idempotency-key',crypto.randomUUID());
    init={...init,headers};
  }
  const response = await fetch(`/api${path}`, {...init, cache:'no-store'});
  if (response.status===401 && typeof window!=='undefined') window.dispatchEvent(new Event('jane-expired'));
  if (!response.ok) {
    let message = `Backend request failed (${response.status}). Check that the Python API is running.`;
    try { const body=await response.json(); message=typeof body.detail==='string'?body.detail:body.detail?.message||JSON.stringify(body.detail)||message; } catch {}
    throw new ApiError(message, response.status);
  }
  return response.json();
}
export class ApiError extends Error {
  constructor(message:string, public status:number) { super(message); this.name='ApiError'; }
}
export function explanationModels(result:Result, region:number):string[] {
  return Object.keys(result.faces[region]?.models||{}).filter(name=>
    (result.model_metadata?.[name] as {architecture?:string}|undefined)?.architecture!=='bfree');
}
export const defaults:Settings = {models:[], fusion:'weighted_vote', threshold:.5, uncertain_low:.4, uncertain_high:.6, frames:16, aggregation:'mean', full_image:true};
export function download(name:string, content:string, type='application/json') {
  const url=URL.createObjectURL(new Blob([content],{type})); const a=document.createElement('a'); a.href=url; a.download=name; a.click(); setTimeout(()=>URL.revokeObjectURL(url),1000);
}

export function reportCsv(result:Result):string {
  const quote=(value:unknown)=>`"${String(value??'').replaceAll('"','""')}"`;
  const rows:unknown[][]=[['model','raw_score','calibrated_score','effective_weight','ensemble_score','verdict','calibration_status','review_reasons','stack_coefficient','logit_contribution','filename','format','width','height','size_bytes','sha256','metadata_findings','local_edit_status','local_edit_score','local_edit_threshold','local_edit_review_required','local_edit_models','local_edit_profile']];
  for(const [name,score] of Object.entries(result.models))rows.push([name,score,result.calibration?.calibrated_probabilities[name],result.calibration?.weights[name],result.p_fake,result.verdict,result.calibration?.status,result.review_reasons?.join('; '),result.calibration?.coefficients?.[name],result.calibration?.logit_contributions?.[name],result.file_properties?.filename,result.file_properties?.format,result.file_properties?.width,result.file_properties?.height,result.file_properties?.size_bytes,result.file_properties?.sha256,result.file_properties?.findings.map(f=>f.message).join('; '),result.local_edits?.status,result.local_edits?.score,result.local_edits?.review_threshold,result.local_edits?.review_required,JSON.stringify(result.local_edits?.detectors?.map(m=>({name:m.name,score:m.score,coefficient:m.coefficient}))),result.local_edits?.profile_id ]);
  return rows.map(row=>row.map(quote).join(',')).join('\r\n');
}
