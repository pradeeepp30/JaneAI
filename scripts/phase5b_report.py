"""Render measured stage results into the report and a standalone research figure."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scripts.phase5b_controls import OUT,ROOT


def read(filename):
    return json.loads((OUT/filename).read_text(encoding="utf8"))


def main():
    s=read("baseline-summary.json")
    spatial=read("spatial-summary.json")
    factors=read("paired-factors.json")
    policies=spatial["policies"]["paired_jpeg"]
    arms=list(s["arms"])
    fig,axes=plt.subplots(1,2,figsize=(11,4.7),layout="constrained")
    xx=np.arange(len(arms))
    divided=lambda rec,num,den:rec[num]/rec[den]
    fitted=[s["arms"][arm]["fitted"] for arm in arms]
    axes[0].bar(xx-.16,[divided(r,"positive_flags","positive") for r in fitted],.32,label="Edited images flagged",color="#305775")
    axes[0].bar(xx+.16,[divided(r,"benign_flags","negative") for r in fitted],.32,label="Benign images flagged",color="#bc7737")
    axes[0].set(xticks=xx,xticklabels=["Publisher files","500 px JPEG","1024 px PNG"],ylim=(0,1.05),
                ylabel="Fraction of 17 source families",title="Frozen integrity review flag")
    axes[0].legend(loc="upper left",fontsize=8)
    names=list(policies)
    axes[1].barh(np.arange(len(names))-.17,[policies[n]["iou"] for n in names],height=.34,label="Edited mean IoU",color="#305775")
    axes[1].barh(np.arange(len(names))+.17,[policies[n]["highlighted"] for n in names],height=.34,label="Benign highlighted fraction",color="#bc7737")
    axes[1].set(yticks=np.arange(len(names)),yticklabels=[n.replace("_"," ") for n in names],title="Historical common JPEGs")
    axes[1].legend(fontsize=8)
    for ax in axes:
        ax.spines[["top","right"]].set_visible(False)
    fig.savefig(OUT/"development-results.png",dpi=150)
    plt.close(fig)
    out=["## Measured development results","",
         "The table uses one first-turn source and one DALL-E 2 edit from each of 17 families per condition. Flags count the frozen fitted local review decision. AP is average precision. AUROC and AP use the continuous local review margin. Coverage counts completed fitted decisions. The independent image-integrity dimension is recorded separately.","",
         "| Worker condition | Edited flags | Benign flags | Coverage | AUROC | AP | Edit scored above its source |",
         "|---|---:|---:|---:|---:|---:|---:|"]
    for arm,r in zip(arms,fitted):
        out.append(f"| {arm} | {r['positive_flags']}/{r['positive']} | {r['benign_flags']}/{r['negative']} | {r['decided']}/{r['n']} | {r['auroc']:.3f} | {r['ap']:.3f} | {r['edit_score_above_source']}/{r['paired_families']} |")
    out+=["","![Measured development outcomes](research/phase5b1/v1/development-results.png)","",
          "| Worker condition | Integrity decisions / eligible | Integrity flags, edits / controls | CAT-Net map status | Size-only AUROC |",
          "|---|---:|---|---|---:|"]
    for arm,v in s["arms"].items():
        r=v["integrity"]
        out.append(f"| {arm} | {r['decided']}/{r['n']} | {r['positive_flags']}/{r['positive']} edits, {r['benign_flags']}/{r['negative']} controls | {v['catnet']} | {v['bytes_only_auc']:.3f} |")
    out+=["","The size diagnostic ranks larger files as edited. AUROC below 0.5 indicates reversed ordering. Native dimensions and EXIF presence alone separate these two labels perfectly on this cohort. No result here establishes that a particular model read EXIF.","",
          "| Model, matched 500 JPEG | Edited flags / 17 | Benign flags / 17 | AUROC | AP |",
          "|---|---:|---:|---:|---:|"]
    for name in ["TruFor","FUSED OpenSDID","FUSED So-Fake","DetectiveSAM newer-editor release"]:
        r=s["arms"]["500_jpeg"][name]
        out.append(f"| {name} | {r['positive_flags']} | {r['benign_flags']} | {r['auroc']:.3f} | {r['ap']:.3f} |")
    out+=["","The machine-readable summary includes each specialist under every worker condition, both global-origin model outputs, origin abstentions, execution states, paired counts and unscored inputs. The cohort contains partial edits and camera-derived sources. A global generation score has no fully generated positive reference here. CAT-Net returns JPEG localization without a standalone image-level decision. [Worker summary](research/phase5b1/v1/baseline-summary.json)","",
          "### Controlled factor effects","",
          "Mean paired changes below are differences in the normalized review margin. Each comparison changes a specified processing factor and retains the same 17 content families. Bootstrap intervals describe variation across these development families. The results do not establish effects for other editors or camera pipelines.","",
          "| Role and contrast | Mean paired change | Family resample interval | Flags gained / lost |","|---|---:|---:|---:|"]
    for name,r in factors["effects"].items():
        lo,hi=r["descriptive_resample_interval"]
        out.append(f"| {name} | {r['mean_margin_difference']:+.3f} | {lo:+.3f} to {hi:+.3f} | {r['flags_added']} / {r['flags_lost']} |")
    out+=["","Operation counts use the requested instruction. Some groups have one image. Full per-family margins and counts by operation are available for inspection. [Paired contrasts and operation strata](research/phase5b1/v1/paired-factors.json)","",
          "### CPU spatial comparison","",
          "| Policy | Edits / controls | Mean IoU | Dice | Pixel recall | Benign area highlighted | False regions per control |","|---|---:|---:|---:|---:|---:|---:|"]
    for name,r in policies.items():
        out.append(f"| {name} | {r['edited']} / {r['controls']} | {r['iou']:.3f} | {r['dice']:.3f} | {r['recall']:.3f} | {r['highlighted']:.2%} | {r['false_regions']:.2f} |")
    out+=["",f"The two binary masks disagree on {spatial['mean_disagreement']:.2%} of pixels on average across {spatial['paired_maps']} common JPEGs. Union admits single-model pixels and increases both recall and benign highlighted area. Requiring support somewhere in each connected component retains more evidence than strict pixel intersection. These comparisons use consumed historical references. The remaining 18 inputs are unsupported by CAT-Net. Eligible single-stream results are in the [spatial summary](research/phase5b1/v1/spatial-summary.json).","",
          "### Hardware and verification",""]
    p=s["performance"]
    out.append(f"The i5-12450H workstation reported 16,831,897,600 bytes of system RAM and an RTX 3050 Laptop GPU with 4,096 MiB and driver 610.91. Across {p['n']} serialized deep-worker calls, recorded time totaled {p['seconds_total']:.1f} s. Median was {p['seconds_median']:.2f} s and p95 was {p['seconds_p95']:.2f} s. Peak allocated/reserved GPU memory was {p['peak_allocated_bytes']/2**30:.2f}/{p['peak_reserved_bytes']/2**30:.2f} GiB. Largest sampled end-of-call RSS was {p['largest_sampled_rss']/2**30:.2f} GiB. Timings include cold and warm local cache conditions and varying workstation load.")
    for name in ["trufor","sota_top","fused_opensdi","fused_sofake"]:
        values=list(read("factor-"+name+".json")["rows"].values())
        peak=max(r["peak_allocated_bytes"] for r in values)
        delta=next(r["worker_reference_absolute_delta"] for r in values if "worker_reference_absolute_delta" in r)
        out.append(f"- {name} measured a maximum {peak/2**30:.2f} GiB allocated during isolated forwards. Reference score absolute difference from the worker was {delta:.3g}.")
    checks=read("control-verification.json")
    workers={(r["family"],r["role"],r["arm"]):r for r in
             (json.loads(p.read_text()) for p in (OUT/"worker").glob("*.json"))}
    contrasts=[]
    for family in sorted({k[0] for k in workers}):
        native=workers[family,"edit","native"]
        matched=workers[family,"edit","1024_png"]
        if native["local"]["status"]=="completed" and matched["local"]["status"]=="completed":
            contrasts.append(abs(native["local"]["score"]-matched["local"]["score"]))
    out+=["","### Byte and metadata checks","",
          f"Re-encoding all {checks['derivations_reencoded']} derived assignments reproduced their saved bytes. Every matched JPEG in each size condition shared one quantization-table set and 4:2:0 sampling. Every 1024 PNG edit retained exactly the native edit's decoded RGB. Among {len(contrasts)} comparable edit pairs, the maximum absolute change in the fitted review margin after PNG re-encoding and EXIF removal was {max(contrasts):.8g}. This observation applies to the measured margin and these files. [Control verification](research/phase5b1/v1/control-verification.json)"]
    target=ROOT/"PHASE_5B_STAGE1_REPORT.md"
    body=target.read_text(encoding="utf-8-sig").split("\n## Measured development results")[0]
    target.write_text(body.rstrip()+"\n\n"+"\n".join(out)+"\n",encoding="utf8")

if __name__=="__main__":
    main()
