"""Export measured mixed-task metrics and an honest cohort comparison."""
import html
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def main() -> None:
    root = Path("results/combined_evaluation")
    report = json.loads((root/"report.json").read_text())
    previous_faces = json.loads(Path("results/gpu_candidates/report.json").read_text())["test"]["original"]["robust_ensemble"]
    previous_probe = Path("results/external_probe/report.json")
    previous_synthetic = json.loads(previous_probe.read_text())["metrics"]["overall"]["robust_ensemble"] if previous_probe.exists() else None
    labels = {"face_manipulation": "Face manipulation", "synthetic_probe": "Generated images", "viral_images": "Viral web images"}
    baselines = {"face_manipulation": previous_faces}
    if previous_synthetic:baselines["synthetic_probe"] = previous_synthetic
    rows, blocks, scores = [], [], []
    for domain, label in labels.items():
        metrics = report["test"][domain]["combined"]
        scores.append(metrics["accuracy"]*100)
        bars = []
        if domain in baselines:
            value = baselines[domain]["accuracy"]*100
            bars.append(f'<div class="row"><span>Previous</span><div class="track"><i class="old" style="width:{value:.3f}%"></i></div><b>{value:.1f}%</b></div>')
        value = metrics["accuracy"]*100
        correct = sum(metrics["confusion_matrix"][i][i] for i in (0,1))
        bars.append(f'<div class="row"><span>New stack</span><div class="track"><i style="width:{value:.3f}%"></i></div><b>{value:.1f}%</b></div>')
        blocks.append(f'<section><h3>{label}</h3>{"".join(bars)}<p>{correct}/{metrics["n"]} correct · ROC-AUC {metrics["roc_auc"]:.4f} · false positives {metrics["confusion_matrix"][0][1]} · missed fakes {metrics["confusion_matrix"][1][0]}</p></section>')
        for model, entry in report["test"][domain].items():
            rows.append({"domain": domain, "model": model, **{key:value for key,value in entry.items() if not isinstance(value,list)}})
    pd.DataFrame(rows).to_csv(root/"metrics.csv", index=False)
    fig, ax = plt.subplots(figsize=(9,4.3), constrained_layout=True)
    ax.barh(list(labels.values()),scores,color="0.2")
    ax.set(xlim=(0,100),xlabel="Forced-decision accuracy (%)",title="Mixed-task GPU experiment; small public cohorts")
    ax.invert_yaxis()
    for i,value in enumerate(scores):ax.text(value-1,i,f"{value:.1f}%",ha="right",va="center",color="white")
    fig.savefig(root/"comparison.png",dpi=180)
    plt.close(fig)
    coefficients = ''.join(f'<tr><td>{html.escape(name)}</td><td>{entry["scope"]}</td><td>{entry["coefficient"]:.3f}</td></tr>' for name,entry in report['artifact']['models'].items())
    page = f'''<!doctype html><html><head><meta charset="utf-8"><style>
    *{{box-sizing:border-box}}body{{margin:0;font-family:var(--font-sans);color:var(--foreground)}}h2{{font-size:17px;margin:24px 0 16px}}h3{{font-size:14px;margin:0 0 8px}}p,li{{font-size:12px;color:var(--muted-foreground);line-height:1.6}}section{{padding:16px 0;border-bottom:1px solid var(--border)}}.row{{display:flex;align-items:center;gap:12px;height:28px;font-size:12px}}.row span{{width:78px;flex:none}}.row b{{font-weight:500;width:48px;text-align:right}}.track{{flex:1;height:9px;background:var(--secondary)}}i{{display:block;height:9px;background:var(--foreground)}}i.old{{background:var(--muted-foreground)}}table{{width:100%;border-collapse:collapse;font-size:11px}}th,td{{padding:12px 6px;border-bottom:1px solid var(--border);text-align:right}}th:first-child,td:first-child{{text-align:left}}ul{{padding-left:18px}}
    </style></head><body><p>RTX 3050 / CUDA · threshold 0.5 · real and fake images in every cohort · errors included.</p>
    <h2>Measured accuracy by task</h2>{''.join(blocks)}
    <h2>Learned evidence coefficients</h2><table><thead><tr><th>Detector</th><th>Scope</th><th>Coefficient</th></tr></thead><tbody>{coefficients}</tbody></table>
    <p>Nonnegative logistic stacking fitted on 187 images from 88 fitting groups. These coefficients multiply logits; they are not percentage vote weights. A fitted intercept and face-presence term are also included.</p>
    <h2>What these results establish</h2><ul>
    <li>The 90 face images and 114 synthetic images are reused development cohorts; they are not new independent validation.</li>
    <li>The viral test has 32 images from 14 source stories excluded from fitting. Web versions are correlated; this is a small accessible-link subset.</li>
    <li>Test labels do not determine coefficients or thresholds. Publisher labels, identity independence and detector training overlap are not independently audited.</li>
    <li>Scores above are forced decisions. The app separately refers weak evidence, missing detectors, small or heavily compressed inputs, and all unvalidated video summaries for review.</li>
    <li>These results do not establish universal or production accuracy. B-Free is licensed for nonprofit informational/research use.</li></ul>
    </body></html>'''
    (root/"summary.html").write_text(page,encoding="utf8")
    print(root/"summary.html")


if __name__ == "__main__":main()
