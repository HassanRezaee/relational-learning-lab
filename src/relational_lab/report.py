"""Generate a standalone HTML report and publication-ready SVG figures."""
from pathlib import Path
from html import escape
import base64
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .metrics import calibration_bins

LABELS = {"logistic":"Logistic", "xgboost":"XGBoost", "lightgbm":"LightGBM", "mlp":"Tabular MLP",
          "sage":"Relational mean", "attention":"Relational attention", "sage_masked":"Masked pretrain + mean",
          "sage_no_item":"Without item edges", "sage_no_context":"Without context edges"}
COLORS = {"logistic":"#71808C", "xgboost":"#B27843", "lightgbm":"#A45159", "mlp":"#9B8B70",
          "sage":"#146C75", "attention":"#517EA9", "sage_masked":"#557D50",
          "sage_no_item":"#91A6AF", "sage_no_context":"#A7B4B9"}


def style():
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":10, "axes.titlesize":12, "axes.titleweight":"medium",
                         "axes.labelcolor":"#3A4954", "text.color":"#203743", "xtick.color":"#475763", "ytick.color":"#475763",
                         "axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#B8C5CC",
                         "axes.grid":True,"grid.color":"#DCE5E8","grid.alpha":.7,"grid.linewidth":.6,"axes.axisbelow":True,
                         "svg.fonttype":"none","figure.facecolor":"white","axes.facecolor":"white","legend.frameon":False})


def save(fig, path):
    fig.tight_layout(pad=1.4)
    fig.savefig(path, format="svg", bbox_inches="tight", metadata={"Date":None})
    plt.close(fig)


def make_report(root: Path):
    root = Path(root)
    summary = json.loads((root/"summary.json").read_text())
    df = pd.read_csv(root/"metrics.csv")
    pred = pd.read_csv(root/"predictions.csv.gz")
    meta = summary["metadata"]; dataset = meta["dataset"]; primary = df[df.study=="main"]
    groups = primary.groupby("model",sort=False)
    names = list(groups.groups)
    mean = groups.auroc.mean().reindex(names)
    std = groups.auroc.std().reindex(names).fillna(0)
    style()
    fig, ax = plt.subplots(figsize=(8,4.3))
    y = np.arange(len(names))
    ax.barh(y, mean, xerr=std, color=[COLORS[m] for m in names],height=.58,error_kw={"ecolor":"#344958","capsize":3})
    ax.set_yticks(y, [LABELS[m] for m in names]); ax.invert_yaxis(); ax.set_xlim(0,1.0); ax.set_xlabel("Held-out AUROC (mean ± seed SD)")
    ax.axvline(.5,color="#75828C",linestyle="--",linewidth=1); ax.grid(axis="y",visible=False)
    for i,v in enumerate(mean): ax.text(min(v+.026,.94),i,f"{v:.3f}",va="center",fontsize=10)
    ax.set_title("Predictive discrimination",loc="left"); save(fig,root/"performance.svg")

    curves = df[df.study=="curve"]
    fig,ax=plt.subplots(figsize=(7.6,4.2))
    for name,g in curves.groupby("model",sort=False):
        g=g.groupby("fraction").agg(auroc=("auroc","mean")).reset_index()
        ax.plot(100*g.fraction,g.auroc,"o-",lw=1.8,ms=5,color=COLORS[name],label=LABELS[name])
    ax.set_xscale("log"); fractions=sorted(curves.fraction.unique()); ax.set_xticks(np.array(fractions)*100,[f"{f*100:g}%" for f in fractions]); ax.minorticks_off()
    ax.set_xlabel("Available supervised training labels"); ax.set_ylabel("Held-out AUROC"); ax.set_ylim(.45,1)
    ax.set_title(f"Label efficiency · seed(s) {', '.join(map(str,meta['config']['curve_seeds']))}",loc="left"); ax.legend(loc="best",fontsize=9); save(fig,root/"learning_curves.svg")

    ab = pd.concat([primary[primary.model=="sage"],df[df.study=="ablation"]])
    fig,ax=plt.subplots(figsize=(7.4,3.3))
    ref = ab[ab.model=="sage"].set_index("seed").auroc
    ab_names = [x for x in ab.model.unique() if x!="sage"]
    for i,name in enumerate(ab_names):
        delta = ab[ab.model==name].set_index("seed").auroc-ref
        ax.scatter(delta,np.full(len(delta),i),s=28,color=COLORS[name],edgecolor="#455962",linewidth=.5,zorder=3)
        ax.scatter(delta.mean(),i,s=90,marker="D",color="#146C75",edgecolor="white",linewidth=.8,zorder=4)
    ax.set_yticks(range(len(ab_names)),[LABELS[n] for n in ab_names]); ax.axvline(0,color="#798991",ls="--"); ax.invert_yaxis()
    ax.set_xlabel("AUROC difference vs. full graph (per matched seed)"); ax.set_title("Edge-type ablation",loc="left"); ax.grid(axis="y",visible=False); save(fig,root/"ablation.svg")

    fig,ax=plt.subplots(figsize=(5.6,4.8)); ax.plot([0,1],[0,1],ls="--",color="#9BA9B0",label="Perfect calibration")
    first_seed=meta["config"]["seeds"][0]
    for name in [n for n in ("logistic","xgboost","sage","sage_masked") if n in names]:
        g=pred[(pred.model==name)&(pred.fraction==1)&(pred.seed==first_seed)]
        bins=calibration_bins(g.y,g.probability)
        ax.plot([b["predicted"] for b in bins],[b["observed"] for b in bins],"o-",ms=4,lw=1.5,color=COLORS[name],label=LABELS[name])
    ax.set(xlim=(0,1),ylim=(0,1),xlabel="Mean predicted probability",ylabel="Observed positive frequency")
    ax.set_title(f"Reliability curves · seed {first_seed}",loc="left");ax.legend(fontsize=8,loc="upper left");save(fig,root/"calibration.svg")

    fig,ax=plt.subplots(figsize=(7.6,4.4))
    for name,g in groups:
        x=max(float(g.train_seconds.mean()),1e-5); y=float(g.auroc.mean())
        ax.scatter(x,y,color=COLORS[name],s=55,label=LABELS[name])
    ax.set_xscale("log");ax.set_xlabel("Mean fit wall-clock seconds (log scale)");ax.set_ylabel("Mean held-out AUROC")
    ax.set_title("Accuracy–compute trade-off",loc="left");ax.legend(fontsize=8,loc="best",ncol=2);save(fig,root/"compute_tradeoff.svg")

    def img(name, alt):
        payload = base64.b64encode((root/name).read_bytes()).decode()
        return f'<img alt="{escape(alt)}" src="data:image/svg+xml;base64,{payload}">'
    rows="".join(f'<tr><th>{escape(LABELS[r["model"]])}</th><td>{r["auroc_mean"]:.3f}</td><td>{r["ap_mean"]:.3f}</td><td>{r["brier_mean"]:.3f}</td><td>{r["ece_mean"]:.3f}</td><td>{r["train_seconds_mean"]:.2f}</td><td>{1000*r["infer_seconds_mean"]:.2f}</td></tr>' for r in summary["primary"])
    split="".join(f'<tr><th>{k}</th><td>{s["dates"]}</td><td>{s["labels"]:,}</td><td>{s["first_day"]}–{s["last_day"]}</td><td>{s["positive_rate"]:.3f}</td></tr>' for k,s in meta["split"].items())
    b=summary.get("paired_sage_minus_xgboost")
    contrast = f'<p>Mean paired AUROC difference (relational mean − XGBoost): <strong>{b["delta_auroc"]:+.4f}</strong>; circular {b["block_dates"]}-date block-bootstrap percentile interval [{b["lower_95"]:+.4f}, {b["upper_95"]:+.4f}] ({b["valid_draws"]} resamples). Only {b["test_dates"]} held-out dates; descriptive, conditional on this dataset and fitted models.</p>' if b else ""
    desc=escape(dataset["name"]); kind=escape(dataset["kind"]); task=escape(dataset["task"])
    html=f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Relational Learning Lab — experiment report</title>
<style>body{{font:15px/1.6 system-ui,sans-serif;background:#f4f7f8;color:#203743;margin:0}}main{{max-width:1000px;margin:auto;background:white;padding:40px 50px}}h1{{font-size:32px;line-height:1.15;margin:.2em 0}}h2{{font-size:21px;border-top:1px solid #cbd7da;padding-top:20px;margin-top:32px}}.kicker{{letter-spacing:.12em;text-transform:uppercase;color:#146c75;font-size:12px;font-weight:700}}.note{{border-left:3px solid #146c75;padding:8px 14px;background:#edf4f4}}table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:13px}}th,td{{border-bottom:1px solid #dce5e8;text-align:right;padding:9px}}th:first-child{{text-align:left}}thead th{{background:#eaf1f3}}img{{display:block;width:100%;height:auto;max-width:780px;margin:16px auto}}.grid{{display:grid;grid-template-columns:1fr 1fr;gap:20px}}.small{{font-size:13px;color:#536873}}code{{overflow-wrap:anywhere}}@media(max-width:760px){{main{{padding:20px}}.grid{{grid-template-columns:1fr}}.scroll{{overflow:auto}}}}</style>
<main><div class="kicker">Relational Learning Lab · v0.1 reference experiment</div><h1>Learning from relational histories</h1><p class="note"><strong>Dataset: {desc} ({kind})</strong><br>{task}. {'These are simulated observations, not evidence of real-world generalization.' if kind=='synthetic' else 'Custom task; not an official RelBench leaderboard score.'}</p>
<p>{meta['event_rows']:,} events · {meta['actors']} actors · {meta['items']} items · {meta['contexts']} contexts · {meta['unique_model_fits']} unique fits · {meta['config']['lookback_days']} day history</p>
<h2>01 / Chronological protocol</h2><p>Every prediction uses historical rows strictly before the cutoff. Model fitting uses train labels only; neural checkpoints use validation log loss. Earlier realized outcomes may enter later test histories.</p><div class="scroll"><table><thead><tr><th>Split</th><th>Dates</th><th>Labels</th><th>Day range</th><th>Positive rate</th></tr></thead><tbody>{split}</tbody></table></div>
<h2>02 / Primary results</h2>{img('performance.svg','AUROC by model')}{contrast}<div class="scroll"><table><thead><tr><th>Model</th><th>AUROC ↑</th><th>AP ↑</th><th>Brier ↓</th><th>ECE ↓</th><th>Fit s</th><th>Infer ms</th></tr></thead><tbody>{rows}</tbody></table></div><p class="small">Means across configured seeds. Fit time includes model preparation and training; inference is one pass over the entire test set, excluding feature construction. AUROC = area under the receiver operating characteristic curve; AP = average precision; ECE = expected calibration error.</p>
<h2>03 / Label efficiency and relational ablation</h2>{img('learning_curves.svg','Label efficiency curves')}{img('ablation.svg','Edge ablation results')}<p class="small">Only supervised labels are subsampled. Historical outcomes remain available to every method, and the full validation set is used for neural checkpoint selection. Ablations are retrained, not masked only at inference.</p>
<h2>04 / Calibration and compute</h2><div class="grid">{img('calibration.svg','Calibration curves')}{img('compute_tradeoff.svg','Accuracy compute scatter plot')}</div>
<h2>05 / Provenance and limitations</h2><p>Event-table SHA-256: <code>{meta['event_sha256']}</code></p><p>Environment: {escape(meta['environment']['platform'])}; Python {meta['environment']['python']}; device {meta['environment']['device']}. See summary.json for dependency versions and configuration. Build: {meta['preprocessing_seconds']:.2f}s; total benchmark: {meta['wall_seconds']:.2f}s.</p><p>Model settings are fixed for this experiment; no exhaustive hyperparameter search. Repeated seed results quantify training variability, not independent datasets. The graph is a rolling full snapshot and does not establish scale to enterprise-size databases. The test period is short and actor identities repeat across dates. All claims are conditional on these data and this protocol.</p></main></html>'''
    (root/"report.html").write_text(html,encoding="utf-8")
