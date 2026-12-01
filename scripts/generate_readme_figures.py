"""Regenerate README figures from saved CSVs; never runs an experiment."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets/figures"
NAMES = {"minilm": "MiniLM", "hybrid": "Hybrid RRF", "jaccard_hybrid_w0.3": "Jaccard hybrid", "idf_hybrid_w0.3": "IDF hybrid"}
COLORS = ["#526D82", "#167D9A", "#E69F00", "#8C5092"]

def read(path):
    with (ROOT / path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))

def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "svg.fonttype": "none", "figure.facecolor": "white"})
    for dataset, title in [("eclipse", "Eclipse Platform"), ("issuedupes", "IssueDupesLite")]:
        final = read(f"results/final_test/{dataset}_final_summary.csv")
        rows = [r for r in final if r["mode"] == "unrestricted"]
        fig, ax = plt.subplots(figsize=(9, 4.8))
        x = np.arange(4); width = .8 / len(rows)
        for i, r in enumerate(rows):
            ax.bar(x - .4 + width / 2 + i * width, [float(r[k]) for k in ["Hit1", "Hit5", "Hit10", "MRR"]], width, label=NAMES[r["method"]], color=COLORS[list(NAMES).index(r["method"])])
        ax.set(xticks=x, xticklabels=["Hit@1", "Hit@5", "Hit@10", "MRR"], ylim=(0, 1), ylabel="Score", title=f"{title}: primary test, direct-link relevance")
        ax.legend(ncol=2, fontsize=9); save(fig, f"{dataset}_final")
        validation = read(f"results/{dataset}_entity_idf_summary.csv")
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for i, method in enumerate(["minilm", "hybrid", "idf_hybrid_w0.3"]):
            a = next(r for r in validation if r["method"] == method)
            b = next(r for r in rows if r["method"] == method)
            ax.plot([0, 1], [float(a['MRR']), float(b['MRR'])], 'o-', label=NAMES[method], color=COLORS[list(NAMES).index(method)])
        ax.set(xticks=[0, 1], xticklabels=["Validation", "Test"], ylabel="MRR", title=f"{title}: different chronological query populations")
        ax.legend(); save(fig, f"{dataset}_validation_test")
        sensitivity = read(f"results/methodology_audit/{dataset}_sensitivity_summary.csv")
        fig, ax = plt.subplots(figsize=(9, 4.8))
        y = np.arange(len(sensitivity))
        ax.barh(y-.18, [float(r['direct_MRR']) for r in sensitivity], .35, label="Direct links (primary)", color=COLORS[0])
        ax.barh(y+.18, [float(r['group_MRR']) for r in sensitivity], .35, label="Full component (retrospective)", color=COLORS[1])
        labels = [NAMES[r['method']] + (' / same repo' if r['mode']=='same_repository' else '') for r in sensitivity]
        ax.set(yticks=y, yticklabels=labels, xlim=(0,1), xlabel="MRR", title=f"{title}: relevance-label sensitivity")
        ax.legend(fontsize=9, loc="lower center", bbox_to_anchor=(.5, 1.1), ncol=2); save(fig, f"{dataset}_sensitivity")
    rows = read('results/final_test/final_test_bootstrap.csv')
    rows = [r for r in rows if r['metric']=='MRR']
    fig, ax = plt.subplots(figsize=(10, 6))
    for i, r in enumerate(rows):
        v, lo, hi = (float(r[k]) for k in ['delta','ci_lower','ci_upper'])
        ax.errorbar(v, i, xerr=[[v-lo],[hi-v]], fmt='o', capsize=4, color=COLORS[1])
    labels = [f"{r['dataset']} / {r['mode']}\n{NAMES[r['treatment']]} vs {NAMES.get(r['control'], r['control'])}" for r in rows]
    ax.axvline(0, color='gray', linestyle='--'); ax.set(yticks=range(len(rows)), yticklabels=labels, xlabel="Treatment minus control MRR (95% cluster bootstrap CI)", title="Primary test: uncertainty in paired differences")
    ax.invert_yaxis(); save(fig,'bootstrap_mrr')
    rows = read('results/final_test/issuedupes_final_summary.csv')
    rows = [r for r in rows if r['method']=='hybrid']
    fig, ax = plt.subplots(figsize=(8,4))
    values=[float(r['mean_candidates']) for r in rows]
    ax.barh(range(2), values, color=COLORS[:2]); ax.set_xscale('log')
    ax.set(yticks=range(2), yticklabels=['Unrestricted','Same repository'], xlabel="Mean candidates per query (log scale)", title="IssueDupesLite: candidate-space reduction")
    for i,v in enumerate(values): ax.text(v*1.06,i,f'{v:,.2f}',va='center')
    ax.set_xlim(1,100000); save(fig,'candidate_pool')
    rows=read('results/methodology_audit/relevance_audit_summary.csv')
    fig,ax=plt.subplots(figsize=(7,4))
    values=[100*float(r['fraction_with_additional']) for r in rows]
    bars=ax.bar(['Eclipse','IssueDupesLite'],values,color=COLORS[:2]); ax.bar_label(bars,fmt='%.2f%%')
    ax.set(ylim=(0,100),ylabel='Eligible queries (%)',title='Queries with additional earlier component members')
    save(fig,'relevance_completeness')
    print('Generated 9 SVG figures from saved results.')

if __name__ == '__main__':
    main()
