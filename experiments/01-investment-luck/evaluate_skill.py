"""Chapter 3: evaluate the same million investors with exact binomial tests."""
from pathlib import Path
import json
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from simulate import run

OUT = Path(__file__).resolve().parent
ALPHA = 0.05

def evaluate():
    simulation = run()
    n = simulation["model"]["investors"]
    years = simulation["model"]["years"]
    counts = np.array(simulation["snapshots"][str(years)]["win_counts"])
    rows = []
    for k in range(15, 21):
        p = sum(math.comb(years, j) for j in range(k, years+1))/2**years
        rows.append({"wins_at_least": k, "individual_p_value": p,
                     "observed_count": int(counts[k:].sum()),
                     "expected_count": n*p})
    assert rows[0]["individual_p_value"] < ALPHA
    assert sum(math.comb(years,j) for j in range(14,years+1))/2**years > ALPHA
    threshold = ALPHA/n
    naive = sum(int(counts[k]) for k in range(years+1)
                if sum(math.comb(years,j) for j in range(k,years+1))/2**years <= ALPHA)
    corrected = sum(int(counts[k]) for k in range(years+1)
                    if sum(math.comb(years,j) for j in range(k,years+1))/2**years <= threshold)
    return {"model": simulation["model"], "test": "one-sided exact binomial; H0 p=0.5",
            "alpha": ALPHA, "bonferroni_threshold": threshold,
            "uncorrected_positive_count": naive, "bonferroni_positive_count": corrected,
            "all_investors_have_zero_advantage": True,
            "rows": rows}

def chart(data):
    plt.rcParams.update({"font.family":"Noto Sans CJK JP", "svg.fonttype":"none", "axes.unicode_minus":False})
    rows = data["rows"]
    counts = [r["observed_count"] for r in rows]
    fig, ax = plt.subplots(figsize=(11.5,5.8),facecolor="white")
    fig.subplots_adjust(left=.12,right=.94,top=.76,bottom=.22)
    y=np.arange(len(rows))
    ax.barh(y,counts,color="#236B9E",height=.62)
    ax.set_xscale("log")
    ax.set_xlim(.8,80000)
    ax.set_xticks([1,10,100,1000,10000])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v,p:f"{v:,.0f}"))
    ax.set_yticks(y,[f'{r["wins_at_least"]}勝以上' for r in rows])
    ax.invert_yaxis()
    for i,c in enumerate(counts):
        ax.text(c*1.12,i,f"{c:,}人",va="center",fontsize=11,color="#172B3A")
    ax.grid(axis="x",which="major",alpha=.2)
    ax.set_axisbelow(True)
    ax.spines[["top","right","left"]].set_visible(False)
    ax.tick_params(length=0,labelsize=11)
    ax.set_xlabel("該当人数（対数目盛）",fontsize=12,labelpad=10)
    fig.text(.12,.92,"投資能力がない100万人から抽出された好成績者",fontsize=20,weight="bold",color="#172B3A")
    fig.text(.12,.855,"20年間の勝利回数別｜区分は累計（20勝の1人はすべての区分に含まれる）",fontsize=11,color="#465765")
    fig.text(.12,.083,"15勝以上の20,517人は、個別の片側5％検定で有意。100万人分を補正すると0人。",fontsize=11,color="#465765")
    fig.text(.12,.035,"出典：Pythonシミュレーション（N=1,000,000、seed=20261226）",fontsize=9,color="#465765")
    fig.savefig(OUT/"skill_evaluation.svg",facecolor="white")
    fig.savefig(OUT/"skill_evaluation.png",dpi=170,facecolor="white")
    plt.close(fig)

if __name__ == "__main__":
    data=evaluate()
    (OUT/"skill_results.json").write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    chart(data)
