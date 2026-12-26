"""One million investors; independent annual binary returns, identical odds."""
import json
import math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

N = 1_000_000
SEED = 20261226
INITIAL = 1_000_000
UP, DOWN = 1.2, 0.8
YEARS = 20
OUT = Path(__file__).resolve().parent

def run():
    rng = np.random.Generator(np.random.PCG64(SEED))
    wins = np.zeros(N, dtype=np.int16)
    snapshots = {}
    for year in range(1, YEARS + 1):
        wins += rng.random(N) < 0.5
        if year in (5, 10, 20):
            wealth = INITIAL * UP**wins * DOWN**(year-wins)
            ordered = np.sort(wealth)
            counts = np.bincount(wins, minlength=year+1)
            snapshots[str(year)] = {
                "mean": float(wealth.mean()),
                "median": float(np.median(wealth)),
                "minimum": float(ordered[0]),
                "maximum": float(ordered[-1]),
                "top_1pct_min": float(ordered[-N//100]),
                "top_1pct_mean": float(ordered[-N//100:].mean()),
                "top_1pct_wealth_share": float(ordered[-N//100:].sum()/wealth.sum()),
                "bottom_50pct_wealth_share": float(ordered[:N//2].sum()/wealth.sum()),
                "below_initial": int(np.count_nonzero(wealth<INITIAL)),
                "at_least_double": int(np.count_nonzero(wealth>=2*INITIAL)),
                "at_least_tenfold": int(np.count_nonzero(wealth>=10*INITIAL)),
                "win_counts": counts.tolist(),
                "theoretical_counts": [N*math.comb(year,k)/2**year for k in range(year+1)],
            }
            assert counts.sum()==N
    return {"model": {"investors": N, "seed": SEED, "initial_yen": INITIAL,
                      "up_return": UP-1, "down_return": DOWN-1,
                      "win_probability": 0.5, "years": YEARS,
                      "numpy_version": np.__version__, "rng": "PCG64",
                      "independent_across_investors_and_years": True,
                      "excludes": ["fees","taxes","leverage","cash flows","common market shocks"]},
            "snapshots": snapshots}

def chart(results):
    plt.rcParams.update({"font.family":"Noto Sans CJK JP", "svg.fonttype":"none", "axes.unicode_minus":False})
    counts = np.array(results["snapshots"]["20"]["win_counts"])
    k = np.arange(21)
    assets = INITIAL*UP**k*DOWN**(20-k)/10000
    fig, ax = plt.subplots(figsize=(11.5,5.9), facecolor="white")
    fig.subplots_adjust(left=.11,right=.96,top=.80,bottom=.24)
    colors = np.where(assets<100,"#9BA9B8","#236B9E")
    ax.bar(k, counts, color=colors, width=.82, zorder=3)
    ax.set_yscale("log")
    ax.set_ylim(.7,450000)
    ax.set_yticks([1,10,100,1000,10000,100000])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x,p:f"{x:,.0f}"))
    ticks=[0,4,8,10,12,16,20]
    ax.set_xticks(ticks,[f"{assets[i]:,.1f}" for i in ticks])
    ax.set_xlabel("20年後の資産額（万円・対数間隔）",fontsize=12,labelpad=12)
    ax.set_ylabel("人数（対数目盛）",fontsize=12)
    ax.grid(axis="y",alpha=.20,which="major",zorder=0)
    ax.spines[["top","right","left"]].set_visible(False)
    ax.tick_params(length=0,labelsize=10)
    fig.text(.11,.927,"能力差ゼロの100万人：20年後の資産分布",fontsize=21,weight="bold",color="#172B3A")
    fig.text(.11,.867,"初期資金100万円｜各年 +20% または −20%（各50%）｜全員が独立に運用",fontsize=11,color="#465765")
    med=results["snapshots"]["20"]["median"]/10000
    ax.annotate(f"中央値 {med:,.1f}万円",xy=(10,counts[10]),xytext=(6.7,310000),fontsize=11,color="#172B3A",arrowprops={"arrowstyle":"-","color":"#536371"})
    fig.text(.11,.09,"灰色：元本割れ　青色：元本以上　棒1本＝同じ勝利回数の投資家",fontsize=10,color="#465765")
    fig.text(.11,.045,f"出典：Pythonシミュレーション（N={N:,}、seed={SEED}）。実際の市場データではない。",fontsize=9,color="#465765")
    fig.savefig(OUT/"wealth_distribution.svg",facecolor="white")
    fig.savefig(OUT/"wealth_distribution.png",dpi=170,facecolor="white")
    plt.close(fig)

if __name__ == "__main__":
    results=run()
    (OUT/"results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2)+"\n",encoding="utf-8")
    chart(results)
