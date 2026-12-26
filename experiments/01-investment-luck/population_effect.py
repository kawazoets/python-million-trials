"""Chapter 4: population size vs probability of rare investment outcomes."""
from pathlib import Path
import math
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

OUT=Path(__file__).resolve().parent
SEED=20261227
REPS=1_000_000
SIZES=[1_000,10_000,100_000,1_000_000,10_000_000]
YEARS=20
EVENTS={"tenfold":sum(math.comb(YEARS,k) for k in range(17,YEARS+1))/2**YEARS,
        "perfect":2**(-YEARS)}

def at_least_one(n,p):
    return -np.expm1(n*np.log1p(-p))

def run():
    rng=np.random.Generator(np.random.PCG64(SEED))
    rows=[]
    for n in SIZES:
        row={"population":n}
        for event,p in EVENTS.items():
            samples=rng.binomial(n,p,size=REPS)
            row[event]={"individual_probability":p,
                        "expected_count":n*p,
                        "exact_probability_at_least_one":float(at_least_one(n,p)),
                        "simulated_probability_at_least_one":float(np.mean(samples>0)),
                        "simulated_mean_count":float(samples.mean())}
        rows.append(row)
    return {"seed":SEED,"replicates_per_population_and_event":REPS,
            "method":"binomial count simulation; investors independent; same 20-year model",
            "thresholds":{"tenfold":"17+ wins out of 20: terminal wealth >= 10x initial",
                          "perfect":"20 wins out of 20: terminal wealth 38.3376x initial"},
            "numpy_version":np.__version__,"rows":rows}

def chart(data):
    plt.rcParams.update({"font.family":"Noto Sans CJK JP","svg.fonttype":"none","axes.unicode_minus":False})
    fig,ax=plt.subplots(figsize=(11.5,5.9),facecolor="white")
    fig.subplots_adjust(left=.11,right=.94,top=.77,bottom=.22)
    ns=np.geomspace(1_000,10_000_000,300)
    for event,label,color in [("tenfold","資産10倍以上（17勝以上）","#648F78"),("perfect","20勝無敗（約38.3倍）","#236B9E")]:
        ax.plot(ns,at_least_one(ns,EVENTS[event]),lw=2.8,color=color,label=label)
        ax.scatter(SIZES,[r[event]["exact_probability_at_least_one"] for r in data["rows"]],s=50,color=color,zorder=3)
    ax.set_xscale("log")
    ax.set_xticks(SIZES,["1,000人","1万人","10万人","100万人","1,000万人"])
    ax.set_yticks(np.linspace(0,1,5))
    ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    ax.set_ylim(-.035,1.05)
    ax.set_xlim(800,13_000_000)
    ax.grid(axis="y",alpha=.25)
    ax.spines[["top","right","left"]].set_visible(False)
    ax.tick_params(length=0,labelsize=11)
    ax.set_xlabel("参加人数（対数目盛）",fontsize=12,labelpad=12)
    ax.set_ylabel("1人以上出現する確率",fontsize=12)
    ax.legend(loc="lower right",frameon=False,fontsize=11)
    ax.annotate("61.47％",xy=(1_000_000,at_least_one(1_000_000,EVENTS["perfect"])),xytext=(260_000,.73),fontsize=12,arrowprops={"arrowstyle":"-","color":"#236B9E"},color="#236B9E")
    fig.text(.11,.92,"参加人数と突出した成功者の出現確率",fontsize=21,weight="bold",color="#172B3A")
    fig.text(.11,.855,"20年間・年間収益率±20％・勝率50％｜投資家の能力差はゼロ",fontsize=11,color="#465765")
    fig.text(.11,.075,"実線・点：独立試行に基づく理論確率。各条件100万回の二項分布シミュレーションで検証。",fontsize=10,color="#465765")
    fig.text(.11,.035,f"出典：Python（seed={SEED}）。実際の金融市場の確率ではない。",fontsize=9,color="#465765")
    fig.savefig(OUT/"population_effect.svg",facecolor="white")
    fig.savefig(OUT/"population_effect.png",dpi=170,facecolor="white")
    plt.close(fig)

if __name__=="__main__":
    data=run()
    (OUT/"population_results.json").write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    chart(data)
