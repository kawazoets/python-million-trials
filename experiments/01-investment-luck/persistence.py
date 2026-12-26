"""Chapter 2: evaluate out-of-sample performance of the same million investors."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from simulate import N, SEED, INITIAL, UP, DOWN

OUT=Path(__file__).resolve().parent

def run():
    rng=np.random.Generator(np.random.PCG64(SEED))
    first=np.zeros(N,dtype=np.int16)
    second=np.zeros(N,dtype=np.int16)
    for y in range(10):
        target=first if y<5 else second
        target += rng.random(N)<0.5
    groups={"first_five_all_wins":first==5,"first_five_all_losses":first==0,
            "all_investors":np.ones(N,dtype=bool)}
    rows={}
    for label,mask in groups.items():
        f=first[mask]; s=second[mask]
        mult=UP**s*DOWN**(5-s)
        w5=INITIAL*UP**f*DOWN**(5-f)
        w10=w5*mult
        counts=np.bincount(s,minlength=6)
        rows[label]={"count":int(mask.sum()),
                     "next_five_win_counts":counts.tolist(),
                     "next_all_wins":int(counts[5]),
                     "next_all_losses":int(counts[0]),
                     "next_gain":int(np.count_nonzero(mult>1)),
                     "next_loss":int(np.count_nonzero(mult<1)),
                     "next_mean_return":float(mult.mean()-1),
                     "mean_wealth_year5":float(w5.mean()),
                     "mean_wealth_year10":float(w10.mean()),
                     "below_initial_year10":int(np.count_nonzero(w10<INITIAL))}
        assert counts.sum()==mask.sum()
    original=json.loads((OUT/"results.json").read_text())
    assert rows["first_five_all_wins"]["count"]==original["snapshots"]["5"]["win_counts"][5]
    assert rows["first_five_all_losses"]["count"]==original["snapshots"]["5"]["win_counts"][0]
    assert rows["first_five_all_wins"]["next_all_wins"]==original["snapshots"]["10"]["win_counts"][10]
    return {"seed":SEED,"investors":N,"selection":"first five years all wins or all losses; evaluate next five independently",
            "model":"same as chapter 1; win +20%, loss -20%, each 50%",
            "numpy_version":np.__version__,"groups":rows}

def chart(data):
    plt.rcParams.update({"font.family":"Noto Sans CJK JP","svg.fonttype":"none","axes.unicode_minus":False})
    fig,ax=plt.subplots(figsize=(11.5,5.9),facecolor="white")
    fig.subplots_adjust(left=.11,right=.94,top=.77,bottom=.22)
    k=np.arange(6)
    for label,name,color,offset in [
        ("first_five_all_wins","最初の5年間：5勝0敗","#236B9E",-.18),
        ("first_five_all_losses","最初の5年間：0勝5敗","#9BA9B8",.18)]:
        row=data["groups"][label]
        pct=np.array(row["next_five_win_counts"])/row["count"]*100
        bars=ax.bar(k+offset,pct,width=.34,label=name,color=color,zorder=3)
        for b,v in zip(bars,pct):
            ax.text(b.get_x()+b.get_width()/2,v+.45,f"{v:.1f}",ha="center",va="bottom",fontsize=9,color="#263746")
    ax.set_xticks(k,[f"{i}勝" for i in k])
    ax.set_ylim(0,40)
    ax.set_yticks([0,10,20,30,40],[f"{i}%" for i in [0,10,20,30,40]])
    ax.set_xlabel("次の5年間の勝利回数",fontsize=12,labelpad=10)
    ax.set_ylabel("各グループ内の割合",fontsize=12)
    ax.grid(axis="y",alpha=.2,zorder=0)
    ax.spines[["top","right","left"]].set_visible(False)
    ax.tick_params(length=0,labelsize=11)
    ax.legend(loc="upper center",ncols=2,frameon=False,fontsize=11)
    fig.text(.11,.92,"最初の5年の勝者と敗者、その後の運用成績",fontsize=21,weight="bold",color="#172B3A")
    fig.text(.11,.855,"同一の100万人から抽出｜次の5年間の収益率は年＋20％または−20％、各50％",fontsize=11,color="#465765")
    fig.text(.11,.055,f"出典：Pythonシミュレーション（N={N:,}、seed={SEED}）。各棒は選出グループ内の比率。",fontsize=10,color="#465765")
    fig.savefig(OUT/"persistence.svg",facecolor="white")
    fig.savefig(OUT/"persistence.png",dpi=170,facecolor="white")
    plt.close(fig)

if __name__=="__main__":
    data=run()
    (OUT/"persistence_results.json").write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    chart(data)
