"""Rebuild the figures in DAILY_REPORT.md from committed research summaries."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Microsoft YaHei","Noto Sans CJK SC","DejaVu Sans"],
                     "axes.unicode_minus":False,"font.size":11,"text.color":"#173650",
                     "axes.spines.top":False,"axes.spines.left":False,"axes.spines.right":False,
                     "axes.spines.bottom":False,"xtick.color":"#405b6c","ytick.color":"#173650"})
INK, GREEN, RED, GREY = "#153652","#007F75","#BE4836","#9baebb"


def read(n):
    return json.loads((HERE/f"r{n}_results.json").read_text(encoding="utf8"))


def plot_sharpe():
    t = pd.DataFrame(read(68)["rows"])
    names = ["R57   盈利与净卖","R58   净卖池时序","R60   成交重心","R61   微盘参与度",
             "R64   现金流与风险","R65   防御对照","R67   历史成交成本"]
    fig, ax = plt.subplots(figsize=(10.5,6.3))
    fig.subplots_adjust(left=.22,right=.962,top=.81,bottom=.16)
    fig.text(.045,.919,"三日反转的条件夏普离 3 还有多远？",size=19,weight="bold")
    fig.text(.046,.856,"2016–2023     27 组模型及对照 × 3 个起点     每笔假设往返 30 bp",color="#486479")
    ax.set_xlim(-1.1,3.15)
    ax.set_ylim(6.6,-.65)
    ax.set_yticks(range(7),names)
    ax.tick_params(length=0,pad=10)
    ax.set_xticks(np.arange(-1,3.1,.5))
    ax.grid(axis="x",color="#e0e9ee",linewidth=.8)
    ax.set_axisbelow(True)
    ax.axvline(0,color=INK,alpha=.4)
    ax.axvline(3,color=RED,ls="--")
    ax.text(3,-.88,"目标 3",color=RED,ha="center",weight="bold")
    for j,(version,group) in enumerate(t.groupby("version")):
        if j%2==0:
            ax.axhspan(j-.48,j+.48,color="#f4f8fa",zorder=-2)
        for shift,(_,g) in zip(np.linspace(-.30,.30,group.arm.nunique()),group.groupby("arm",sort=False)):
            yy = j+shift
            ax.plot([g.adjusted.min(),g.adjusted.max()],[yy,yy],color=GREY,lw=1.5)
            ax.scatter(g.adjusted,np.full(3,yy),s=34,c=GREEN if j==1 else INK,
                       edgecolor="white",linewidth=.55,zorder=4)
    ax.annotate("最高 0.90",(.898,1.1),xytext=(1.17,1.22),color=GREEN,weight="bold",
                arrowprops={"arrowstyle":"-","color":GREEN})
    fig.text(.046,.043,"每条细线连接同一选法的三个起点。各实验的可估日期不同，点位仅作测距，未模拟账户。",size=10,color="#486479")
    fig.savefig(HERE/"daily_sharpe.png",dpi=160)
    plt.close(fig)


def plot_weak():
    data = read(66)["groups"]
    fig,ax = plt.subplots(figsize=(10.5,5.8))
    fig.subplots_adjust(left=.30,right=.93,top=.80,bottom=.17)
    fig.text(.045,.912,"七组弱市中，风险模型相对简单防御的三日收益差",size=17,weight="bold")
    fig.text(.046,.848,"与低波动、低换手组合比较      单位为基点（bp）      组内按共同形成日等权",color="#486479")
    labels = [f"{g['first']}   /   {g['days']} 日" for g in data]
    x = [g["mf"]*10000 for g in data]
    y = np.arange(7)
    ax.set_axisbelow(True)
    ax.set_yticks(y,labels)
    ax.invert_yaxis()
    ax.set_xlim(-210,178)
    ax.grid(axis="x",color="#dce5e8")
    ax.tick_params(length=0,pad=10)
    ax.axvline(0,color=INK,linewidth=.9)
    ax.barh(y,x,height=.56,color=[GREEN if v>0 else RED for v in x])
    for j,val in enumerate(x):
        ax.text(val+(5 if val>0 else -5),j,f"{val:+.1f}",ha="left" if val>0 else "right",
                va="center",weight="bold",color=GREEN if val>0 else RED)
    fig.text(.046,.042,"左侧为首个共同日及组内日数。组间至少相隔 20 个非弱会话。2021 年该组仅有一个可比日。",size=10,color="#486479")
    fig.savefig(HERE/"daily_weak.png",dpi=160)
    plt.close(fig)


if __name__=="__main__":
    plot_sharpe()
    plot_weak()
