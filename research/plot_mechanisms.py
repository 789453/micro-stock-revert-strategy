"""Only consumes published statistics. No market or candidate files."""
from plot_daily_report import HERE,read,plt,np,INK,GREEN,RED

SLATE = "#587083"
FAINT = "#e1e9ed"


def frame(title,sub,height=5):
    fig,ax = plt.subplots(figsize=(10.2,height))
    fig.subplots_adjust(left=.15,right=.97,bottom=.16,top=.73)
    fig.text(.035,.885,title,color=INK,fontsize=18,weight="bold")
    fig.text(.036,.795,sub,color=SLATE,fontsize=11)
    ax.tick_params(length=0,pad=9,labelsize=10)
    ax.grid(axis="x",color=FAINT,linewidth=.9,zorder=0)
    ax.set_axisbelow(True)
    return fig,ax


def finish(fig,name):
    fig.savefig(HERE/(name+".png"),dpi=150,facecolor="white")
    plt.close(fig)


def bounds():
    rows = list(read(78).values())
    fig,ax = frame("两张整榜间任意选择，零摩擦上界仍低于 3",
                   "三日条件夏普上界    /    按原日历固定起点，1,442 个共同日，允许事后选择")
    fig.subplots_adjust(left=.18)
    ax.set_xlim(0,3.22)
    ax.set_ylim(2.55,-.55)
    ax.set_xticks(np.arange(0,3.01,.5))
    ax.set_yticks(range(3),[f"起点 {i}    {rows[i]['n']} 期" for i in range(3)])
    ax.axvline(3,color=RED,ls=(0,(4,3)),lw=1.8)
    for k in range(3):
        a,b = rows[k]["upper"],rows[k+3]["upper"]
        ax.plot([a,b],[k,k],color="#9cbfbf",lw=3,zorder=2)
        for x,c,dx,ha in [(a,INK,-.07,"right"),(b,GREEN,.07,"left")]:
            ax.scatter([x],[k],s=105,color=c,edgecolor="white",lw=1.3,zorder=3)
            ax.text(x+dx,k,f"{x:.3f}",va="center",ha=ha,color=c,weight="bold",size=11)
    fig.text(.18,.022,"●  统一扣 30 bp",color=INK,weight="bold")
    fig.text(.43,.022,"●  零摩擦",color=GREEN,weight="bold")
    fig.text(.65,.022,"┄  目标 3",color=RED,weight="bold")
    finish(fig,"mechanism_bound")


def episodes():
    rows = read(70)["episodes"]
    fig,ax = frame("七段弱市中，一段只有一天，一段多达 67 天",
                   "风险模型 M 相对简单组合 F 的三日剩余差    /    已扣共同涨跌与历史截距，单位 bp",5.7)
    fig.subplots_adjust(left=.265,bottom=.16,top=.74)
    ax.set_xlim(-245,165)
    ax.set_xticks([-200,-150,-100,-50,0,50,100,150])
    ax.set_ylim(6.7,-.7)
    ax.set_yticks(range(7),[f"{r['first']} 起     {r['days']:>2} 天" for r in rows])
    ax.axvline(0,color=INK,lw=.9)
    for i,row in enumerate(rows):
        a = row["diff_residual"]*10000
        c = GREEN if a>0 else RED
        ax.barh(i,a,height=.56,color=c)
        ax.text(a+(5 if a>0 else -5),i,f"{a:+.1f}",va="center",ha="left" if a>0 else "right",
                color=c,size=10,weight="bold")
    fig.text(.04,.02,"按日等权  +53.61 bp      /      按段等权  +22.62 bp      /      128 种符号翻转中有 38 种达到观测均值",
             size=10,color=SLATE)
    finish(fig,"mechanism_weak")


def ranks():
    t = read(76)["full"]
    fig,ax = frame("前十和末十相差多少，取决于参照组",
                   "基础模型 B 的五组报价    /    共同 1,542 日，组内等权，每组每天十只，单位 bp",5.35)
    fig.subplots_adjust(left=.19)
    ax.set_xlim(-48,37)
    ax.set_ylim(4.55,-.55)
    ax.set_yticks(range(5),["前十","第 11–20 名","居中十只","倒数第 11–20 名","末十"])
    ax.axvline(0,color=INK,lw=.9)
    for j,k in enumerate(["H","H2","M","L2","L"]):
        a,b = t[k+"_a3"]*10000,t[k+"_y3"]*10000
        ax.plot([a,b],[j,j],color="#b0c5ce",lw=2,zorder=2)
        for x,c,dx,ha in [(a,GREEN,-1.6,"right"),(b,INK,1.6,"left")]:
            ax.scatter(x,j,color=c,s=83,edgecolor="white",lw=1.1,zorder=3)
            ax.text(x+dx,j,f"{x:+.2f}",color=c,ha=ha,va="center",size=10,weight="bold")
    fig.text(.18,.025,"●  三日原价收益",color=INK,weight="bold")
    fig.text(.52,.025,"●  扣除同板块同规模参照后的收益",color=GREEN,weight="bold")
    finish(fig,"mechanism_rank")


if __name__=="__main__":
    bounds()
    episodes()
    ranks()
