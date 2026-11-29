"""Write the Q2/Q3 LaTeX tables from checked experiment results."""

from q2_process import FIGURES, HERE, RESULTS, configure_fonts, plt, read
from matplotlib.patches import FancyBboxPatch

PAPER=HERE.parents[1]


def cells(*values):
    return " & ".join(map(str,values))+" "+chr(92)*2


def frame(filename, caption, alignment, header, rows, footnote=""):
    lines=[r"\begin{center}",r"\begin{minipage}{\linewidth}",r"\centering\small",
           r"\captionof{table}{"+caption+"}",r"\setlength{\tabcolsep}{5pt}",
           r"\begin{tabular}{"+alignment+"}",r"\toprule",cells(*header),r"\midrule",
           *rows,r"\bottomrule",r"\end{tabular}"]
    if footnote:
        lines+=[r"\par\smallskip{\footnotesize "+footnote+"}"]
    lines += [r"\end{minipage}",r"\end{center}"]
    (PAPER/filename).write_text("\n".join(lines)+"\n",encoding="utf-8")


def workflow():
    configure_fonts()
    fig,ax=plt.subplots(figsize=(9.1,2.15),layout="constrained")
    ax.set(xlim=(0,9.2),ylim=(0,2.2))
    ax.axis("off")
    panels=(("第一问\n光谱筛查与重建","对数谱形与时间、波长筛查","按缺口补值 · 曲面回查","#e3f1f4"),
            ("第二问\n吹氧与烟气时序","主辅筛查 · 同形盲测","六类过程曲线 · 事件时差","#f6ede4"),
            ("第三问\n实时预测","历史光谱 · 跨炉模型组合","十炉留出 · 烟气可用性对照","#ece9f3"))
    for i,(title,line1,line2,colour) in enumerate(panels):
        x=.12+i*3.1
        ax.add_patch(FancyBboxPatch((x,.22),2.72,1.78,boxstyle="round,pad=.04",facecolor=colour,edgecolor="#758892",lw=.8))
        ax.text(x+1.36,1.50,title,ha="center",va="center",fontsize=11,color="#253845",fontweight="bold")
        ax.text(x+1.36,.77,line1,ha="center",va="center",fontsize=9.2,color="#253845")
        ax.text(x+1.36,.46,line2,ha="center",va="center",fontsize=9.2,color="#253845")
        if i<2:
            ax.annotate("",xy=(x+3.08,1.06),xytext=(x+2.81,1.06),
                        arrowprops={"arrowstyle":"-|>","lw":.95,"color":"#536c78"})
    fig.savefig(FIGURES/"problem-workflow.pdf")
    plt.close(fig)


def main():
    heat=read(RESULTS/"问题二十炉曲线摘要.csv")
    rows=[cells(r["炉次"],r["时间步长"],*(f'{float(r[k]):,.2f}' for k in ("耗氧量","主吹流量","CO2排放","CO排放")),
                f'{100*float(r["CO覆盖"]):.1f}') for r in heat]
    rows=[r.replace(",",r"\,") for r in rows]
    frame("q2-heat-table.tex","十炉主吹流量与有效区间累计排放",r"@{}lrrrrrr@{}",
          ["炉次",r"步长（s）","累计氧量","主吹流量",r"CO$_2$ 排放","CO 排放",r"CO 覆盖（\%）"],rows,
          r"氧量、排放量单位为 m$^3$，主吹流量单位为 m$^3$/s。CO$_2$ 覆盖均为 100\%。")
    event=read(RESULTS/"问题二分流量时差.csv")
    by={(r["气体"],r["分组"]):r for r in event}
    rows=[]
    for band in ("低","中","高"):
        columns=[]
        for gas in ("CO2","CO"):
            r=by[gas,band]
            columns.extend((f'{float(r["流量中位数"]):.2f}',r["n"],f'{float(r["时差中位数"]):.2f}'))
        rows.append(cells(band,*columns))
    frame("q2-delay-table.tex","按供氧流量分组的事件候选时差",r"@{}lrrrrrr@{}",
          ["流量组",r"CO$_2$ 流量",r"CO$_2$ 事件",r"CO$_2$ 时差","CO 流量","CO 事件","CO 时差"],rows,
          r"事件列为计数，两路的流量列和时差列分别为中位数，单位为 m$^3$/s 和 s。")
    all_rows=read(RESULTS/"问题三各工况精度.csv")
    key={(r["范围"],r["方法"],r["气体"]):r for r in all_rows}

    def score(r):
        return f'{100*float(r["within2"]):.2f}', f'{float(r["mae"]):.3f}'

    named=(("炉程基线","炉程基线"),("单炉树等权","单炉模型等权"),
           ("单炉树加权","单炉模型加权"),("炉程与光谱残差","炉程与光谱残差"),
           ("联合：当前烟气","联合（当前烟气）"),("联合：烟气早 5 s","联合（烟气滞后5秒）"))
    results=[cells(display,*score(key["十炉合并",m,"CO2"]),*score(key["十炉合并",m,"CO"])) for display,m in named]
    now=key["十炉合并","联合（当前烟气）","CO2"],key["十炉合并","联合（当前烟气）","CO"]
    old=key["十炉合并","联合（烟气滞后5秒）","CO2"],key["十炉合并","联合（烟气滞后5秒）","CO"]
    frame("q3-model-table.tex","十炉留出的数值预测精度",r"@{}lrrrr@{}",
          ["方法",r"CO$_2$ 命中（\%）",r"CO$_2$ MAE",r"CO 命中（\%）","CO MAE"],results,
          f"当前工况 CO$_2$ 与 CO 分别评分 {now[0]['n']}、{now[1]['n']} 点，"
          f"烟气早 5 s 的工况为 {old[0]['n']}、{old[1]['n']} 点。")
    models=("炉程与光谱残差","联合（当前烟气）")
    rows=[]
    for h in sorted({r["范围"] for r in all_rows if r["范围"].startswith("6")}):
        cols=[f'{100*float(key[h,m,g]["within2"]):.2f}' for m in models for g in ("CO2","CO")]
        rows.append(cells(h,*cols))
    frame("q3-heat-table.tex",r"十个目标炉的命中率（\%）",r"@{}lrrrr@{}",
          ["目标炉",r"光谱 CO$_2$","光谱 CO",r"联合 CO$_2$","联合 CO"],rows)
    workflow()


if __name__=="__main__":
    main()
