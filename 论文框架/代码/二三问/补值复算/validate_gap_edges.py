"""Recover only the edges of long gaps where one-sided predictions validate."""

from collections import defaultdict
import json

import numpy as np
from scipy.interpolate import PchipInterpolator

import blind_repair as base
from mask_all import CHANNELS, HELD, HERE, SHORT, extract, load_masked, ranges, read_csv, write_csv
from targeted_repair import used

SEEDS={"区间边缘选型":250051,"区间边缘留炉":758231,"区间边缘复测":881307}
METHODS=("边缘保持","边缘趋势桥","时间线性","保形PCHIP","局部趋势卡尔曼","跨信号岭回归","稳健局部二次")


def edge_predictions(observed,a,b,scale,code,cache,data):
    result=base.predictors(observed,a,b,2,scale,code,cache,data)
    ix,l,r=base.safe_anchors(observed,a,b,2)
    y=observed[:,2]
    answer={}
    for side,anchor,subset,sign in (("左",l,ix[ix<=l][-8:],1),("右",r,ix[ix>=r][:8],-1)):
        feature=np.diff(y[subset])/np.diff(subset)
        slope=float(np.median(feature))
        distance=(np.arange(a,b)-anchor)*sign
        stabilized=y[anchor]+sign*slope*6*(-np.expm1(-distance/6))
        blend=.70*stabilized+.30*result["时间线性"]
        answer[side]=(distance,dict(result,边缘保持=np.full(len(distance),y[anchor]),边缘趋势桥=blend))
    return answer


def replay(data,plan,scale,cache):
    output=[]
    for _,gap,h,a,_,_ in plan:
        obj=data[h]
        b=a+gap.width
        x=base.hide_template(obj,gap,a)
        known=obj.reference[a:b,2]
        truth=obj.raw[a:b,2]
        tol=base.tolerances(truth,2,scale)
        for side,(dist,predictions) in edge_predictions(x,a,b,scale,h,cache,data).items():
            for name in METHODS:
                if name in predictions:
                    error=abs(predictions[name]-truth)
                    output.append((side,name,h,dist[known],error[known],tol[known]))
    return output


def measure(records,side,method,limit):
    group=[]
    for s,m,h,d,e,t in records:
        if s==side and m==method:
            keep=d<=limit
            if keep.any():
                group.append((h,e[keep],t[keep],d[keep]))
    if not group:
        return dict(炉次=0,试验段=0,评分点=0,达标率=0.,外沿达标率=0.)
    n=sum(len(e) for _,e,_,_ in group)
    pass_n=sum(int((e<=t).sum()) for _,e,t,_ in group)
    tail=[(e[d>limit-4],t[d>limit-4]) for _,e,t,d in group]
    tail_n=sum(len(e) for e,_ in tail)
    return dict(炉次=len({h for h,*_ in group}),试验段=len(group),评分点=n,达标率=pass_n/n,
                外沿达标率=sum(int((e<=t).sum()) for e,t in tail)/max(tail_n,1))


def passes(stats,goal):
    return (stats["炉次"]>=3 and stats["试验段"]>=12 and stats["评分点"]>=35
            and min(stats["达标率"],stats["外沿达标率"])>=goal)


def revise_tables(data,current,new):
    for h,i,value,label,rate in new:
        row=current[h,i]
        assert row["CO_处理值"]==""
        row["CO_处理值"]=float(value)
        row["CO_来源"]=label+"边缘估计"
    write_csv(HERE/"经盲测达标后回填数据.csv",list(current.values()))
    dense=[]
    audited=[]
    for h,obj in data.items():
        rows=[current[h,i] for i in range(1,len(obj.raw)+1)]
        used=np.array([[float(r[ch+"_处理值"]) if r[ch+"_处理值"]!="" else np.nan for ch in CHANNELS] for r in rows])
        y=np.full((2*len(used)-1,3),np.nan)
        for c,ch in enumerate(CHANNELS):
            for a,b in ranges(np.isfinite(used[:,c])):
                ix=np.arange(a,b)
                if b-a==1:
                    y[2*a,c]=used[a,c]
                else:
                    y[2*a:2*b-1,c]=PchipInterpolator(ix,used[a:b,c])(np.arange(2*a,2*b-1)/2)
            for g in (g for g in extract(obj) if g.channel==c):
                missing=~np.isfinite(used[g.first:g.stop,c])
                audited.append(dict(炉次=h,信号=ch,首行=g.first+1,末行=g.stop,行数=g.width,分组=g.tag,
                                    回填=int((~missing).sum()),留空=int(missing.sum()),
                                    补法="/".join(sorted({r[ch+"_来源"] for r in rows[g.first:g.stop] if r[ch+"_处理值"]!=""}))))
        np.testing.assert_allclose(y[::2],used,atol=1e-10,equal_nan=True)
        for j,v in enumerate(y):
            row=dict(炉次=h,标称时间秒=j*.25)
            for c,ch in enumerate(CHANNELS):
                row[ch+"_曲线值"]=v[c] if np.isfinite(v[c]) else ""
                support=rows[j//2:j//2+1] if j%2==0 else rows[max(0,j//2-1):j//2+3]
                row[ch+"_状态"]=("待补区间" if not np.isfinite(v[c]) else
                                  "含估计支撑" if any("估计" in q[ch+"_来源"] for q in support) else "实测支撑")
            dense.append(row)
    write_csv(HERE/"分段保形连续结果_0p25秒.csv",dense)
    write_csv(HERE/"最终实际缺口回填审计.csv",audited)


def main():
    data=load_masked()
    scale=base.estimate_scale(data)
    current={(r["炉次"],int(r["采样行"])):r for r in read_csv(HERE/"经盲测达标后回填数据.csv")}
    target=[g for h,obj in data.items() for g in extract(obj)
            if g.channel==2 and g.width>=30 and all(current[h,i]["CO_处理值"]=="" for i in range(g.first+1,g.stop+1))]
    base.SEEDS.update(SEEDS)
    cache={}
    c,coverage=base.design(data,SHORT,"区间边缘选型",12,target)
    train=replay(data,c,scale,cache)
    selected={}
    for side in ("左","右"):
        options=[]
        for n in (4,8,12):
            for method in METHODS:
                r=measure(train,side,method,n)
                if passes(r,.92):
                    options.append((n,r["达标率"],method))
        if options:
            n,_,method=max(options)
            selected[side]=(n,method)
    (HERE/"长缺口边缘冻结.json").write_text(json.dumps(selected,ensure_ascii=False,indent=2),encoding="utf-8")
    first,_=base.design(data,HELD,"区间边缘留炉",12,target)
    second,_=base.design(data,HELD,"区间边缘复测",12,target,reserve=used(first))
    assert not set(used(first))&set(used(second))
    hold=replay(data,first,scale,cache)
    again=replay(data,second,scale,cache)
    allowed={}
    metrics=[]
    for side,(n,method) in selected.items():
        r=measure(hold,side,method,n)
        s=measure(again,side,method,n)
        ok=passes(r,.90) and passes(s,.90)
        if ok:
            allowed[side]=(n,method,min(r["达标率"],s["达标率"]))
        metrics.append(dict(边缘=side,行数=n,冻结补法=method,首批评分点=r["评分点"],首批达标率=r["达标率"],
                            外沿首批达标率=r["外沿达标率"],复测评分点=s["评分点"],复测达标率=s["达标率"],
                            外沿复测达标率=s["外沿达标率"],准许回填=int(ok)))
    if metrics:
        write_csv(HERE/"长缺口边缘补值盲测.csv",metrics)
    new=[]
    for gap in target:
        a,b=gap.first,gap.stop
        for side,(n,name,rate) in allowed.items():
            dist,choices=edge_predictions(data[gap.heat].used,a,b,scale,gap.heat,cache,data)[side]
            guess=choices.get(name)
            if guess is not None:
                new.extend((gap.heat,int(i)+1,float(value),name,rate) for i,value in zip(np.arange(a,b)[dist<=n],guess[dist<=n]))
    if new:
        write_csv(HERE/"获准补入的长缺口边缘点.csv",[dict(炉次=h,采样行=i,CO估计=v,方法=m,达标率=r) for h,i,v,m,r in new])
    revise_tables(data,current,new)
    holes=sum(r[ch+"_处理值"]=="" for r in current.values() for ch in CHANNELS)
    print("长缺口边缘新增回填",len(new),"所有回填",4415-holes,"仍空白",holes,flush=True)


if __name__=="__main__":
    main()
