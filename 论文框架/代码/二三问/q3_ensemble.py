"""Fit causal spectral models by heat and evaluate their weighted ensemble."""

from collections import defaultdict
import hashlib
import json
from pathlib import Path

from python_calamine import CalamineWorkbook
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from q2_process import FIGURES, HERE, RESULTS, configure_fonts, plt, read, write

WORKBOOKS=HERE.parents[2]/"赛题相关"/"数据"
GASES=("CO2","CO")
DT=.5
LEAD=20
MODES=("炉程基线","单炉模型等权","单炉模型加权","炉程与光谱残差")


def read_spectra(expected):
    data={}
    for path in sorted(WORKBOOKS.glob("*.xlsb")):
        with CalamineWorkbook.from_path(path) as book:
            h=book.sheet_names[0]
            rows=book.get_sheet_by_index(0).to_python()[1:]
        source=hashlib.sha256(path.read_bytes()).hexdigest()
        assert source==expected[h]
        np.testing.assert_array_equal([r[0] for r in rows],np.arange(len(rows))+1)
        optical=np.array([r[1:-3] for r in rows],dtype=np.float64)
        assert optical.shape==(len(rows),2047)
        # Retain the original frame order and reduce wavelength before time aggregation.
        np.log1p(np.clip(optical,0,65535),out=optical)
        block=np.column_stack([optical[:,band].mean(axis=1) for band in np.array_split(np.arange(2047),16)])
        level=block.mean(axis=1,keepdims=True)
        normalized=block-level
        data[h]=np.column_stack((level,normalized))
    assert set(data)==set(expected)
    return data


def window(values,index,earlier,later=0):
    sums=np.vstack([np.zeros(values.shape[1]),np.cumsum(values,axis=0)])
    left=np.maximum(index-earlier,0)
    right=np.maximum(index-later+1,1)
    right=np.maximum(right,left+1)
    return (sums[right]-sums[left])/(right-left)[:,None]


def optical_inputs(values,lag):
    i=np.arange(len(values)-LEAD)
    issue=i*DT
    aligned=i-max(0,round(lag/DT)-LEAD)
    j=np.maximum(aligned,0)
    assert (j<=i).all()
    recent=window(values,i,12)
    longer=window(values,i,42)
    causal=window(values,j,9)
    return np.column_stack((issue/400,recent,longer-recent,causal-recent))


def heat_model(x,y,seed):
    m=ExtraTreesRegressor(n_estimators=36,max_depth=9,min_samples_leaf=12,max_features=.78,
                          n_jobs=2,random_state=seed)
    return m.fit(x,y)


def inverse_error_weights(errors):
    strength=1/(np.asarray(errors)+.25)
    return strength/strength.sum()


def join_forecasts(group, gas, test, optical, labels, quality):
    # A separate heat model is trained from original unmasked targets of that heat.
    forecast={}
    errors=[]
    for k,h in enumerate(group):
        good=quality[h][LEAD:,gas]
        fitted=heat_model(optical[h][good],labels[h][LEAD:,gas][good],7319+17*k+gas)
        peer=[]
        for other in group:
            if other!=h:
                valid=quality[other][LEAD:,gas]
                truth=labels[other][LEAD:,gas][valid]
                peer.append(np.mean(abs(fitted.predict(optical[other][valid])-truth)))
        errors.append(float(np.mean(peer)))
        forecast[h]=fitted.predict(optical[test])
    matrix=np.vstack([forecast[h] for h in group])
    weights=inverse_error_weights(errors)
    return np.mean(matrix,axis=0),weights@matrix,dict(zip(group,map(float,weights)))


def pooled_time(group,gas,test,quality,labels):
    length=len(labels[test])-LEAD
    aligned=[]
    for heat in group:
        rows=np.arange(len(labels[heat]))
        valid=quality[heat][:,gas]
        aligned.append(np.interp(np.arange(length)+LEAD,rows[valid],labels[heat][valid,gas]))
    return np.median(aligned,axis=0)


def fit_residual(group,gas,test,features,labels,quality,kind):
    anchor={h:pooled_time(tuple(k for k in group if k!=h),gas,h,quality,labels) for h in (*group,test)}
    x=[]
    y=[]
    weights=[]
    for h in group:
        good=quality[h][LEAD:,gas]
        x.append(features[h][good])
        y.append(labels[h][LEAD:,gas][good]-anchor[h][good])
        weights.append(np.full(good.sum(),1/good.sum()))
    x,y,weights=np.vstack(x),np.concatenate(y),np.concatenate(weights)
    weights*=len(weights)/weights.sum()
    if kind=="岭回归":
        model=make_pipeline(StandardScaler(),Ridge(alpha=65))
        model.fit(x,y,ridge__sample_weight=weights)
    else:
        model=HistGradientBoostingRegressor(max_iter=90,max_leaf_nodes=12,learning_rate=.065,
                                           min_samples_leaf=45,l2_regularization=6,
                                           early_stopping=False,random_state=704)
        model.fit(x,y,sample_weight=weights)
    return anchor[test],model.predict(features[test])


def spectral_residual(group,gas,test,features,labels,quality):
    kinds=("岭回归","直方图提升树")
    factors=(0.,.15,.35,.60,1.)
    errors={(method,a):[] for method in kinds for a in factors}
    for tr,va in GroupKFold(3).split(group,groups=group):
        inner_train=tuple(group[i] for i in tr)
        for i in va:
            h=group[i]
            good=quality[h][LEAD:,gas]
            actual=labels[h][LEAD:,gas][good]
            for method in kinds:
                base,delta=fit_residual(inner_train,gas,h,features,labels,quality,method)
                for a in factors:
                    errors[method,a].append(float(np.mean(abs(actual-(base+a*delta)[good]))))
    kind,factor=min(errors,key=lambda key:(np.mean(errors[key]),key[1]))
    base,delta=fit_residual(group,gas,test,features,labels,quality,kind)
    return base+factor*delta,kind,factor


def metric(rows):
    y=np.array([r[0] for r in rows])
    p=np.array([r[1] for r in rows])
    hits=int(np.sum(abs(y-p)<=2))
    return dict(n=len(y),hits=hits,within2=hits/len(y),mae=float(np.mean(abs(y-p))),
                rmse=float(np.sqrt(np.mean((y-p)**2))))


def figures(point, labels, quality, forecasts):
    configure_fonts()
    names=("6C02059","6C02057")
    fig, axes = plt.subplots(2,2,figsize=(8.1,4.1),sharex="row",layout="constrained")
    for i,h in enumerate(names):
        for c,gas in enumerate(GASES):
            fig_ax=axes[i,c]
            x=(LEAD+np.arange(len(labels[h])-LEAD))*DT
            prediction=point[h,gas]
            fit=forecasts[h,gas]
            truth=labels[h][LEAD:,c]
            fig_ax.plot(x,np.where(quality[h][LEAD:,c],truth,np.nan),color="#253d56",lw=1.5,label="可核实测")
            fig_ax.plot(x,prediction,color="#c1743c",lw=1.1,label="仅光谱")
            fig_ax.plot(x,fit,color="#078282",lw=1.,alpha=.82,label="光谱+当时烟气")
            fig_ax.set_title(h+"  "+gas,fontsize=10)
            fig_ax.tick_params(labelsize=8)
            if i==1:
                fig_ax.set_xlabel("目标时刻/s",fontsize=9)
            fig_ax.grid(alpha=.16)
    axes[0,0].legend(fontsize=7,frameon=False,ncol=3)
    fig.savefig(FIGURES/"q3-forecast-comparison.pdf")
    plt.close(fig)


def main():
    path=HERE/"数据/气体可用工况_折内参数.json"
    meta=json.loads(path.read_text(encoding="utf-8"))
    spectrum=read_spectra(meta["source_sha256"])
    by_heat=defaultdict(list)
    for r in read(HERE/"数据/十炉全疑点遮蔽数据.csv"):
        by_heat[r["炉次"]].append(r)
    labels={key:np.array([[float(r[c+"_原值"]) for c in GASES] for r in rows]) for key,rows in by_heat.items()}
    quality={key:np.array([[r[c+"_遮蔽"]=="0" for c in GASES] for r in rows]) for key,rows in by_heat.items()}
    events=read(RESULTS/"问题二时差事件.csv")
    samples=[]
    choices=[]
    selected={}
    for h in sorted(spectrum):
        group=tuple(sorted(set(spectrum)-{h}))
        for c,gas in enumerate(GASES):
            past=[float(r["时间差"]) for r in events if r["炉次"] in group and r["气体"]==gas]
            lag=float(np.median(past)) if past else 10.
            features={name:optical_inputs(spectrum[name],lag) for name in spectrum}
            with threadpool_limits(limits=2):
                equal, weighted, weights=join_forecasts(group,c,h,features,labels,quality)
                residual, kind, factor=spectral_residual(group,c,h,features,labels,quality)
            time=pooled_time(group,c,h,quality,labels)
            choices.append(dict(炉次=h,信号=gas,时差=lag,训练炉权重=weights,残差模型=kind,残差权重=factor))
            selected[h,gas]=residual
            for i,vals in enumerate(zip(time,equal,weighted,residual,strict=True)):
                for name,p in zip(MODES,vals,strict=True):
                    samples.append(dict(炉次=h,气体=gas,方法=name,发布时间=i*DT,目标时间=(i+LEAD)*DT,
                                        评分=int(quality[h][i+LEAD,c]),实测=float(labels[h][i+LEAD,c]),预测=float(max(0,p))))
        print(h,flush=True)
    all_scores=defaultdict(list)
    for r in samples:
        if r["评分"]:
            a,p=r["实测"],r["预测"]
            all_scores[r["方法"],r["气体"],"十炉合并"].append((a,p))
            all_scores[r["方法"],r["气体"],r["炉次"]].append((a,p))
    side=read(HERE/"数据/气体可用工况_十折预测.csv")
    combined={(h,c):np.full(len(y)-LEAD,np.nan) for h,y in labels.items() for c in GASES}
    for r in side:
        h,gas=r["heat"],r["gas"]
        delay=float(r["delay_s"])
        target=round(float(r["target_s"])/DT)
        c=GASES.index(gas)
        a=float(r["actual"])
        p=float(r["predicted"])
        assert a==labels[h][target,c] and float(r["observed_s"])<=float(r["issue_s"])
        name="联合（当前烟气）" if delay==0 else "联合（烟气滞后5秒）"
        all_scores[name,gas,"原表全部"].append((a,p))
        if quality[h][target,c]:
            all_scores[name,gas,"十炉合并"].append((a,p))
            all_scores[name,gas,h].append((a,p))
        if delay==0:
            combined[h,gas][target-LEAD]=p
    results=[dict(方法=m,气体=g,范围=h,**metric(values)) for (m,g,h),values in all_scores.items()]
    write(RESULTS/"问题三仅光谱逐点留炉.csv",samples)
    write(RESULTS/"问题三各工况精度.csv",results)
    (RESULTS/"问题三分炉权重.json").write_text(json.dumps(choices,ensure_ascii=False,indent=2),encoding="utf-8")
    figures(selected,labels,quality,combined)
    print([r for r in results if r["范围"]=="十炉合并"])


if __name__=="__main__":
    main()
