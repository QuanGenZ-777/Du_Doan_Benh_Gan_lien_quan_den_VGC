"""Thực nghiệm HCV. Notebook gọi lại từng hàm của pipeline này."""
import hashlib
import json
import pickle
from pathlib import Path
from time import perf_counter
from tempfile import NamedTemporaryFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hcv_ml.labels import STAGES, SHORT
from hcv_ml.gan_ml import MODELS, MODEL_NAMES
from hcv_ml.hcv_data import DATA, OUT, FEATURES, TARGET, GROUPS, FIELD_NAMES, VERSION, read_data, Preprocessor, prepare, split, folds, metrics

GRID = {
    "knn": [dict(k=k, weighted=w) for w in (False, True) for k in (1, 3, 5, 7, 9, 11, 15, 21)],
    "logistic_regression": [dict(rate=r, iterations=n, l2=l2)
                            for r,n,l2 in ((.03, 250, .001), (.1, 600, .001), (.1, 600, .01))],
    "random_forest": [dict(n_estimators=n, max_depth=d, min_samples_leaf=l,
                           min_samples_split=m, max_features=f)
                      for n,d,l,m,f in ((16,3,5,12,2),(28,5,3,8,3),(40,8,2,4,4))],
}


def save_figure(fig, name, out):
    fig.tight_layout()
    fig.savefig(out / (name + ".png"), dpi=115)
    plt.close(fig)


def describe(raw, out):
    out.mkdir(exist_ok=True, parents=True)
    num = raw.drop(columns=TARGET)
    stats = num.describe().T
    stats["zeros"] = (num == 0).sum()
    stats["fives"] = (num == 5).sum()
    q1,q3=num.quantile(.25),num.quantile(.75)
    stats["outside_IQR"] = ((num<q1-1.5*(q3-q1)) | (num>q3+1.5*(q3-q1))).sum()
    stats.to_csv(out/"descriptive.csv")
    corr = raw.corr()
    corr.to_csv(out/"correlation.csv")
    axes = raw[FEATURES].hist(figsize=(16,12),bins=15)
    save_figure(axes.flat[0].figure, "histograms", out)
    fig, ax = plt.subplots(figsize=(11,9))
    im=ax.imshow(raw[FEATURES].corr(),vmin=-1,vmax=1,cmap="BrBG")
    ax.set_xticks(range(len(FEATURES)),FEATURES,rotation=90,fontsize=8)
    ax.set_yticks(range(len(FEATURES)),FEATURES,fontsize=8);fig.colorbar(im,ax=ax)
    save_figure(fig,"correlation",out)
    fig,axes=plt.subplots(2,3,figsize=(10,6))
    for ax,key in zip(axes.flat,["Age","WBC","Plat","AST 1","ALT 1","RNA Base"]):
        boxes=ax.boxplot([raw.loc[raw[TARGET]==s["raw"],key] for s in STAGES], patch_artist=True)
        for box, stage in zip(boxes["boxes"], STAGES):
            box.set_facecolor(stage["color"])
        ax.set_xticks(range(1,5),SHORT,rotation=20,fontsize=7)
        ax.set_title(key);ax.set_xlabel("Giai đoạn xơ hóa gan")
    save_figure(fig,"boxplots",out)
    return dict(raw=len(raw),counts={str(c):int(n) for c,n in raw[TARGET].value_counts().sort_index().items()},
                missing=raw.isna().sum().to_dict(),duplicates=int(raw.duplicated().sum()),
                dtypes=raw.dtypes.astype(str).to_dict(),
                ranges={key:[float(num[key].min()),float(num[key].max())] for key in num},
                zeros=stats.zeros.to_dict(), fives=stats.fives.to_dict(),
                excluded=[c for c in num if c not in FEATURES])


def tune(X, y, partitions, features):
    cached = []
    for tr, va in partitions:
        prep = Preprocessor(features).fit(X[tr])
        cached.append((prep.transform(X[tr]), y[tr], prep.transform(X[va]), y[va]))
    trials = []
    for name, configs in GRID.items():
        for params in configs:
            scores = []
            for A,b,V,truth in cached:
                model=MODELS[name](**params).fit(A,b)
                scores.append(metrics(truth,model.predict(V)))
            f1=[s["macro_f1"] for s in scores]
            trials.append(dict(model=name, params=params, folds=scores, mean=float(np.mean(f1)), std=float(np.std(f1))))
    return trials


def save_metric_figures(summary, results, out):
    labels = {"baseline": "Luôn chọn lớp đa số", **MODEL_NAMES}
    ax = summary.rename(index=labels)[["accuracy", "macro_f1", "balanced_accuracy"]].plot.bar(
        rot=12, ylim=(0, 1.05), color=["#1c6762", "#d18443", "#8fbed2"])
    ax.set_ylabel("Điểm trên tập test")
    save_figure(ax.figure, "comparison", out)
    fig, axes = plt.subplots(2, 2, figsize=(9, 8))
    for (name, row), ax in zip(results.items(), axes.flat):
        cm = row["confusion_matrix"]
        ax.imshow(cm, cmap="Blues")
        for i in range(4):
            for j in range(4):
                ax.text(j, i, cm[i][j], ha="center", va="center",
                        color="white" if cm[i][j] > np.max(cm)/2 else "black")
        ax.set(title=labels.get(name, name), xlabel="Dự đoán", ylabel="Nhãn thật", xticks=range(4), yticks=range(4), xticklabels=SHORT, yticklabels=SHORT)
        ax.tick_params(axis="x",labelrotation=18,labelsize=8)
    save_figure(fig, "confusion", out)


def run(out=OUT):
    raw=read_data()
    X,y,ids=prepare(raw)
    tr,te=split(y)
    partitions=list(folds(y[tr]))
    history=[]
    candidates={}
    group_scores={}
    for group,features in GROUPS.items():
        cols=[FEATURES.index(f) for f in features]
        trials=tune(X[tr][:,cols],y[tr],partitions,features)
        for trial in trials:
            trial["group"]=group
        history.extend(trials)
        candidates[group]={key:max((t for t in trials if t["model"]==key),key=lambda t:t["mean"]) for key in MODELS}
        group_scores[group]=float(np.mean([t["mean"] for t in candidates[group].values()]))
    # One common input form. Prefer the simpler panel within 0.01 mean CV Macro F1.
    group=next(g for g in GROUPS if group_scores[g]>=max(group_scores.values())-.01)
    features=GROUPS[group]
    X=X[:,[FEATURES.index(f) for f in features]]
    prep=Preprocessor(features).fit(X[tr])
    A,V=prep.transform(X[tr]),prep.transform(X[te])
    models,best={},{}
    results={"baseline":metrics(y[te],np.full(len(te),np.bincount(y[tr]).argmax()))}
    for key,trial in candidates[group].items():
        best[key]={k:v for k,v in trial.items() if k!="folds"}
        best[key]["method"]="original"
        start=perf_counter()
        model=MODELS[key](**trial["params"]).fit(A,y[tr])
        elapsed=perf_counter()-start
        start=perf_counter()
        pred=model.predict(V)
        results[key]=metrics(y[te],pred)
        best[key].update(fit_seconds=elapsed,predict_seconds=perf_counter()-start)
        models[key]=model
    dataset=describe(raw,out)
    dataset.update(train=len(tr),test=len(te),usable=len(y),sample=raw.loc[ids[tr[0]],features].to_dict())
    info=dict(version=VERSION,seed=42,feature_order=features,group=group,group_scores=group_scores,
              label_order=[s["raw"] for s in STAGES], stages=STAGES,sha256=hashlib.sha256(DATA.read_bytes()).hexdigest(),
              train_csv_index=ids[tr].tolist(),test_csv_index=ids[te].tolist(),
              validation_csv_indices=[ids[tr[v]].tolist() for _,v in partitions],
              metrics=results,cv=history,best=best,dataset=dataset,
              preprocessing={k:v.tolist() for k,v in vars(prep).items() if isinstance(v,np.ndarray)})
    summary=pd.DataFrame({k:{m:v for m,v in r.items() if not isinstance(v,list)} for k,r in results.items()}).T
    summary.to_csv(out/"metrics.csv",index_label="model")
    save_metric_figures(summary,results,out)
    fig,ax=plt.subplots();ax.plot(np.arange(1,len(models["logistic_regression"].loss)+1),models["logistic_regression"].loss)
    ax.set(xlabel="Vòng học",ylabel="BCE + L2");save_figure(fig,"loss",out)
    (out/"run_info.json").write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding="utf8")
    with NamedTemporaryFile(dir=out,delete=False) as f:
        pickle.dump(dict(info=info,prep=prep,models=models),f)
    Path(f.name).replace(out/"hcv.pkl")
    return summary

if __name__=="__main__":
    print(run().round(4))
