"""Thực nghiệm HCV. Notebook gọi lại từng hàm của pipeline này."""
import hashlib
import json
import pickle
from pathlib import Path
from hcv_ml.imbalance import fit_variant
from tempfile import NamedTemporaryFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hcv_ml.gan_ml import MODELS
from hcv_ml.hcv_data import DATA, OUT, FEATURES, TARGET, SEX, Preprocessor, prepare, split, folds, metrics

GRID = {
    "knn": [dict(k=k, weighted=w) for w in (False, True) for k in (3, 5, 7, 9)],
    "logistic_regression": [dict(rate=r, iterations=n, balanced=b)
                            for b in (False, True) for r, n in ((.01, 500), (.05, 1000), (.1, 2000))],
    "random_forest": [dict(n_estimators=n, max_depth=d, min_samples_leaf=l, balanced=b)
                      for b in (False, True) for n, d, l in ((20, 3, 5), (50, 5, 3), (100, 8, 1))],
}


def save_figure(fig, name, out):
    fig.tight_layout()
    fig.savefig(out / (name + ".png"), dpi=115)
    plt.close(fig)


def describe(raw, out):
    out.mkdir(exist_ok=True, parents=True)
    num = raw[FEATURES].drop(columns="Sex")
    stats = num.describe().T
    q1, q3 = num.quantile(.25), num.quantile(.75)
    stats["outside_1.5_IQR"] = ((num < q1-1.5*(q3-q1)) | (num > q3+1.5*(q3-q1))).sum()
    stats.to_csv(out / "descriptive.csv")
    corr = num.corr()
    corr.to_csv(out / "correlation.csv")
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(corr, cmap="BrBG", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=50)
    ax.set_yticks(range(len(corr)), corr.columns)
    fig.colorbar(im, ax=ax, label="Tương quan Pearson")
    save_figure(fig, "correlation", out)
    axes = num.hist(figsize=(11, 8), bins=24, color="#22766c")
    save_figure(axes.flat[0].figure, "histograms", out)
    fig, axes = plt.subplots(3, 4, figsize=(13, 8))
    for name, ax in zip(num, axes.flat):
        groups = [raw.loc[raw.Category == c, name].dropna() for c in TARGET]
        ax.boxplot(groups)
        ax.set_xticks([1, 2, 3, 4], list("0123"))
        ax.set_title(name)
    axes.flat[-1].axis("off")
    fig.suptitle("Phân bố theo nhóm • trục ngang là mã lớp 0–3")
    save_figure(fig, "boxplots", out)
    return dict(raw=len(raw), counts=raw.Category.value_counts().to_dict(),
                missing=raw[FEATURES].isna().sum().to_dict(), dtypes=raw.dtypes.astype(str).to_dict(),
                duplicate_features=int(raw.duplicated(FEATURES).sum()),
                conflicting_groups=int((raw.groupby(FEATURES, dropna=False).Category.nunique()>1).sum()))


def tune(X, y, partitions):
    # Tái sử dụng cùng split và cùng phép biến đổi cho mọi ứng viên.
    cached = []
    for tr, va in partitions:
        prep = Preprocessor().fit(X[tr])
        cached.append((prep.transform(X[tr]), y[tr], prep.transform(X[va]), y[va]))
    history, best = [], {}
    for name, configs in GRID.items():
        trials = []
        for params in configs:
            scores = []
            for A, b, V, truth in cached:
                model = MODELS[name](**params).fit(A, b)
                scores.append(metrics(truth, model.predict(V))["macro_f1"])
            trials.append(dict(model=name, params=params, folds=scores,
                               mean=float(np.mean(scores)), std=float(np.std(scores))))
        history.extend(trials)
        best[name] = max(trials, key=lambda row: row["mean"])
    return best, history


def evaluate(X, y, tr, te, best):
    prep = Preprocessor().fit(X[tr])
    A, B = prep.transform(X[tr]), prep.transform(X[te])
    models, results = {}, {}
    majority = np.bincount(y[tr]).argmax()
    results["baseline"] = metrics(y[te], np.full(len(te), majority))
    for name, trial in best.items():
        if "method" in trial:
            models[name] = fit_variant(name, trial["params"], trial["method"], A, y[tr], 42)
        else:
            models[name] = MODELS[name](**trial["params"]).fit(A, y[tr])
        results[name] = metrics(y[te], models[name].predict(B))
    return prep, models, results


def save_run(raw, ids, tr, te, partitions, dataset, best, history, prep, models, results, out=OUT):
    summary = pd.DataFrame({k: {m: v for m, v in row.items() if not isinstance(v, list)}
                            for k, row in results.items()}).T
    summary.to_csv(out/"metrics.csv", index_label="model")
    ax = summary[["accuracy", "macro_f1", "balanced_accuracy"]].plot.bar(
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
        ax.set(title=name, xlabel="Dự đoán", ylabel="Nhãn thật", xticks=range(4), yticks=range(4))
    save_figure(fig, "confusion", out)
    fig, ax = plt.subplots()
    ax.plot(models["logistic_regression"].loss)
    ax.set(xlabel="Vòng lặp", ylabel="Tổng BCE có trọng số và L2")
    save_figure(fig, "loss", out)
    sample = raw.loc[ids[tr], FEATURES].dropna().iloc[0]
    dataset.update(usable=len(ids), train=len(tr), test=len(te), sample=sample.to_dict(),
                   sample_csv_row=int(sample.name)+2)
    info = dict(seed=42, feature_order=FEATURES, target=TARGET, sex=SEX,
                sha256=hashlib.sha256(DATA.read_bytes()).hexdigest(),
                train_csv_index=ids[tr].tolist(), test_csv_index=ids[te].tolist(),
                validation_csv_indices=[ids[tr[v]].tolist() for _, v in partitions],
                dataset=dataset, best=best, cv=history, metrics=results,
                preprocessing={k: v.tolist() for k,v in vars(prep).items()})
    (out/"run_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf8")
    # Một bundle duy nhất giúp Flask đọc cùng phiên bản mô hình, schema và kết quả.
    with NamedTemporaryFile(dir=out, delete=False) as f:
        pickle.dump(dict(info=info, prep=prep, models=models), f)
    Path(f.name).replace(out/"hcv.pkl")
    return summary


def run(out=OUT, research=OUT):
    raw = pd.read_csv(DATA)
    dataset = describe(raw, out)
    X, y, ids = prepare(raw)
    tr, te = split(y)
    partitions = list(folds(y[tr]))
    # Chốt bằng CV đã lưu; dữ liệu test chỉ dùng sau bước này.
    initial = json.loads((OUT/"initial"/"run_info.json").read_text(encoding="utf8"))
    assert initial["sha256"] == hashlib.sha256(DATA.read_bytes()).hexdigest()
    assert ids[tr].tolist() == initial["train_csv_index"]
    assert ids[te].tolist() == initial["test_csv_index"]
    assert [ids[tr[v]].tolist() for _, v in partitions] == initial["validation_csv_indices"]
    history = json.loads((research/"imbalance.json").read_text(encoding="utf8"))["trials"]
    best = {}
    for name in MODELS:
        # Nếu đồng điểm giữ ứng viên đầu tiên (ROS 35% trước 100%).
        trial = max((t for t in history if t["model"] == name), key=lambda t: t["mean"])
        best[name] = dict(model=name, params=initial["best"][name]["params"],
                          method=trial["method"], mean=trial["mean"], std=trial["sd"])
    prep, models, results = evaluate(X, y, tr, te, best)
    return save_run(raw, ids, tr, te, partitions, dataset, best, history, prep, models, results, out)


if __name__ == "__main__":
    print(run().round(4))
