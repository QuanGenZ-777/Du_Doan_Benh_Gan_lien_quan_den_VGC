import math
from hcv_ml.bundle import load_bundle

import numpy as np
import pandas as pd
from flask import Flask, abort, jsonify, render_template, request, send_from_directory

from hcv_ml.gan_ml import KNN, LogisticOvR
from hcv_ml.imbalance import fit_variant, oversample_indices
from hcv_ml.hcv_data import Preprocessor, prepare, TARGET, DATA, DISCLAIMER, FEATURES, LABELS, OUT, SEX, SHORT

NAMES = {"knn": "KNN", "logistic_regression": "Logistic Regression OvR", "random_forest": "Random Forest"}
METHOD_NAMES = {"ros_0.35": "ROS 35%", "ros_0.15": "ROS 15%",
                "balanced_bootstrap": "Balanced Bootstrap"}
FIELD_NAMES = ["Tuổi (năm)", "Giới tính", "Albumin", "Phosphatase kiềm", "Alanine aminotransferase",
               "Aspartate aminotransferase", "Bilirubin", "Cholinesterase", "Cholesterol",
               "Creatinine", "Gamma-glutamyl transferase", "Protein toàn phần"]
FIGURES = {"boxplots", "correlation", "histograms", "comparison", "loss", "confusion"}


def validate(body):
    if not isinstance(body, dict) or not isinstance(body.get("features"), dict):
        raise ValueError("Cần gửi đối tượng JSON có trường features.")
    name, fields = body.get("model"), body["features"]
    if name not in (*NAMES, "all"):
        raise ValueError("Chọn mô hình hợp lệ.")
    if set(fields) != set(FEATURES):
        raise ValueError("Cần đúng 12 trường. Kiểm tra: " + ", ".join(sorted(set(fields) ^ set(FEATURES))))
    row = []
    for feature in FEATURES:
        v = fields[feature]
        if feature == "Sex":
            if v not in ("m", "f"):
                raise ValueError("Sex nhận f hoặc m.")
            v = SEX[v]
        elif type(v) not in (float, int) or not math.isfinite(v) or v < 0:
            raise ValueError(f"{feature} phải là số hữu hạn không âm.")
        if feature == "Age" and (v > 120 or v != int(v)):
            raise ValueError("Nhập tuổi nguyên từ 0 đến 120 năm.")
        row.append(v)
    return name, np.array([row], dtype=float)


def create_app(out=OUT):
    app = Flask(__name__)
    bundle = None

    def load():
        nonlocal bundle
        if bundle is None:
            try:
                # Chỉ nạp file nội bộ do train_and_build tạo.
                with (out/"hcv.pkl").open("rb") as f:
                    bundle = load_bundle(f)
            except FileNotFoundError:
                abort(503, description="Thiếu mô hình. Hãy chạy python train_and_build.py.")
        return bundle

    @app.errorhandler(503)
    def unavailable(error):
        return jsonify(error=error.description), 503

    @app.get("/")
    @app.get("/dataset")
    @app.get("/prediction")
    @app.get("/training")
    @app.get("/evaluation")
    def page():
        info = load()["info"]
        names = {key: f"{title} · {METHOD_NAMES[info['best'][key]['method']]}"
                 for key, title in NAMES.items()}
        samples = []
        if request.path == "/prediction":
            rows = pd.read_csv(DATA).loc[info["test_csv_index"]].dropna(subset=FEATURES)
            for category, group in rows.sort_values("Unnamed: 0").groupby("Category"):
                row = group.iloc[0]
                samples.append(dict(id=int(row["Unnamed: 0"]), label=TARGET[category],
                                    group=category, features=row[FEATURES].to_dict()))
        return render_template("index.html", samples=samples, page=request.path, info=info, data=info["dataset"],
                               names=names, fields=dict(zip(FEATURES, FIELD_NAMES)), short=SHORT,
                               disclaimer=DISCLAIMER)

    @app.post("/api/training")
    def training():
        name = request.args.get("model")
        if name not in NAMES:
            return jsonify(error="Chọn thuật toán hợp lệ."), 400
        info = load()["info"]
        config = info["best"][name]
        raw = pd.read_csv(DATA)
        X, y, indices = prepare(raw.loc[info["train_csv_index"]])
        prep = Preprocessor().fit(X)
        Z = prep.transform(X)
        result = dict(labels=SHORT, train=len(y), counts=np.bincount(y).tolist())
        ids = raw.loc[indices, "Unnamed: 0"].to_numpy(int)
        result["points"] = [dict(id=int(i), label=int(c), alt=float(z[4]), ast=float(z[5]))
                            for i, c, z in zip(ids, y, Z)]
        if config["method"].startswith("ros_"):
            ratio = float(config["method"].removeprefix("ros_"))
            # Cùng một chỉ số cho đặc trưng, nhãn và ID của người cho mẫu.
            sampled = oversample_indices(y, ratio, info["seed"])

        if name == "logistic_regression":
            A, target = Z[sampled], y[sampled]
            model = LogisticOvR(**config["params"])
            stable = 0
            for epoch, step in model.training_steps(A, target):
                if step.startswith("self.b -=") and epoch > 1:
                    change = abs(model.loss[-1] - model.loss[-2])
                    stable = stable + 1 if change < 0.0001 else 0
                    if stable >= 10:
                        break
            for point, scores in zip(result["points"], model.predict_proba(Z)):
                point["scores"] = scores.tolist()
            return jsonify(**result, loss=model.loss, converged=stable >= 10, fit_size=len(A))

        if name == "knn":
            model = KNN(**config["params"]).fit(Z[sampled], y[sampled])
        else:
            model = fit_variant(name, config["params"], config["method"], Z, y, info["seed"])
        # Mẫu test chỉ xuất hiện sau fit để minh họa bước suy luận.
        sample = raw.loc[info["test_csv_index"]].dropna(subset=FEATURES).sort_values("Unnamed: 0").iloc[0]
        values = sample[FEATURES].to_dict()
        values["Sex"] = SEX[values["Sex"]]
        row = prep.transform(np.array([list(values.values())], dtype=float))[0]
        result["sample"] = int(sample["Unnamed: 0"])
        if name == "knn":
            distance = np.linalg.norm(model.X - row, axis=1)
            nearest = np.argsort(distance, kind="stable")[:12]
            source_ids = ids[sampled]
            result["query"] = dict(alt=float(row[4]), ast=float(row[5]))
            return jsonify(**result, k=model.k, fit_size=len(model.y),
                           neighbors=[dict(id=int(source_ids[i]), distance=float(distance[i]), label=int(model.y[i])) for i in nearest],
                           knn_scores=model.predict_proba(row[None, :])[0].tolist())

        def describe_node(node, depth=0):
            if "counts" in node:
                return {"text": SHORT[int(np.argmax(node["counts"]))]}
            result = {"text": f"{FEATURES[node['feature']]} ≤ {node['threshold']:.2f}"}
            if depth < 2:
                result["children"] = [describe_node(node[key], depth+1) for key in ("left", "right")]
            return result

        root = model.trees[0]
        for point, z in zip(result["points"], Z):
            point["split_value"] = float(z[root["feature"]])
            point["tree_label"] = int(model.tree_vote(root, z))
        result["root"] = dict(feature=FEATURES[root["feature"]], threshold=float(root["threshold"]))
        return jsonify(**result, fit_size=len(y), tree=describe_node(model.trees[0]),
                       votes=[int(model.tree_vote(tree, row)) for tree in model.trees])

    @app.get("/figures/<name>.png")
    def figure(name):
        if name not in FIGURES:
            abort(404)
        return send_from_directory(out, name+".png")

    @app.get("/api/models")
    def models():
        return jsonify(models=list(load()["models"]), labels=LABELS, configurations=load()["info"]["best"])

    @app.get("/api/metrics")
    def metrics_api():
        return jsonify(load()["info"]["metrics"])

    @app.get("/api/dataset")
    def dataset_api():
        return jsonify(load()["info"]["dataset"])

    @app.post("/api/predict")
    def predict():
        try:
            name, row = validate(request.get_json(silent=True))
        except (ValueError, OverflowError) as e:
            return jsonify(error=str(e)), 400
        state = load()
        prep = state["prep"]
        outside = [f for f, flag in zip(FEATURES, ((row < prep.low) | (row > prep.high))[0]) if flag]
        answers = []
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                X = prep.transform(row)
                for key in (NAMES if name == "all" else [name]):
                    scores = state["models"][key].predict_proba(X)[0]
                    label = int(scores.argmax())
                    answers.append(dict(model=key, label=label, label_text=LABELS[label], scores=scores.tolist(),
                                        score_type="sigmoid_ovr" if key=="logistic_regression" else "vote_share",
                                        disclaimer=DISCLAIMER))
        except FloatingPointError:
            return jsonify(error="Giá trị vượt khả năng tính toán. Kiểm tra lại thang đo."), 400
        result = dict(model="all", results=answers) if name=="all" else answers[0]
        return jsonify(**{**result, "outside_train": outside, "disclaimer": DISCLAIMER})

    return app


app = create_app()
if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)
