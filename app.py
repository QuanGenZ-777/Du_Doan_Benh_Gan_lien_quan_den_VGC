import math
from hcv_ml.labels import STAGES, DECODE
from hcv_ml.bundle import load_bundle

import numpy as np
import pandas as pd
from flask import Flask, abort, jsonify, render_template, request, send_from_directory

from hcv_ml.gan_ml import MODEL_NAMES, MODELS, KNN, LogisticOvR

from hcv_ml.hcv_data import Preprocessor, prepare, TARGET, DATA, DISCLAIMER, FEATURES, LABELS, OUT, SHORT, FIELD_NAMES, VERSION, BINARY, read_data

METHOD_NAMES = {"original":"Dữ liệu gốc"}
FIGURES = {"boxplots", "correlation", "histograms", "comparison", "loss", "confusion"}


def validate(body, features):
    if not isinstance(body, dict) or not isinstance(body.get("features"), dict):
        raise ValueError("Cần gửi đối tượng JSON có trường features.")
    name, fields = body.get("model"), body["features"]
    if not isinstance(name, str) or name not in (*MODEL_NAMES, "all"):
        raise ValueError("Chọn mô hình hợp lệ.")
    if set(fields) != set(features):
        raise ValueError("Kiểm tra danh sách trường: " + ", ".join(sorted(set(fields) ^ set(features))))
    row = []
    for feature in features:
        v = fields[feature]
        if type(v) not in (float, int) or not math.isfinite(v) or v < 0:
            raise ValueError(f"{feature} phải là số hữu hạn không âm.")
        if feature in BINARY and v not in (1, 2):
            raise ValueError(f"{feature} dùng mã CSV 1 hoặc 2.")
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
                    candidate = load_bundle(f)
                    if candidate["info"].get("version") != VERSION:
                        abort(503, description="Sai phiên bản mô hình. Hãy chạy train_and_build.py.")
                    bundle = candidate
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
        features=info["feature_order"]
        samples = []
        if request.path == "/prediction":
            rows = read_data().loc[info["test_csv_index"]].dropna(subset=features)
            for _, row in rows.iterrows():
                samples.append(dict(id=int(row.name)+2, label=int(row[TARGET]),
                                    features=row[features].to_dict()))
        return render_template("index.html", samples=samples, page=request.path, info=info, data=info["dataset"],
                               names=MODEL_NAMES, methods=METHOD_NAMES, fields={key:FIELD_NAMES[key] for key in features}, binary=BINARY, groups=LABELS, short=SHORT, stages=STAGES, dictionary=FIELD_NAMES,
                               disclaimer=DISCLAIMER)

    @app.post("/api/training")
    def training():
        name = request.args.get("model")
        if name not in MODEL_NAMES:
            return jsonify(error="Chọn thuật toán hợp lệ."), 400
        info = load()["info"]
        config = info["best"][name]
        features=info["feature_order"]
        raw = read_data()
        X, y, indices = prepare(raw.loc[info["train_csv_index"]],features)
        prep = Preprocessor(features).fit(X)
        Z = prep.transform(X)
        result = dict(labels=SHORT, train=len(y), counts=np.bincount(y).tolist())
        ids = indices+2
        result["points"] = [dict(id=int(i), label=int(c), alt=float(z[features.index("ALT 1")]), ast=float(z[features.index("AST 1")]))
                            for i, c, z in zip(ids, y, Z)]
        if name == "logistic_regression":
            A, target = Z, y
            model = LogisticOvR(**config["params"])
            stable = 0
            checkpoints = []
            ast_index = features.index("AST 1")
            for epoch, step in model.training_steps(A, target):
                if not step.startswith("self.b -="):
                    continue
                if epoch in (1, 2, 10, 50, 200, 500) or epoch == model.iterations:
                    checkpoints.append(dict(epoch=epoch, ast=model.w[ast_index].tolist(),
                                            bias=model.b.tolist(),
                                            scores=model.predict_proba(Z[:1])[0].tolist()))
            for point, scores in zip(result["points"], model.predict_proba(Z)):
                point["scores"] = scores.tolist()
            return jsonify(**result, loss=model.loss, converged=stable >= 10, fit_size=len(A),
                           checkpoints=checkpoints, example_id=int(ids[0]), example_label=int(y[0]),
                           rate=model.rate, l2=model.l2)

        if name == "knn":
            model = KNN(**config["params"]).fit(Z, y)
        else:
            model = MODELS[name](**config["params"]).fit(Z,y)
        # Mẫu test chỉ xuất hiện sau fit để minh họa bước suy luận.
        sample = raw.loc[info["test_csv_index"]].dropna(subset=features).sort_index().iloc[0]
        values = sample[features].to_dict()
        row = prep.transform(np.array([list(values.values())], dtype=float))[0]
        result["sample"] = int(sample.name)+2
        if name == "knn":
            distance = np.linalg.norm(model.X - row, axis=1)
            nearest = np.argsort(distance, kind="stable")[:max(12,model.k)]
            source_ids = ids
            result["query"] = dict(alt=float(row[features.index("ALT 1")]), ast=float(row[features.index("AST 1")]))
            return jsonify(**result, k=model.k, weighted=model.weighted, dimension=len(features), fit_size=len(model.y),
                           neighbors=[dict(id=int(source_ids[i]), distance=float(distance[i]), label=int(model.y[i])) for i in nearest],
                           knn_scores=model.predict_proba(row[None, :])[0].tolist())

        def describe_node(node, depth=0):
            if "counts" in node:
                return {"text": SHORT[int(np.argmax(node["counts"]))]}
            result = {"text": f"{features[node['feature']]} ≤ {node['threshold']:.2f}"}
            if depth < 2:
                result["children"] = [describe_node(node[key], depth+1) for key in ("left", "right")]
            return result

        root = model.trees[0]
        def class_counts(node):
            if "counts" in node:
                return np.array(node["counts"])
            return class_counts(node["left"]) + class_counts(node["right"])

        left_counts = class_counts(root["left"])
        right_counts = class_counts(root["right"])
        node = root
        path = []
        while "feature" in node:
            feature = node["feature"]
            value = float(row[feature])
            left = bool(value <= node["threshold"])
            path.append(dict(feature=features[feature], value=value,
                             threshold=float(node["threshold"]), left=left))
            node = node["left" if left else "right"]
        for point, z in zip(result["points"], Z):
            point["split_value"] = float(z[root["feature"]])
            point["tree_label"] = int(model.tree_vote(root, z))
        result["root"] = dict(feature=features[root["feature"]], threshold=float(root["threshold"]),
                              left_counts=left_counts.tolist(), right_counts=right_counts.tolist(),
                              query_value=float(row[root["feature"]]))
        return jsonify(**result, fit_size=len(y), tree=describe_node(model.trees[0]), query_path=path,
                       votes=[int(model.tree_vote(tree, row)) for tree in model.trees])

    @app.get("/figures/<name>.png")
    def figure(name):
        if name not in FIGURES:
            abort(404)
        return send_from_directory(out, name+".png")

    @app.get("/api/models")
    def models():
        return jsonify(models=list(load()["models"]), labels={s["raw"]:s["vi"] for s in STAGES}, stages=STAGES, feature_order=load()["info"]["feature_order"], version=VERSION, configurations=load()["info"]["best"])

    @app.get("/api/metrics")
    def metrics_api():
        return jsonify(load()["info"]["metrics"])

    @app.get("/api/dataset")
    def dataset_api():
        return jsonify(load()["info"]["dataset"])

    @app.post("/api/predict")
    def predict():
        try:
            features=load()["info"]["feature_order"]
            name, row = validate(request.get_json(silent=True), features)
        except (ValueError, OverflowError) as e:
            return jsonify(error=str(e)), 400
        state = load()
        prep = state["prep"]
        outside = [f for f, flag in zip(features, ((row < prep.low) | (row > prep.high))[0]) if flag]
        answers = []
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                X = prep.transform(row)
                for key in (MODEL_NAMES if name == "all" else [name]):
                    scores = state["models"][key].predict_proba(X)[0]
                    label = int(scores.argmax())
                    answers.append(dict(model=key, model_code=label, label=DECODE[label], label_text=LABELS[label], scores=scores.tolist(),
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
