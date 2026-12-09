import pickle
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from hcv_ml.bundle import load_bundle
from app import create_app
from hcv_ml.gan_ml import KNN, LogisticOvR, RandomForest
from hcv_ml.hcv_data import DATA, OUT, FEATURES, TARGET, read_data, prepare, split, folds, Preprocessor, metrics


class PipelineTests(unittest.TestCase):
    def test_split_and_folds(self):
        X, y, _ = prepare(pd.read_csv(DATA))
        tr, te = split(y)
        np.testing.assert_array_equal(tr, split(y)[0])
        self.assertEqual(set(tr) & set(te), set())
        self.assertEqual(len(set(tr) | set(te)), len(X))
        self.assertEqual(set(y[te]), set(range(4)))
        seen = []
        for a, v in folds(y[tr]):
            seen.extend(v)
            self.assertFalse(set(a) & set(v))
            self.assertEqual(set(y[tr[v]]), set(range(4)))
            self.assertEqual(set(y[tr[a]]), set(range(4)))
        self.assertEqual(sorted(seen), list(range(len(tr))))

    def test_schema(self):
        raw = pd.read_csv(DATA).iloc[:3].copy()
        repeated = pd.concat([raw, raw]).reset_index(drop=True)
        self.assertEqual(len(prepare(repeated)[0]), 3)
        repeated.loc[3, TARGET] = 5
        with self.assertRaises(ValueError):
            prepare(repeated)
        raw.loc[0, "Gender"] = 9
        with self.assertRaises(ValueError):
            prepare(raw)
        full = read_data()
        self.assertEqual(full.shape,(1385,29))
        self.assertEqual(full[TARGET].value_counts().sort_index().tolist(),[336,332,355,362])

    def test_train_only_scaler(self):
        prep = Preprocessor().fit(np.array([[1.,1,4],[3,1,4],[np.nan,0,4]]))
        np.testing.assert_array_equal(prep.fill, [2,1,4])
        actual = prep.transform(np.array([[500.,np.nan,4],[np.nan,1,4]]))
        self.assertTrue(np.isfinite(actual).all())
        self.assertEqual(actual[1,0], 0)
        self.assertEqual(actual[0,2], 0)
        self.assertEqual(prep.mean[0], 2)

    def test_metrics(self):
        result = metrics([0,1,2,3], [0,0,2,2])
        self.assertEqual(result["accuracy"], .5)
        self.assertEqual(result["macro_f1"], 1/3)
        self.assertEqual(result["support"], [1]*4)

    def test_cv_imputation_uses_only_fold_training_rows(self):
        from train_and_build import tune
        X, y, _ = prepare(pd.read_csv(DATA))
        tr, _ = split(y)
        partitions = list(folds(y[tr]))
        observed = []
        original_fit = Preprocessor.fit

        def record_fit(prep, rows):
            observed.append(rows.copy())
            return original_fit(prep, rows)

        with patch("train_and_build.GRID", {"knn":[{"k":3}]}), patch.object(Preprocessor, "fit", record_fit):
            tune(X[tr], y[tr], partitions, FEATURES)
        self.assertEqual(len(observed), len(partitions))
        for rows, (a, _) in zip(observed, partitions):
            np.testing.assert_array_equal(rows, X[tr[a]])

    def test_knn(self):
        X = [[0.],[0.],[5.],[6.]]
        model = KNN(3, True).fit(X, [2,1,3,3])
        np.testing.assert_array_equal(model.predict_proba([[0.]]), [[0,.5,.5,0]])
        self.assertEqual(model.predict([[0.]])[0], 1)
        for k in (0, 5, 1.5):
            with self.assertRaises(ValueError):
                KNN(k).fit(X, [0]*4)
        with self.assertRaises(ValueError):
            model.predict([[0.,0.]])
        with self.assertRaises(ValueError):
            KNN(1).fit(X, [4]*4)

    def test_models_and_serialization(self):
        X = np.repeat(np.eye(4), 8, axis=0)
        y = np.repeat(np.arange(4), 8)
        for m in [KNN(3), LogisticOvR(), RandomForest(30)]:
            m.fit(X, y)
            np.testing.assert_array_equal(m.predict(X), y)
            loaded = pickle.loads(pickle.dumps(m))
            np.testing.assert_array_equal(m.predict_proba(X), loaded.predict_proba(X))
            if isinstance(m, LogisticOvR):
                self.assertLess(m.loss[-1], m.loss[0])

    def test_pure_leaf(self):
        forest = RandomForest(2).fit([[1.],[3.]], [2,2])
        self.assertEqual(forest.trees[0], {"counts":[0,0,2,0]})


class WebTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = create_app().test_client()
        cls.sample = cls.client.get("/api/dataset").json["sample"]

    def post(self, model="all", **changes):
        return self.client.post("/api/predict", json={"model":model,"features":{**self.sample, **changes}})

    def test_routes(self):
        for path in ("/","/dataset","/prediction","/evaluation","/api/models",
                     "/api/metrics","/api/dataset","/figures/confusion.png","/static/script.js"):
            with self.client.get(path) as response:
                self.assertEqual(response.status_code, 200, path)

    def test_predictions_match_pipeline(self):
        with (OUT/"hcv.pkl").open("rb") as f:
            bundle = load_bundle(f)
        row = self.sample
        X = bundle["prep"].transform(np.array([[row[k] for k in bundle["info"]["feature_order"]]]))
        all_results = self.post().json["results"]
        self.assertEqual(len(all_results), 3)
        for answer in all_results:
            name = answer["model"]
            individual = self.post(name).json
            np.testing.assert_array_equal(individual["scores"], bundle["models"][name].predict_proba(X)[0])
            self.assertEqual(answer["scores"], individual["scores"])
            self.assertEqual(individual["label"], 1+np.argmax(individual["scores"]))
        self.assertIn("Age", self.post(Age=100).json["outside_train"])

    def test_stage_mapping_and_preprocessing(self):
        from hcv_ml.labels import ENCODE, DECODE, STAGES
        from hcv_ml.hcv_data import read_data, prepare, TARGET
        frame = read_data()
        _, y, ids = prepare(frame)
        self.assertEqual(ENCODE, {1:0, 2:1, 3:2, 4:3})
        np.testing.assert_array_equal([DECODE[i] for i in y], frame.loc[ids,TARGET])
        self.assertEqual(self.client.get("/api/models").json["stages"], STAGES)
        for stage in STAGES:
            self.assertEqual(DECODE[stage["code"]], stage["raw"])
            self.assertEqual(stage["vi"], f"Giai đoạn xơ hóa gan {stage['raw']}")

    def test_scores_confusion_and_decoding_all_test_samples(self):
        from hcv_ml.hcv_data import read_data, TARGET
        from hcv_ml.labels import STAGES
        with (OUT/"hcv.pkl").open("rb") as f:
            bundle = load_bundle(f)
        info = bundle["info"]
        rows = read_data().loc[info["test_csv_index"]]
        X = bundle["prep"].transform(rows[info["feature_order"]].to_numpy())
        for key, model in bundle["models"].items():
            scores = model.predict_proba(X)
            codes = model.predict(X)
            np.testing.assert_array_equal(codes, scores.argmax(axis=1))
            cm = [[int(((rows[TARGET].to_numpy()==s["raw"]) & (codes==t["code"])).sum())
                   for t in STAGES] for s in STAGES]
            self.assertEqual(cm, info["metrics"][key]["confusion_matrix"])
            for stage in STAGES:
                i = np.flatnonzero(codes==stage["code"])[0]
                answer = self.post(key, **rows.iloc[i][info["feature_order"]].to_dict()).json
                self.assertEqual((answer["model_code"],answer["label"],answer["label_text"]),
                                 (stage["code"],stage["raw"],stage["vi"]))
                np.testing.assert_allclose(answer["scores"],scores[i])

    def test_reject_invalid(self):
        for changes in [dict(Gender="x"),dict(Gender=[]),dict(Gender=3),dict(Age=121),dict(Age=2.2),
                        dict(BMI=True),dict(WBC=-1),dict(Plat=float("inf")),
                        dict(RBC=float("nan")),dict(HGB=None),dict(BMI=""),dict(extra=1),
                        dict(BMI=1e308)]:
            self.assertEqual(self.post(**changes).status_code, 400)
        for model in ("",[],None):
            self.assertEqual(self.post(model).status_code, 400)
        for payload in ({"model":"knn","features":{}},[],{}):
            self.assertEqual(self.client.post("/api/predict",json=payload).status_code, 400)

    def test_training_trace(self):
        for model in ("knn","logistic_regression","random_forest"):
            response=self.client.post("/api/training?model="+model)
            self.assertEqual(response.status_code,200)
            trace=response.json
            self.assertEqual(trace["fit_size"],1108)
            if model=="knn":
                self.assertEqual(trace["k"],9)
                self.assertEqual(len(trace["knn_scores"]),4)
            if model=="random_forest":
                self.assertEqual(len(trace["votes"]),40)
        self.assertEqual(self.client.get("/api/models").json["version"],"uci503-week1-v1")

    def test_missing_artifact(self):
        with tempfile.TemporaryDirectory() as d:
            client = create_app(Path(d)).test_client()
            res = client.post("/api/predict", json=dict(model="all",features=self.sample))
            self.assertEqual(res.status_code, 503)
            self.assertIn("train_and_build.py", res.json["error"])


if __name__ == "__main__":
    unittest.main()
