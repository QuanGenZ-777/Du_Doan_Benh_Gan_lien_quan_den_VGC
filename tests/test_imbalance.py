import unittest

import numpy as np

from hcv_ml.imbalance import oversample


class SamplingTests(unittest.TestCase):
    def test_counts_source_and_repeatability(self):
        y = np.repeat(np.arange(4), [20, 2, 3, 5])
        X = np.arange(len(y))[:, None]
        for ratio, counts in [(0.35, [20, 7, 7, 7]), (1, [20]*4)]:
            A, b = oversample(X, y, ratio, 42)
            np.testing.assert_array_equal(np.bincount(b), counts)
            np.testing.assert_array_equal(A[:len(y)], X)
            np.testing.assert_array_equal(y[A[:, 0]], b)
            np.testing.assert_array_equal(A, oversample(X, y, ratio, 42)[0])

    def test_weighted_ovr_first_step(self):
        from hcv_ml.gan_ml import LogisticOvR
        X = np.arange(5.).reshape(-1, 1)
        y = np.array([0, 0, 1, 2, 3])
        model = LogisticOvR(rate=0.1, iterations=1, balanced=True).fit(X, y)
        # Mỗi lớp có tổng trọng số 1/4; p ban đầu bằng 1/2.
        weights = np.array([1/8, 1/8, 1/4, 1/4, 1/4])
        error = (0.5 - np.eye(4)[y]) * weights[:, None]
        np.testing.assert_allclose(model.w, -0.1 * X.T @ error)
        np.testing.assert_allclose(model.b, -0.1 * error.sum(axis=0))

    def test_cart_known_split(self):
        from hcv_ml.gan_ml import RandomForest
        forest = RandomForest(n_estimators=1)
        X = np.arange(4.).reshape(-1, 1)
        forest.fit(X, [0, 0, 1, 1])
        root = forest.grow(X, np.array([0, 0, 1, 1]), 0, np.random.default_rng(42))
        self.assertEqual(root["threshold"], 1.5)
        self.assertEqual(root["left"]["counts"], [2, 0, 0, 0])
        self.assertEqual(root["right"]["counts"], [0, 2, 0, 0])

    def test_deployed_bundle_matches_cv_and_test_results(self):
        import json
        from hcv_ml.bundle import load_bundle
        import pandas as pd
        from hcv_ml.hcv_data import DATA, OUT, prepare, metrics

        with (OUT / "hcv.pkl").open("rb") as file:
            bundle = load_bundle(file)
        info = json.loads((OUT / "run_info.json").read_text(encoding="utf8"))
        self.assertEqual(bundle["info"], info)
        from hcv_ml.hcv_data import GROUPS,read_data
        X,y,ids=prepare(read_data(),info["feature_order"])
        test=pd.Index(ids).get_indexer(info["test_csv_index"])
        self.assertEqual(len(test),277)
        self.assertEqual(info["feature_order"],GROUPS[info["group"]])
        self.assertFalse(set(info["test_csv_index"]) & set(sum(info["validation_csv_indices"],[])))
        for name,model in bundle["models"].items():
            pred=model.predict(bundle["prep"].transform(X[test]))
            self.assertEqual(metrics(y[test],pred),info["metrics"][name])
            trial=max((t for t in info["cv"] if t["model"]==name and t["group"]==info["group"]),key=lambda t:t["mean"])
            self.assertEqual(trial["params"],info["best"][name]["params"])
