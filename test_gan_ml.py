import os
import tempfile
import unittest

import gan_ml


class PreprocessingTests(unittest.TestCase):
    def test_ilpd_missing_ratio_is_median_imputed(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "ilpd.csv")
            with open(path, "w", encoding="utf-8", newline="") as output:
                output.write(
                    "40,Male,1,0.2,100,10,20,6,3,1,1\n"
                    "41,Female,2,0.4,110,12,22,7,4,,2\n"
                    "42,Male,3,0.6,120,14,24,8,5,3,1\n"
                )
            names, features, labels, median = gan_ml.read_ilpd(path)
        self.assertEqual(len(names), 10)
        self.assertEqual(median, 2.0)
        self.assertEqual(features[1][1], 0.0)
        self.assertEqual(features[1][9], 2.0)
        self.assertEqual(labels, ["1", "2", "1"])

    def test_stratified_split_keeps_classes_in_train_and_test(self):
        features = [[float(i)] for i in range(20)]
        labels = ["1"] * 12 + ["2"] * 8
        x_train, y_train, x_test, y_test = gan_ml.stratified_split(features, labels)
        self.assertEqual(len(x_train) + len(x_test), 20)
        self.assertEqual(set(y_train), {"1", "2"})
        self.assertEqual(set(y_test), {"1", "2"})
        self.assertEqual(y_test.count("1"), 2)
        self.assertEqual(y_test.count("2"), 2)

    def test_scaler_uses_training_population_statistics(self):
        scaler = gan_ml.StandardScaler().fit([[1.0, 5.0], [3.0, 5.0]])
        self.assertEqual(scaler.means, [2.0, 5.0])
        self.assertEqual(scaler.transform_one([3.0, 5.0]), [1.0, 0.0])


class ModelTests(unittest.TestCase):
    def test_logistic_training_reduces_cross_entropy_l2_loss(self):
        x = [[-2.0], [-1.0], [1.0], [2.0]]
        y = ["1", "1", "2", "2"]
        scaler = gan_ml.StandardScaler().fit(x)
        scaled = scaler.transform(x)
        model = gan_ml.LogisticRegression(epochs=0)
        model.fit(scaled, y)
        initial_loss = model.loss(scaled, y)
        model.epochs = 250
        model.fit(scaled, y)
        self.assertLess(model.loss(scaled, y), initial_loss)

    def test_logistic_knn_and_forest_fit_and_predict(self):
        x = [[-2.0], [-1.0], [1.0], [2.0]]
        y = ["1", "1", "2", "2"]
        scaler = gan_ml.StandardScaler().fit(x)
        scaled = scaler.transform(x)
        logistic = gan_ml.LogisticRegression(epochs=250).fit(scaled, y)
        knn = gan_ml.KNearestNeighbors(k=3).fit(scaled, y)
        forest = gan_ml.RandomForest(n_trees=21, max_depth=3, seed=1).fit(x, y)
        self.assertEqual(logistic.predict(scaled), y)
        self.assertEqual(knn.predict(scaled), y)
        self.assertEqual(forest.predict(x), y)

    def test_metrics_and_confusion_matrix(self):
        metrics = gan_ml.classification_metrics(
            ["1", "1", "2", "2"], ["1", "2", "2", "2"], ["1", "2"]
        )
        self.assertEqual(metrics["confusion_matrix"], [[1, 1], [0, 2]])
        self.assertEqual(metrics["accuracy"], 0.75)
        self.assertAlmostEqual(metrics["precision_macro"], 5 / 6)
        self.assertAlmostEqual(metrics["recall_macro"], 0.75)
        self.assertAlmostEqual(metrics["f1_macro"], 0.7333333333333334)


if __name__ == "__main__":
    unittest.main()
