"""Тесты для модуля error_analysis.

Запуск из каталога src:

    python test_error_analysis.py

Проверяется корректность собственных реализаций по независимым формулам и
по функциям scikit-learn, а также согласованность разложения логитов.
"""

import unittest

import numpy as np
from sklearn.datasets import load_breast_cancer, load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix as sklearn_confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import error_analysis as ea


class TestBasicMetrics(unittest.TestCase):
    def test_accuracy(self):
        self.assertAlmostEqual(ea.accuracy([0, 1, 1, 2], [0, 0, 1, 2]), 0.75)
        self.assertEqual(ea.accuracy([1, 1], [1, 1]), 1.0)
        with self.assertRaises(ValueError):
            ea.accuracy([1, 2], [1])

    def test_confusion_matrix_matches_sklearn(self):
        rng = np.random.default_rng(0)
        y_true = rng.integers(0, 4, size=200)
        y_pred = rng.integers(0, 4, size=200)
        matrix, labels = ea.confusion_matrix(y_true, y_pred)
        expected = sklearn_confusion_matrix(y_true, y_pred)
        np.testing.assert_array_equal(matrix, expected)
        np.testing.assert_array_equal(labels, np.arange(4))

    def test_confusion_matrix_custom_labels(self):
        matrix, labels = ea.confusion_matrix([0, 1, 1], [1, 1, 0], labels=[1, 0])
        np.testing.assert_array_equal(labels, [1, 0])
        np.testing.assert_array_equal(matrix, [[1, 1], [1, 0]])

    def test_misclassified_mask(self):
        np.testing.assert_array_equal(
            ea.misclassified_mask([0, 1, 2], [0, 2, 2]), [False, True, False]
        )


class TestConfidence(unittest.TestCase):
    def test_predicted_confidence(self):
        proba = np.array([[0.7, 0.2, 0.1], [0.1, 0.1, 0.8]])
        conf = ea.predicted_confidence(proba, [0, 2])
        np.testing.assert_allclose(conf, [0.7, 0.8])

    def test_true_class_probability(self):
        proba = np.array([[0.7, 0.2, 0.1], [0.1, 0.1, 0.8]])
        values = ea.true_class_probability(proba, [2, 0], classes=[0, 1, 2])
        np.testing.assert_allclose(values, [0.1, 0.1])

    def test_margin(self):
        proba = np.array([[0.5, 0.3, 0.2], [0.9, 0.05, 0.05]])
        np.testing.assert_allclose(ea.prediction_margin(proba), [0.2, 0.85])

    def test_confidence_summary(self):
        y = np.array([0, 1, 1, 0])
        predictions = np.array([[0, 1], [1, 1], [0, 1], [0, 0]])
        probas = [
            np.array([[0.9, 0.1], [0.4, 0.6], [0.7, 0.3], [0.8, 0.2]]),
            np.array([[0.2, 0.8], [0.3, 0.7], [0.1, 0.9], [0.6, 0.4]]),
        ]
        rows = ea.confidence_summary(["m1", "m2"], predictions, probas, y)
        self.assertEqual(rows[0]["n_errors"], 1)
        self.assertEqual(rows[1]["n_errors"], 1)
        self.assertAlmostEqual(rows[0]["median_confidence_correct"], 0.8)
        self.assertAlmostEqual(rows[0]["share_confident_errors"], 0.0)
        self.assertAlmostEqual(rows[1]["share_confident_errors"], 0.0)


class TestErrorOverlap(unittest.TestCase):
    def test_handcrafted(self):
        flags = np.array([
            [True, False],
            [True, True],
            [False, True],
            [False, False],
        ])
        result = ea.error_overlap(flags)
        np.testing.assert_array_equal(result["counts_by_number_of_models"], [1, 2, 1])
        np.testing.assert_array_equal(result["pairwise"], [[2, 1], [1, 2]])
        np.testing.assert_allclose(result["jaccard"], [[1.0, 1 / 3], [1 / 3, 1.0]])
        np.testing.assert_array_equal(result["n_errors"], [2, 2])

    def test_no_errors(self):
        result = ea.error_overlap(np.zeros((5, 3), dtype=bool))
        np.testing.assert_array_equal(result["counts_by_number_of_models"], [5, 0, 0, 0])
        np.testing.assert_array_equal(result["pairwise"], np.zeros((3, 3), dtype=int))


class TestNearestNeighbors(unittest.TestCase):
    def test_matches_sklearn(self):
        rng = np.random.default_rng(1)
        X_train = rng.normal(size=(60, 5))
        X_query = rng.normal(size=(8, 5))
        distances, indices = ea.nearest_neighbors(X_train, X_query, k=4)

        reference = NearestNeighbors(n_neighbors=4, algorithm="brute", metric="euclidean")
        reference.fit(X_train)
        expected_distances, expected_indices = reference.kneighbors(X_query)

        np.testing.assert_array_equal(indices, expected_indices)
        np.testing.assert_allclose(distances, expected_distances, atol=1e-10)

    def test_majority_label(self):
        self.assertEqual(ea.majority_label([3, 7, 7, 3, 7]), (7, 3))
        self.assertEqual(ea.majority_label([1, 2, 2, 1]), (1, 2))

    def test_validation(self):
        with self.assertRaises(ValueError):
            ea.nearest_neighbors(np.zeros((5, 3)), np.zeros((2, 4)), k=2)
        with self.assertRaises(ValueError):
            ea.nearest_neighbors(np.zeros((5, 3)), np.zeros((2, 3)), k=0)


class TestLinearContributions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        digits = load_digits()
        X_train, X_test, y_train, y_test = train_test_split(
            digits.data, digits.target, test_size=0.25,
            stratify=digits.target, random_state=0,
        )
        cls.pipeline = make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=5000, random_state=0)
        )
        cls.pipeline.fit(X_train, y_train)
        cls.X_test = X_test
        cls.y_test = y_test
        cls.scaler = cls.pipeline.named_steps["standardscaler"]
        cls.model = cls.pipeline.named_steps["logisticregression"]

    def test_multiclass_decomposition_matches_decision_function(self):
        for index in range(6):
            x = self.scaler.transform(self.X_test[index].reshape(1, -1))[0]
            pred = int(self.pipeline.predict(self.X_test[index].reshape(1, -1))[0])
            true = int(self.y_test[index])
            contribution = ea.linear_contributions(self.model, x, true, pred)
            bias = ea.linear_bias_difference(self.model, true, pred)
            decision = self.model.decision_function(x.reshape(1, -1))[0]
            expected = decision[pred] - decision[true]
            self.assertAlmostEqual(
                float(contribution.sum() + bias), float(expected), places=9
            )

    def test_shape(self):
        x = np.zeros(64)
        contribution = ea.linear_contributions(self.model, x, 0, 1, shape=(8, 8))
        self.assertEqual(contribution.shape, (8, 8))

    def test_binary_decomposition(self):
        cancer = load_breast_cancer()
        X_train, X_test, y_train, y_test = train_test_split(
            cancer.data, cancer.target, test_size=0.3,
            stratify=cancer.target, random_state=0,
        )
        pipeline = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
        pipeline.fit(X_train, y_train)
        scaler = pipeline.named_steps["standardscaler"]
        model = pipeline.named_steps["logisticregression"]

        x = scaler.transform(X_test[0].reshape(1, -1))[0]
        pred = int(pipeline.predict(X_test[0].reshape(1, -1))[0])
        true = int(y_test[0])
        contribution = ea.linear_contributions(model, x, true, pred)
        bias = ea.linear_bias_difference(model, true, pred)
        decision = float(np.ravel(model.decision_function(x.reshape(1, -1)))[0])
        expected = decision * ((1 if pred == 1 else 0) - (1 if true == 1 else 0))
        self.assertAlmostEqual(float(contribution.sum() + bias), expected, places=9)


class TestOcclusion(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        digits = load_digits()
        X_train, X_test, y_train, y_test = train_test_split(
            digits.data, digits.target, test_size=0.25,
            stratify=digits.target, random_state=0,
        )
        cls.model = make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=5000, random_state=0)
        )
        cls.model.fit(X_train, y_train)
        cls.x = X_test[0]
        cls.target = int(np.argmax(cls.model.predict_proba(cls.x.reshape(1, -1))[0]))

    def test_shape_and_value(self):
        grid = ea.occlusion_map(self.model, self.x, self.target, image_shape=(8, 8), block=2)
        self.assertEqual(grid.shape, (8, 8))

        base = self.model.predict_proba(self.x.reshape(1, -1))[0, self.target]
        occluded = self.x.reshape(8, 8).copy()
        occluded[0:2, 0:2] = 0
        after = self.model.predict_proba(occluded.ravel().reshape(1, -1))[0, self.target]
        self.assertAlmostEqual(float(grid[0, 0]), float(base - after), places=10)
        # Внутри блока значение одинаково для всех пикселей.
        self.assertAlmostEqual(float(grid[0, 0]), float(grid[1, 1]), places=12)

    def test_validation(self):
        with self.assertRaises(ValueError):
            ea.occlusion_map(self.model, self.x, self.target, image_shape=(7, 8))
        with self.assertRaises(ValueError):
            ea.occlusion_map(self.model, self.x, self.target, image_shape=(8, 8), block=3)


class TestHelpers(unittest.TestCase):
    def test_top_features(self):
        contributions = np.array([0.1, -2.0, 1.5, 0.0])
        names = ["a", "b", "c", "d"]
        self.assertEqual(
            ea.top_features(contributions, names, k=2),
            [("b", -2.0), ("c", 1.5)],
        )

    def test_markdown_table(self):
        text = ea.markdown_table(["A", "B"], [[1, 2], [3, 4]])
        self.assertIn("| A | B |", text)
        self.assertIn("|---|---|", text)
        self.assertIn("| 1 | 2 |", text)

    def test_predictions_and_probas(self):
        digits = load_digits()
        X = digits.data[:20]
        y = digits.target[:20]
        model = LogisticRegression(max_iter=1000).fit(X, y)
        names, predictions, probas = ea.predictions_and_probas({"lr": model}, X)
        self.assertEqual(names, ["lr"])
        self.assertEqual(predictions.shape, (20, 1))
        self.assertEqual(probas[0].shape[0], 20)


if __name__ == "__main__":
    unittest.main(verbosity=2)