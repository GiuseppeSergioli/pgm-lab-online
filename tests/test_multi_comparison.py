from __future__ import annotations

import unittest

import numpy as np

from classifier_benchmark import (
    benchmark_raw_split,
    class_level_diagnostics,
    fit_standard_classifier,
)
from experiment import run_experiment
from robust_evaluation import paired_seed_summary
from multi_comparison import (
    PGM_KEY,
    apply_holm_correction,
    holm_adjusted_p_values,
    leaderboard_rows,
    mean_class_recall,
    paired_t_p_value,
    pgm_payload_metrics,
    run_multi_classifier_comparison,
)


def _pgm_evaluation(dataset_key: str, seeds: tuple[int, ...]) -> dict:
    payloads = [
        run_experiment(
            dataset_key,
            copies=1,
            random_seed=seed,
            automatic_encoding_selection=False,
        )
        for seed in seeds
    ]
    return {"payloads": payloads, "seeds": seeds}


def _split_for(dataset_key: str):
    def split(payload: dict, seed: int):
        return benchmark_raw_split(
            payload,
            dataset_key=dataset_key,
            test_fraction=0.20,
            random_seed=seed,
        )

    return split


def _fit(X_train, y_train, X_test, y_test, key, seed):
    return fit_standard_classifier(
        X_train,
        y_train,
        X_test,
        y_test,
        classifier_key=key,
        random_seed=seed,
        requested_tuning_folds=2,
    )


class ClassLevelDiagnosticsTests(unittest.TestCase):
    def test_confusion_rows_are_true_classes_and_recall_is_the_diagonal(self) -> None:
        diagnostics = class_level_diagnostics(
            np.array(["a", "a", "b", "b", "b", "c"]),
            np.array(["a", "b", "b", "b", "c", "c"]),
            classes=np.array(["a", "b", "c"]),
        )
        self.assertEqual(diagnostics["classes"], ["a", "b", "c"])
        self.assertEqual(
            diagnostics["confusion"], [[1, 1, 0], [0, 2, 1], [0, 0, 1]]
        )
        self.assertEqual(diagnostics["support"], [2, 3, 1])
        np.testing.assert_allclose(diagnostics["recall"], [0.5, 2 / 3, 1.0])

    def test_class_without_test_samples_has_nan_recall_and_is_skipped(self) -> None:
        diagnostics = class_level_diagnostics(
            np.array([0, 0, 1]),
            np.array([0, 1, 1]),
            classes=np.array([0, 1, 2]),
        )
        self.assertTrue(np.isnan(diagnostics["recall"][2]))
        means = mean_class_recall(
            [diagnostics, {"recall": [1.0, 0.0, 0.5]}]
        )
        np.testing.assert_allclose(means, [0.75, 0.5, 0.5])

    def test_mean_recall_equals_balanced_accuracy(self) -> None:
        y_true = np.array([0, 0, 0, 1, 1, 2, 2, 2, 2])
        predicted = np.array([0, 1, 0, 1, 1, 2, 0, 2, 1])
        diagnostics = class_level_diagnostics(
            y_true, predicted, classes=np.array([0, 1, 2])
        )
        from sklearn.metrics import balanced_accuracy_score

        self.assertAlmostEqual(
            float(np.mean(diagnostics["recall"])),
            balanced_accuracy_score(y_true, predicted),
        )


class MultiClassifierComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.seeds = (42, 43)
        cls.evaluation = _pgm_evaluation("iris", cls.seeds)

    def test_every_classifier_uses_the_pgm_splits_and_is_paired(self) -> None:
        seen: list[tuple[str, int, int]] = []

        def recording_fit(X_train, y_train, X_test, y_test, key, seed):
            seen.append((key, seed, len(y_test)))
            return _fit(X_train, y_train, X_test, y_test, key, seed)

        progress_calls: list[tuple[int, int]] = []
        comparison = run_multi_classifier_comparison(
            self.evaluation,
            ["logistic_regression", "knn"],
            split_for_seed=_split_for("iris"),
            fit_classifier=recording_fit,
            progress=lambda done, total, name: progress_calls.append((done, total)),
        )

        self.assertEqual(
            seen,
            [
                ("logistic_regression", 42, 30),
                ("logistic_regression", 43, 30),
                ("knn", 42, 30),
                ("knn", 43, 30),
            ],
        )
        self.assertEqual(progress_calls[0], (0, 4))
        self.assertEqual(progress_calls[-1], (4, 4))
        self.assertEqual(comparison["seed_count"], 2)
        self.assertEqual(len(comparison["classes"]), 3)
        self.assertEqual(comparison["failures"], [])
        self.assertEqual(
            [entry["key"] for entry in comparison["competitors"]],
            ["logistic_regression", "knn"],
        )
        for entry in comparison["competitors"]:
            paired = entry["paired_seed_summary"]
            self.assertEqual(paired["count"], 2)
            self.assertAlmostEqual(
                paired["difference_mean"],
                comparison["pgm"]["metric_summary"]["balanced_accuracy"]["mean"]
                - entry["metric_summary"]["balanced_accuracy"]["mean"],
            )
            self.assertEqual(len(entry["class_recall"]), 3)
            self.assertEqual(len(entry["confusion_by_seed"]), 2)
            self.assertEqual(
                sum(map(sum, entry["confusion_by_seed"][0])), 30
            )

    def test_pgm_metrics_and_class_recall_are_consistent(self) -> None:
        comparison = run_multi_classifier_comparison(
            self.evaluation,
            ["knn"],
            split_for_seed=_split_for("iris"),
            fit_classifier=_fit,
        )
        pgm = comparison["pgm"]
        expected = np.mean(
            [
                pgm_payload_metrics(payload)["balanced_accuracy"]
                for payload in self.evaluation["payloads"]
            ]
        )
        self.assertAlmostEqual(
            pgm["metric_summary"]["balanced_accuracy"]["mean"], expected
        )
        self.assertAlmostEqual(float(np.mean(pgm["class_recall"])), expected)

    def test_a_failing_classifier_is_reported_without_stopping_the_others(
        self,
    ) -> None:
        def fit_or_fail(X_train, y_train, X_test, y_test, key, seed):
            if key == "knn":
                raise RuntimeError("guasto simulato")
            return _fit(X_train, y_train, X_test, y_test, key, seed)

        comparison = run_multi_classifier_comparison(
            self.evaluation,
            ["knn", "logistic_regression"],
            split_for_seed=_split_for("iris"),
            fit_classifier=fit_or_fail,
        )
        self.assertEqual(
            [entry["key"] for entry in comparison["competitors"]],
            ["logistic_regression"],
        )
        self.assertEqual(comparison["failures"][0]["key"], "knn")
        self.assertIn("guasto simulato", comparison["failures"][0]["error"])
        self.assertEqual(len(comparison["leaderboard"]), 2)

    def test_invalid_selections_are_rejected(self) -> None:
        for keys in ([], ["knn", "knn"], ["not-a-classifier"]):
            with self.subTest(keys=keys), self.assertRaises(ValueError):
                run_multi_classifier_comparison(
                    self.evaluation,
                    keys,
                    split_for_seed=_split_for("iris"),
                    fit_classifier=_fit,
                )


class HolmCorrectionTests(unittest.TestCase):
    def test_holm_adjustment_matches_the_step_down_definition(self) -> None:
        np.testing.assert_allclose(
            holm_adjusted_p_values([0.01, 0.04, 0.03, 0.005]),
            [0.03, 0.06, 0.06, 0.02],
        )
        self.assertEqual(holm_adjusted_p_values([0.4]), [0.4])
        self.assertEqual(holm_adjusted_p_values([0.6, 0.7]), [1.0, 1.0])

    def test_p_value_agrees_with_the_paired_confidence_interval(self) -> None:
        rng = np.random.default_rng(3)
        for shift in (0.0, 0.005, 0.01, 0.02, 0.05):
            pgm = 0.9 + rng.normal(0.0, 0.02, size=10)
            competitor = pgm - shift + rng.normal(0.0, 0.015, size=10)
            summary = paired_seed_summary(
                [{"balanced_accuracy": value} for value in pgm],
                [{"balanced_accuracy": value} for value in competitor],
            )
            excludes_zero = summary["winner"] != "tie"
            with self.subTest(shift=shift):
                self.assertEqual(
                    paired_t_p_value(pgm, competitor) < 0.05, excludes_zero
                )

    def test_constant_differences_have_degenerate_p_values(self) -> None:
        self.assertEqual(paired_t_p_value([0.9, 0.8], [0.9, 0.8]), 1.0)
        self.assertEqual(paired_t_p_value([0.9, 0.8], [0.8, 0.7]), 0.0)

    @staticmethod
    def _entry(key: str, values: list[float], pgm: list[float]) -> dict:
        summary = paired_seed_summary(
            [{"balanced_accuracy": value} for value in pgm],
            [{"balanced_accuracy": value} for value in values],
        )
        return {
            "key": key,
            "name": key,
            "balanced_accuracy_by_seed": values,
            "paired_seed_summary": summary,
            "metric_summary": {
                "balanced_accuracy": {
                    "mean": float(np.mean(values)),
                    "std": float(np.std(values, ddof=1)),
                    "count": len(values),
                }
            },
        }

    def test_many_comparisons_can_turn_a_single_win_into_a_tie(self) -> None:
        pgm = [0.90, 0.92, 0.88, 0.91, 0.89, 0.93, 0.90, 0.87, 0.92, 0.91]
        # Borderline: the single 95% interval just excludes zero.
        borderline = [value - 0.01 + noise for value, noise in zip(
            pgm, [0.012, -0.01, 0.008, -0.004, 0.011, -0.012, 0.0, 0.009, -0.008, 0.002]
        )]
        unrelated = [value + noise for value, noise in zip(
            pgm, [0.02, -0.02, 0.01, -0.01, 0.015, -0.015, 0.005, -0.005, 0.0, 0.0]
        )]
        single = [self._entry("borderline", borderline, pgm)]
        self.assertEqual(single[0]["paired_seed_summary"]["winner"], "pgm")
        apply_holm_correction({"balanced_accuracy_by_seed": pgm}, single, alpha=0.05)
        self.assertEqual(single[0]["holm"]["winner"], "pgm")
        self.assertAlmostEqual(
            single[0]["holm"]["p_adjusted"], single[0]["holm"]["p_value"]
        )

        many = [self._entry("borderline", borderline, pgm)] + [
            self._entry(f"other{index}", unrelated, pgm) for index in range(5)
        ]
        apply_holm_correction({"balanced_accuracy_by_seed": pgm}, many, alpha=0.05)
        self.assertEqual(many[0]["holm"]["winner"], "tie")
        self.assertGreater(many[0]["holm"]["p_adjusted"], many[0]["holm"]["p_value"])

        rows = leaderboard_rows(
            {
                "name": "PGM",
                "metric_summary": {
                    "balanced_accuracy": {"mean": float(np.mean(pgm)), "std": 0.02}
                },
            },
            many,
        )
        row = next(item for item in rows if item["key"] == "borderline")
        self.assertEqual(row["winner"], "tie")
        self.assertEqual(row["winner_unadjusted"], "pgm")


class LeaderboardTests(unittest.TestCase):
    @staticmethod
    def _summary(mean: float) -> dict:
        return {"balanced_accuracy": {"mean": mean, "std": 0.01, "count": 2}}

    def test_rows_are_ranked_by_mean_balanced_accuracy(self) -> None:
        pgm = {"name": "PGM", "metric_summary": self._summary(0.90)}
        competitors = [
            {
                "key": key,
                "name": key,
                "metric_summary": self._summary(mean),
                "paired_seed_summary": {
                    "difference_mean": 0.90 - mean,
                    "confidence_lower": 0.90 - mean - 0.01,
                    "confidence_upper": 0.90 - mean + 0.01,
                    "winner": "tie",
                },
            }
            for key, mean in (("low", 0.80), ("high", 0.95), ("same", 0.90))
        ]
        rows = leaderboard_rows(pgm, competitors)
        self.assertEqual([row["key"] for row in rows], ["high", PGM_KEY, "same", "low"])
        self.assertEqual([row["rank"] for row in rows], [1, 2, 3, 4])
        self.assertIsNone(rows[1]["difference_mean"])
        self.assertAlmostEqual(rows[0]["difference_mean"], -0.05)


if __name__ == "__main__":
    unittest.main()
