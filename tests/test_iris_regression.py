"""Multi-seed regression on iris, against the independent verification notebook.

The expected values were obtained with the qunica classifiers used directly,
without the app code (seeds 42-51, test fraction 20%, default tol 1e-10), with
uniform priors (class_weight='balanced', the app default) and empirical priors
(class_weight=None).
"""

from __future__ import annotations

import unittest

import numpy as np

from classifier_benchmark import classification_metrics
from experiment import run_experiment
from robust_evaluation import select_payload_backend, summarize_metrics


EXPECTED = {
    # (prior_mode, copies): {metric: (mean %, sample std %)}
    ("uniform", 1): {"balanced_accuracy": (88.67, 3.22), "f1_macro": (88.52, 3.34)},
    ("uniform", 2): {"balanced_accuracy": (92.00, 4.50), "f1_macro": (91.94, 4.58)},
    ("empirical", 1): {"balanced_accuracy": (88.67, 3.91), "f1_macro": (88.48, 4.15)},
    ("empirical", 2): {"balanced_accuracy": (92.33, 4.46), "f1_macro": (92.28, 4.54)},
}


class IrisRegressionTests(unittest.TestCase):
    def test_multiseed_iris_matches_the_verification_notebook(self) -> None:
        for (prior_mode, copies), expected in EXPECTED.items():
            with self.subTest(prior_mode=prior_mode, copies=copies):
                records = []
                for seed in range(42, 52):
                    payload = run_experiment(
                        "iris",
                        copies=copies,
                        prior_mode=prior_mode,
                        test_fraction=0.20,
                        random_seed=seed,
                        scalable_full_features=True,
                        explicit_dimension_limit=2_000,
                    )
                    result = payload["results"][select_payload_backend(payload)]
                    records.append(
                        classification_metrics(
                            payload["y_test"],
                            result.predictions,
                            classes=np.unique(payload["y_train"]),
                            scores=result.scores,
                        )
                    )
                summary = summarize_metrics(records)
                for metric, (mean, std) in expected.items():
                    self.assertAlmostEqual(
                        100 * summary[metric]["mean"], mean, delta=0.005
                    )
                    self.assertAlmostEqual(
                        100 * summary[metric]["std"], std, delta=0.005
                    )


if __name__ == "__main__":
    unittest.main()
