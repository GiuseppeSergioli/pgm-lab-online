"""The Naimark measurement reproduces qunica.RcPGM: threshold, completion, priors."""

from __future__ import annotations

import inspect
import unittest

import numpy as np
from sklearn.datasets import load_iris, load_wine
from sklearn.preprocessing import MinMaxScaler

from pgm_core import DEFAULT_TOLERANCE, encode_features, symmetric_feature_map
from quantum_pgm import (
    build_naimark_dilation,
    build_reduced_pgm_measurement,
    outcome_probabilities,
)
from qunica import RcPGM

QUNICA_CLASS_WEIGHT = {"uniform": "balanced", "empirical": None}
# Includes large thresholds, where a threshold relative to lambda_max would cut
# different eigendirections than the absolute threshold of qunica.
TOLERANCES = (1e-10, 1e-6, 1e-3, 1e-2)


def _split(loader):
    X, y = loader(return_X_y=True)
    X = MinMaxScaler(feature_range=(1e-3, 1.0)).fit_transform(X)
    order = np.random.default_rng(0).permutation(len(y))
    return X[order[:100]], y[order[:100]], X[order[100:]], y[order[100:]]


def _born_probabilities(measurement, states: np.ndarray) -> np.ndarray:
    return np.stack(
        [np.einsum("ni,ij,nj->n", states, effect, states) for effect in measurement.effects],
        axis=1,
    )


class CircuitMatchesQunicaTests(unittest.TestCase):
    def test_effects_reproduce_rcpgm_probabilities_and_rank(self) -> None:
        for loader in (load_iris, load_wine):
            X_train, y_train, X_test, _ = _split(loader)
            for encoding, rescale in (("amplit", 1.0), ("stereo", 0.5)):
                E_train = encode_features(X_train, encoding, rescale)
                E_test = encode_features(X_test, encoding, rescale)
                for copies in (1, 2):
                    states = symmetric_feature_map(E_test, copies)
                    for prior_mode, class_weight in QUNICA_CLASS_WEIGHT.items():
                        for tolerance in TOLERANCES:
                            with self.subTest(
                                dataset=loader.__name__,
                                encoding=encoding,
                                copies=copies,
                                prior_mode=prior_mode,
                                tolerance=tolerance,
                            ):
                                measurement = build_reduced_pgm_measurement(
                                    E_train,
                                    y_train,
                                    copies=copies,
                                    prior_mode=prior_mode,
                                    tolerance=tolerance,
                                )
                                model = RcPGM(
                                    n_copies=copies,
                                    encoding=encoding,
                                    rescale=rescale,
                                    class_weight=class_weight,
                                    tol=tolerance,
                                ).fit(X_train, y_train)
                                expected = np.asarray(model.predict_proba(X_test))
                                observed = _born_probabilities(measurement, states)
                                self.assertEqual(measurement.support_rank, model.rank_sigma_)
                                self.assertEqual(measurement.spectral_threshold, tolerance)
                                np.testing.assert_allclose(observed, expected, atol=1e-10)
                                np.testing.assert_array_equal(
                                    measurement.classes[observed.argmax(axis=1)],
                                    model.predict(X_test),
                                )
                                self.assertLess(measurement.completeness_error, 1e-8)

    def test_dilation_probabilities_match_rcpgm_with_large_tolerance(self) -> None:
        X_train, y_train, X_test, _ = _split(load_iris)
        E_train = encode_features(X_train, "amplit", 1.0)
        E_test = encode_features(X_test, "amplit", 1.0)
        measurement = build_reduced_pgm_measurement(
            E_train, y_train, copies=2, prior_mode="uniform", tolerance=1e-3
        )
        dilation = build_naimark_dilation(measurement, exact_qubit_limit=10)
        states = symmetric_feature_map(E_test, 2)
        observed = np.stack(
            [outcome_probabilities(dilation, state)[: len(measurement.classes)] for state in states]
        )
        model = RcPGM(
            n_copies=2, encoding="amplit", rescale=1.0, class_weight="balanced", tol=1e-3
        ).fit(X_train, y_train)
        np.testing.assert_allclose(
            observed, np.asarray(model.predict_proba(X_test)), atol=1e-9
        )

    def test_threshold_is_absolute(self) -> None:
        X_train, y_train, _, _ = _split(load_iris)
        E_train = encode_features(X_train, "amplit", 1.0)
        features = symmetric_feature_map(E_train, 2)
        for tolerance in TOLERANCES:
            measurement = build_reduced_pgm_measurement(
                E_train, y_train, copies=2, prior_mode="uniform", tolerance=tolerance
            )
            # sigma has unit trace, so the eigenvalues lie in [0, 1].
            classes, counts = np.unique(y_train, return_counts=True)
            weights = (1.0 / len(classes)) / counts[np.searchsorted(classes, y_train)]
            weighted = features * np.sqrt(weights)[:, None]
            eigenvalues = np.linalg.eigvalsh(weighted.T @ weighted)
            self.assertAlmostEqual(float(eigenvalues.sum()), 1.0, places=12)
            self.assertEqual(measurement.support_rank, int(np.sum(eigenvalues > tolerance)))

    def test_parameter_is_named_tolerance_with_the_paper_default(self) -> None:
        parameters = inspect.signature(build_reduced_pgm_measurement).parameters
        self.assertNotIn("relative_tolerance", parameters)
        self.assertEqual(parameters["tolerance"].default, DEFAULT_TOLERANCE)
        self.assertEqual(parameters["prior_mode"].default, "uniform")


if __name__ == "__main__":
    unittest.main()
