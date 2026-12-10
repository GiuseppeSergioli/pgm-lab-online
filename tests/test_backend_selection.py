"""Advantage conditions and backend selection of the revised paper."""

from __future__ import annotations

from math import comb
from pathlib import Path
import unittest

from complexity import (
    BACKEND_KERNEL_DENSE,
    BACKEND_KERNEL_FEATURES,
    BACKEND_REDUCED,
    rc_pgm_advantage_conditions,
    select_backend,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Revised paper, Table "accuracy-saturation": N, d, c, l, d_sym, r_Gc and the
# training-time, training-memory and prediction columns.
PAPER_TABLE = (
    ("analcatdata dmft", 629, 5, 1, 6, 5, 5, True, True, True),
    ("balance-scale", 500, 5, 6, 3, 210, 171, True, False, False),
    ("car", 1381, 7, 9, 4, 5005, 1288, False, False, False),
    ("cleveland-nominal", 242, 8, 4, 5, 330, 113, False, False, False),
    ("cloud", 86, 8, 2, 4, 36, 32, True, False, False),
    ("confidence", 57, 4, 7, 6, 120, 32, False, False, False),
    ("ecoli", 261, 8, 9, 5, 11440, 196, False, False, False),
    ("haberman", 244, 4, 1, 2, 4, 4, True, True, True),
    ("iris", 120, 5, 9, 3, 715, 61, False, False, False),
    ("led7", 2560, 8, 2, 10, 36, 29, True, True, True),
    ("new-thyroid", 172, 6, 9, 3, 2002, 52, False, False, False),
)


class AdvantageConditionTests(unittest.TestCase):
    def test_conditions_reproduce_the_paper_table(self) -> None:
        for name, N, d, c, l, d_sym, rank, time, memory, prediction in PAPER_TABLE:
            with self.subTest(dataset=name):
                self.assertEqual(comb(d + c - 1, c), d_sym)
                conditions = rc_pgm_advantage_conditions(N, d, d_sym, l, rank)
                self.assertEqual(conditions.training_time, time)
                self.assertEqual(conditions.training_memory, memory)
                self.assertEqual(conditions.prediction, prediction)

    def test_inequalities_are_strict(self) -> None:
        # N^3 = l d_sym^3 with l = 8, d_sym = 10, N = 20.
        self.assertFalse(rc_pgm_advantage_conditions(20, 5, 10, 8, 5).training_time)
        self.assertTrue(rc_pgm_advantage_conditions(21, 5, 10, 8, 5).training_time)
        # N = d_sym^2.
        self.assertFalse(rc_pgm_advantage_conditions(100, 5, 10, 2, 5).training_memory)
        self.assertTrue(rc_pgm_advantage_conditions(101, 5, 10, 2, 5).training_memory)
        # N (d + r) = l d_sym^2: 20 * (5 + 5) = 2 * 10^2.
        self.assertFalse(rc_pgm_advantage_conditions(20, 5, 10, 2, 5).prediction)
        self.assertTrue(rc_pgm_advantage_conditions(21, 5, 10, 2, 5).prediction)

    def test_invalid_values_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            rc_pgm_advantage_conditions(0, 5, 10, 2, 5)
        with self.assertRaises(ValueError):
            rc_pgm_advantage_conditions(10, 5, 10, 2, -1)


class BackendSelectionTests(unittest.TestCase):
    def test_dense_kernel_when_dsym_exceeds_n(self) -> None:
        choice = select_backend(50, 10, 5, 4, 3)  # d_sym = 70 > N = 50
        self.assertEqual(choice.backend, BACKEND_KERNEL_DENSE)
        self.assertEqual(choice.solver, "dense")
        self.assertEqual(choice.working_dimension, 50)
        names = {candidate["backend"] for candidate in choice.candidates}
        self.assertNotIn(BACKEND_KERNEL_FEATURES, names)

    def test_explicit_features_when_rc_eigendecomposition_dominates(self) -> None:
        # d_sym = 35 < N = 100 < l d_sym: the l d_sym^3 term of Rc-PGM dominates.
        choice = select_backend(100, 1, 5, 3, 3)
        self.assertEqual(choice.backend, BACKEND_KERNEL_FEATURES)
        self.assertEqual(choice.solver, "features")
        self.assertEqual(choice.working_dimension, 35)

    def test_reduced_for_many_samples_and_predictions(self) -> None:
        choice = select_backend(1000, 250, 5, 2, 3)
        self.assertEqual(choice.backend, BACKEND_REDUCED)
        self.assertIsNone(choice.solver)
        self.assertEqual(choice.working_dimension, 15)
        self.assertTrue(choice.feasible)

    def test_cost_is_training_plus_test_predictions(self) -> None:
        N, n_test, d, c, l = 1000, 250, 5, 2, 3
        d_sym = comb(d + c - 1, c)
        choice = select_backend(N, n_test, d, c, l)
        costs = {item["backend"]: item["cost_proxy"] for item in choice.candidates}
        self.assertEqual(
            costs[BACKEND_REDUCED],
            max(N * d_sym**2, l * d_sym**3)
            + N * d * d_sym
            + n_test * (l * d_sym**2 + d * d_sym),
        )
        self.assertEqual(
            costs[BACKEND_KERNEL_FEATURES],
            N * d * d_sym + N * d_sym**2 + n_test * N * (d + d_sym),
        )
        self.assertEqual(
            costs[BACKEND_KERNEL_DENSE],
            d * N**2 + N**3 + n_test * N * (d + d_sym),
        )

    def test_memory_budget_excludes_candidates(self) -> None:
        # d_sym = 35, N = 10000: Rc-PGM needs 8 N d_sym^2 ~ 98 MB and the dense
        # k-PGM 8 N^2 ~ 800 MB, the explicit features 8 (N d_sym + N d) ~ 3.2 MB.
        choice = select_backend(10_000, 2_000, 5, 3, 3, memory_budget_bytes=10**7)
        self.assertEqual(choice.backend, BACKEND_KERNEL_FEATURES)
        self.assertTrue(choice.feasible)
        admissible = {
            item["backend"]: item["admissible"] for item in choice.candidates
        }
        self.assertFalse(admissible[BACKEND_REDUCED])
        self.assertFalse(admissible[BACKEND_KERNEL_DENSE])

    def test_no_admissible_candidate_is_reported(self) -> None:
        choice = select_backend(10_000, 2_000, 5, 3, 3, memory_budget_bytes=1)
        self.assertFalse(choice.feasible)

    def test_dimension_limit_applies_to_explicit_features(self) -> None:
        # d_sym = 35 > 10: only the dense kernel remains admissible.
        choice = select_backend(120, 30, 5, 3, 3, dense_dimension_limit=10)
        self.assertEqual(choice.backend, BACKEND_KERNEL_DENSE)
        self.assertTrue(choice.feasible)

    def test_conditions_are_attached_to_the_choice(self) -> None:
        choice = select_backend(2560, 640, 8, 2, 10)  # led7 row of the paper
        self.assertTrue(choice.conditions.training_time)
        self.assertTrue(choice.conditions.training_memory)


class SingleRuleTests(unittest.TestCase):
    def test_app_preview_and_run_share_the_selector(self) -> None:
        app = (PROJECT_ROOT / "app.py").read_text(encoding="utf-8")
        core = (PROJECT_ROOT / "pgm_core.py").read_text(encoding="utf-8")
        experiment = (PROJECT_ROOT / "experiment.py").read_text(encoding="utf-8")
        self.assertNotIn("symmetric_dimension < n_train_estimate", app)
        self.assertNotIn("full_symmetric_dimension < full_train_estimate", app)
        self.assertGreaterEqual(app.count("select_backend("), 1)
        self.assertIn("select_backend(", core)
        self.assertIn("select_backend(", experiment)
        self.assertNotIn("use_reduced = (", core)

    def test_cache_schema_was_invalidated(self) -> None:
        app = (PROJECT_ROOT / "app.py").read_text(encoding="utf-8")
        self.assertNotIn('EXPERIMENT_CACHE_SCHEMA = "5.3.0-private-dataset-upload"', app)
        self.assertNotIn('EXPERIMENT_CACHE_SCHEMA = "5.6.0-paper-backend-selection"', app)

    def test_default_tolerance_is_the_paper_value(self) -> None:
        from pgm_core import DEFAULT_TOLERANCE
        from experiment import run_experiment
        import inspect

        self.assertEqual(DEFAULT_TOLERANCE, 1e-10)
        self.assertEqual(
            inspect.signature(run_experiment).parameters["tolerance"].default, 1e-10
        )
        app = (PROJECT_ROOT / "app.py").read_text(encoding="utf-8")
        start = app.index('"Soglia spettrale (tol)"')
        self.assertIn("value=10,", app[start : start + 300])


if __name__ == "__main__":
    unittest.main()
