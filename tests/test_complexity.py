from __future__ import annotations

import unittest
from math import comb

from complexity import (
    automatic_encoded_feature_count,
    implementation_feasibility,
    paper_complexities,
    representation_dimensions,
)
from data_catalog import DATASETS


class ComplexityTests(unittest.TestCase):
    def test_dimensions_match_paper(self) -> None:
        tensor, symmetric = representation_dimensions(4, 3)
        self.assertEqual(tensor, 4**3)
        self.assertEqual(symmetric, comb(4 + 3 - 1, 3))

    def test_complexity_substitution(self) -> None:
        rows = {row.method: row for row in paper_complexities(120, 4, 2, 3, 15)}
        self.assertEqual(rows["c-PGM"].working_dimension, 16)
        self.assertEqual(rows["r-PGM"].working_dimension, 10)
        # Revised paper, Table 2: prediction O(N (d + r_Gc)).
        self.assertEqual(rows["k-PGM"].prediction_time_proxy, 120 * (4 + 15))
        self.assertEqual(rows["c-PGM"].training_memory_elements, 120 * 16**2)

    def test_dense_kernel_terms_follow_the_revised_paper(self) -> None:
        N, d, c, l = 120, 5, 2, 3
        rows = {row.method: row for row in paper_complexities(N, d, c, l, 15)}
        kernel = rows["k-PGM"]
        self.assertEqual(kernel.training_time_proxy, d * N**2 + N**3)
        self.assertEqual(kernel.training_memory_elements, N**2 + N * d)
        self.assertEqual(kernel.prediction_time_proxy, N * (d + 15))
        self.assertEqual(kernel.prediction_memory_elements, N * (d + 15))
        self.assertEqual(kernel.training_time_big_o, "O(d N^2 + N^3)")
        self.assertEqual(kernel.prediction_time_big_o, "O(N (d + r_Gc))")

    def test_rank_defaults_to_min_of_n_and_dsym(self) -> None:
        # d_sym = C(5 + 2 - 1, 2) = 15 < N: the bound is d_sym, not N.
        rows = {row.method: row for row in paper_complexities(120, 5, 2, 3)}
        self.assertEqual(rows["k-PGM"].prediction_time_proxy, 120 * (5 + 15))
        # d_sym = C(5 + 4 - 1, 4) = 70 > N = 50: the bound is N.
        rows = {row.method: row for row in paper_complexities(50, 5, 4, 3)}
        self.assertEqual(rows["k-PGM"].prediction_time_proxy, 50 * (5 + 50))

    def test_explicit_feature_kernel_row(self) -> None:
        N, d, c, l = 1000, 5, 2, 3
        d_sym = comb(d + c - 1, c)
        rows = {row.method: row for row in paper_complexities(N, d, c, l, 15)}
        row = rows["k-PGM (feature esplicite)"]
        self.assertEqual(row.working_dimension, min(N, d_sym))
        self.assertEqual(row.training_time_proxy, N * d * d_sym + N * d_sym**2)
        self.assertEqual(row.training_memory_elements, N * d_sym + N * d)
        self.assertEqual(
            row.prediction_time_proxy, rows["k-PGM"].prediction_time_proxy
        )
        self.assertEqual(
            row.prediction_memory_elements, rows["k-PGM"].prediction_memory_elements
        )

    def test_guard_rejects_large_tensor_space(self) -> None:
        estimate = implementation_feasibility(
            n_train=120,
            n_test=30,
            dimension=13,
            copies=4,
            memory_budget_bytes=2 * 1024**3,
        )
        self.assertFalse(estimate.feasible)
        self.assertTrue(estimate.reasons)

    def test_automatic_feature_budget_covers_every_dataset_and_copy(self) -> None:
        for dataset in DATASETS:
            for copies in range(1, 9):
                encoded = automatic_encoded_feature_count(
                    dataset.features,
                    copies,
                    dataset.classes,
                    max_tensor_dimension=512,
                    max_total_qubits=7,
                )
                tensor, symmetric = representation_dimensions(encoded, copies)
                total_qubits = (symmetric - 1).bit_length() + (
                    dataset.classes - 1
                ).bit_length()
                self.assertGreaterEqual(encoded, 2)
                self.assertLessEqual(encoded, dataset.features)
                self.assertLessEqual(tensor, 512)
                self.assertLessEqual(total_qubits, 7)

    def test_budget_can_reserve_the_stereographic_coordinate(self) -> None:
        for copies in range(1, 9):
            base_features = automatic_encoded_feature_count(
                30,
                copies,
                3,
                max_tensor_dimension=512,
                max_total_qubits=7,
                minimum_feature_count=1,
                added_encoding_features=1,
            )
            encoded_dimension = base_features + 1
            tensor, symmetric = representation_dimensions(
                encoded_dimension, copies
            )
            total_qubits = (symmetric - 1).bit_length() + (3 - 1).bit_length()
            self.assertGreaterEqual(base_features, 1)
            self.assertLessEqual(base_features, 30)
            self.assertLessEqual(tensor, 512)
            self.assertLessEqual(total_qubits, 7)


if __name__ == "__main__":
    unittest.main()
