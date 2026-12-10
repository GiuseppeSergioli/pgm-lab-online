from __future__ import annotations

from pathlib import Path
import unittest


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class ComparisonUiTests(unittest.TestCase):
    def test_comparison_is_between_preflight_and_pgm_results(self) -> None:
        source = (PROJECT_ROOT / "app.py").read_text(encoding="utf-8")
        preflight = source.index('key="feasibility_overview"')
        run_button = source.index('key="run_multiseed_pgm"')
        comparison = source.index("elif active_page == PAGE_COMPARISON:")
        results = source.index('st.markdown("### Risultati PGM")')
        lab = source.index("elif active_page == PAGE_LAB:", results)
        self.assertLess(preflight, run_button)
        self.assertLess(run_button, comparison)
        self.assertLess(comparison, results)
        self.assertLess(results, lab)

    def test_quantum_tools_are_listed_only_in_the_laboratory(self) -> None:
        source = (PROJECT_ROOT / "app.py").read_text(encoding="utf-8")

        self.assertNotIn('key="activity_overview"', source)
        self.assertNotIn('"Mappa delle attività"', source)
        self.assertNotIn('key="preview_optimizer_disabled"', source)
        calls = source.split("def render_quantum_tool_strip()", 1)[1]
        self.assertEqual(calls.count("render_quantum_tool_strip()"), 2)
        self.assertLess(
            source.index("elif active_page == PAGE_LAB:"),
            source.index("        render_quantum_tool_strip()"),
        )
        self.assertIn('key="placeholder_execution_disabled"', source)

    def test_circuit_limits_expand_only_the_safe_layers(self) -> None:
        source = (PROJECT_ROOT / "app.py").read_text(encoding="utf-8")

        self.assertIn("EXACT_CIRCUIT_QUBIT_LIMIT = 10", source)
        self.assertIn("ISOLATED_SYNTHESIS_QUBIT_LIMIT = 8", source)
        self.assertIn("largest_manual_feature_count_for_circuit", source)
        self.assertIn("Nessuna feature viene ridotta", source)
        self.assertIn('"automaticamente."', source)

    def test_benchmark_requires_its_own_explicit_button(self) -> None:
        source = (PROJECT_ROOT / "app.py").read_text(encoding="utf-8")
        self.assertNotIn('key="standard_comparison_enabled"', source)
        self.assertIn('key="run_multi_classifier_comparison"', source)
        self.assertLess(
            source.index("if compare_current_clicked:"),
            source.index('st.session_state["multi_classifier_comparison"]'),
        )

    def test_feature_reduction_is_manual_and_multiseed_is_default(self) -> None:
        source = (PROJECT_ROOT / "app.py").read_text(encoding="utf-8")

        self.assertIn('"Richiedi manualmente una riduzione PCA"', source)
        self.assertIn('key="manual_feature_reduction"', source)
        self.assertNotIn("automatic_encoded_feature_count", source)
        self.assertIn('"Numero di seed di valutazione"', source)
        self.assertIn('key="evaluation_seed_count"', source)
        self.assertIn("execute_multiseed_pgm", source)

    def test_full_comparison_on_binary_datasets_is_removed(self) -> None:
        source = (PROJECT_ROOT / "app.py").read_text(encoding="utf-8")

        self.assertNotIn('key="comparison_mode"', source)
        self.assertNotIn("run_full_binary_comparison", source)
        self.assertNotIn("full_binary_comparison", source)
        self.assertNotIn("def render_full_binary_comparison", source)
        self.assertNotIn('key="standard_classifier_choice"', source)

    def test_comparison_view_has_leaderboard_forest_plot_and_heatmap(self) -> None:
        source = (PROJECT_ROOT / "app.py").read_text(encoding="utf-8")
        view = source.split("def render_multi_classifier_comparison(", 1)[1]
        view = view.split("\ndef ", 1)[0]

        leaderboard = view.index('"#### 1 · Classifica"')
        forest = view.index('"#### 2 · Differenze rispetto al PGM"')
        heatmap = view.index('"#### 3 · Tutte le metriche"')
        self.assertLess(leaderboard, forest)
        self.assertLess(forest, heatmap)
        self.assertIn('key="download_multi_comparison_csv"', view)
        per_class = view.index('render_class_level_section(comparison, entries)')
        self.assertLess(heatmap, per_class)
        self.assertIn('if len(comparison["classes"]) > 2:', view)


if __name__ == "__main__":
    unittest.main()
