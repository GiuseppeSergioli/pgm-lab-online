"""Layout A, step 3: PGM results are grouped in four tabs."""

from __future__ import annotations

from pathlib import Path
import unittest

from streamlit.testing.v1 import AppTest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULT_TABS = [
    "Riepilogo multi-seed",
    "Encoding e rescaling",
    "Classificazione test",
    "Equivalenza e diagnostica",
]


class ResultTabsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=300)
        self.app.run()
        self.assertEqual([error.value for error in self.app.exception], [])

    def run_pgm(self) -> None:
        self.app.button(key="run_multiseed_pgm").click().run()
        self.assertEqual([error.value for error in self.app.exception], [])

    def test_no_result_tabs_before_the_run(self) -> None:
        self.assertEqual([tab.label for tab in self.app.main.tabs], [])

    def test_results_are_grouped_in_four_tabs(self) -> None:
        self.run_pgm()
        labels = [tab.label for tab in self.app.main.tabs]
        self.assertEqual(labels[:4], RESULT_TABS)
        summary, encoding, classification, equivalence = self.app.main.tabs[:4]
        self.assertTrue(
            any("Balanced accuracy" in metric.label for metric in summary.metric)
        )
        self.assertIn(
            "Dettaglio della valutazione multi-seed",
            [expander.label for expander in summary.expander],
        )
        self.assertIn(
            "Encoding selezionato", [metric.label for metric in encoding.metric]
        )
        self.assertIn(
            "**Confronto degli encoding sul training set**",
            [item.value for item in encoding.markdown],
        )
        self.assertIn(
            "Campioni test", [metric.label for metric in classification.metric]
        )
        self.assertGreaterEqual(len(classification.dataframe), 2)
        self.assertIn(
            "Diagnostica numerica",
            [expander.label for expander in equivalence.expander],
        )
        self.assertIn(
            "#### Complessità con i valori effettivi del run",
            [item.value for item in equivalence.markdown],
        )
        self.assertIn(
            "open_lab_from_results", {button.key for button in self.app.main.button}
        )

    def test_result_tabs_are_translated_in_english(self) -> None:
        self.app.sidebar.button(key="language_en").click().run()
        self.run_pgm()
        self.assertEqual(
            [tab.label for tab in self.app.main.tabs][:4],
            [
                "Multi-seed summary",
                "Encoding and rescaling",
                "Test classification",
                "Equivalence and diagnostics",
            ],
        )

    def test_results_no_longer_point_below(self) -> None:
        source = (PROJECT_ROOT / "app.py").read_text(encoding="utf-8")
        self.assertNotIn("è usato sotto soltanto", source)
        self.assertNotIn("#### Classificazione test (calcolo classico adattivo)", source)


if __name__ == "__main__":
    unittest.main()
