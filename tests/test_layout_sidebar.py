"""Layout A, step 1: PGM data and parameters live in the sidebar."""

from __future__ import annotations

from pathlib import Path
import unittest

from streamlit.testing.v1 import AppTest

from i18n import translate_text


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SIDEBAR_WIDGET_KEYS = (
    "dataset_choice",
    "copies_choice",
    "memory_budget_choice",
    "manual_feature_reduction",
    "split_seed_choice",
    "class_prior_choice",
    "evaluation_seed_count",
    "spectral_tolerance_choice",
)


def _keys(block) -> set[str]:
    keys = set()
    for kind in ("selectbox", "slider", "select_slider", "toggle", "number_input"):
        keys.update(widget.key for widget in getattr(block, kind) if widget.key)
    return keys


def _sidebar_badges(app: AppTest) -> list[str]:
    return [
        item.value for item in app.sidebar.markdown if "-badge[" in item.value
    ]


class SidebarLayoutTests(unittest.TestCase):
    def setUp(self) -> None:
        self.app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=300)
        self.app.run()
        self.assertEqual([error.value for error in self.app.exception], [])

    def test_parameters_are_in_the_sidebar_and_not_in_the_page(self) -> None:
        sidebar_keys = _keys(self.app.sidebar)
        main_keys = _keys(self.app.main)
        for key in SIDEBAR_WIDGET_KEYS:
            self.assertIn(key, sidebar_keys)
            self.assertNotIn(key, main_keys)
        sidebar_buttons = {button.key for button in self.app.sidebar.button}
        self.assertTrue({"language_it", "language_en"} <= sidebar_buttons)
        summary = [caption.value for caption in self.app.sidebar.caption]
        self.assertIn(
            "Test set 20% · seed iniziale 42 · 10 seed di valutazione · "
            "prior uniformi · tol 10^-10",
            summary,
        )

    def test_feasibility_box_comes_first_in_the_page(self) -> None:
        headings = [item.value for item in self.app.main.markdown]
        self.assertIn("### Dimensioni e fattibilità", headings)
        expanders = [expander.label for expander in self.app.main.expander]
        self.assertLess(
            expanders.index("Catalogo dei dataset disponibili"),
            expanders.index("Complessità e condizioni dell'articolo"),
        )
        source = (PROJECT_ROOT / "app.py").read_text(encoding="utf-8")
        self.assertLess(
            source.index('key="feasibility_overview"'),
            source.index('"1. Confronto con altri classificatori"'),
        )

    def test_status_badges_follow_the_run(self) -> None:
        self.assertIn(":gray-badge[Run PGM non ancora eseguito]", _sidebar_badges(self.app))
        self.assertTrue(
            any(badge.startswith(":green-badge[Backend: ") for badge in _sidebar_badges(self.app))
        )
        self.app.button(key="run_multiseed_pgm").click().run()
        self.assertEqual([error.value for error in self.app.exception], [])
        self.assertIn(":green-badge[Run PGM aggiornato]", _sidebar_badges(self.app))
        self.app.sidebar.slider(key="copies_choice").set_value(3).run()
        self.assertIn(":orange-badge[Run PGM da rieseguire]", _sidebar_badges(self.app))

    def test_sidebar_labels_are_translated(self) -> None:
        self.app.button(key="language_en").click().run()
        self.assertEqual([error.value for error in self.app.exception], [])
        sidebar_text = [item.value for item in self.app.sidebar.markdown]
        self.assertIn("### Data and PGM parameters", sidebar_text)
        self.assertIn(":gray-badge[PGM run not yet executed]", sidebar_text)
        captions = [caption.value for caption in self.app.sidebar.caption]
        self.assertIn(
            "Test set 20% · initial seed 42 · 10 evaluation seeds · "
            "uniform priors · tol 10^-10",
            captions,
        )
        self.assertIn("Configuration status", captions)
        for italian, english in (
            ("Catalogo dei dataset disponibili", "Available dataset catalogue"),
            ("### Dimensioni e fattibilità", "### Dimensions and feasibility"),
            ("Complessità e condizioni dell'articolo", "Complexity and conditions from the paper"),
            ("Circuito: 9 qubit, solo schema", "Circuit: 9 qubit, schematic only"),
            ("Run PGM da rieseguire", "PGM run must be rerun"),
        ):
            self.assertEqual(translate_text(italian, "en"), english)


if __name__ == "__main__":
    unittest.main()
