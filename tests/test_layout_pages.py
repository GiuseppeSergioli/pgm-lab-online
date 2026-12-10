"""Layout A, step 2: the app is split into four pages chosen in the sidebar."""

from __future__ import annotations

from pathlib import Path
import unittest

from streamlit.testing.v1 import AppTest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PAGES = ("classificazione", "confronto", "laboratorio", "guida")


def _badges(block) -> list[str]:
    return [item.value for item in block.markdown if "-badge[" in item.value]


class PageLayoutTests(unittest.TestCase):
    def setUp(self) -> None:
        self.app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=300)
        self.app.run()
        self.assertEqual([error.value for error in self.app.exception], [])

    def open(self, page: str) -> None:
        self.app.sidebar.radio(key="active_page").set_value(page).run()
        self.assertEqual([error.value for error in self.app.exception], [])

    def test_every_page_renders_without_errors(self) -> None:
        self.assertEqual(list(self.app.sidebar.radio(key="active_page").options), [
            "Classificazione PGM",
            "Confronto classificatori",
            "Laboratorio quantistico",
            "Guida e teoria",
        ])
        for page in PAGES:
            self.open(page)
            self.assertEqual(self.app.session_state["active_page"], page)

    def test_run_button_lives_only_on_the_pgm_page(self) -> None:
        main_buttons = {button.key for button in self.app.main.button}
        self.assertIn("run_multiseed_pgm", main_buttons)
        self.open("guida")
        self.assertNotIn("run_multiseed_pgm", {b.key for b in self.app.main.button})

    def test_sidebar_parameters_persist_across_pages(self) -> None:
        self.app.sidebar.slider(key="copies_choice").set_value(3).run()
        for page in ("confronto", "laboratorio", "guida", "classificazione"):
            self.open(page)
            self.assertEqual(self.app.sidebar.slider(key="copies_choice").value, 3)

    def test_classifier_selection_has_defaults_and_persists(self) -> None:
        self.open("confronto")
        selection = self.app.multiselect(key="comparison_classifier_keys")
        self.assertEqual(
            selection.value,
            [
                "rbf_svm",
                "random_forest",
                "logistic_regression",
                "knn",
                "gaussian_nb",
                "decision_tree",
            ],
        )
        self.app.button(key="select_all_classifiers").click().run()
        self.assertEqual(
            len(self.app.multiselect(key="comparison_classifier_keys").value), 17
        )
        self.app.multiselect(key="comparison_classifier_keys").set_value(
            ["knn"]
        ).run()
        self.open("guida")
        self.open("confronto")
        self.assertEqual(
            self.app.multiselect(key="comparison_classifier_keys").value, ["knn"]
        )
        self.app.button(key="restore_default_classifiers").click().run()
        self.assertEqual(
            len(self.app.multiselect(key="comparison_classifier_keys").value), 6
        )

    def test_empty_selection_disables_the_comparison(self) -> None:
        self.open("confronto")
        self.app.multiselect(key="comparison_classifier_keys").set_value([]).run()
        self.assertTrue(
            self.app.button(key="run_multi_classifier_comparison").disabled
        )

    def test_comparison_page_starts_with_a_compact_status_row(self) -> None:
        self.open("confronto")
        headings = [item.value for item in self.app.main.markdown]
        self.assertNotIn("### Dimensioni e fattibilità", headings)
        self.assertIn("**Iris** · c = 2 · 10 seed di valutazione", headings)
        self.assertIn(":green-badge[r-PGM]", headings)
        self.assertIn(":blue-badge[6 qubit]", headings)
        expanders = [expander.label for expander in self.app.main.expander]
        self.assertEqual(expanders[0], "Dimensioni e fattibilità")
        self.assertIn(
            "N training stimato",
            [metric.label for metric in self.app.main.expander[0].metric],
        )

    def test_pgm_page_has_no_activity_map(self) -> None:
        expanders = [expander.label for expander in self.app.main.expander]
        self.assertNotIn("Mappa delle attività", expanders)
        self.assertIn("Complessità e condizioni dell'articolo", expanders)
        self.assertEqual(
            [button.key for button in self.app.main.button if button.disabled
             and button.key and button.key.startswith("preview_")],
            [],
        )

    def test_lab_status_follows_the_run(self) -> None:
        self.open("laboratorio")
        self.assertIn(":gray-badge[nessun run eseguito]", _badges(self.app.main))
        self.app.button(key="run_multiseed_pgm_lab").click().run()
        self.assertEqual([error.value for error in self.app.exception], [])
        self.assertIn(":green-badge[coerente con i parametri]", _badges(self.app.main))
        self.app.sidebar.slider(key="copies_choice").set_value(3).run()
        self.assertTrue(
            any(badge.startswith(":orange-badge[") for badge in _badges(self.app.main))
        )

    def test_comparison_run_becomes_the_current_run(self) -> None:
        self.open("confronto")
        self.app.multiselect(key="comparison_classifier_keys").set_value(
            ["knn", "logistic_regression"]
        ).run()
        self.app.button(key="run_multi_classifier_comparison").click().run()
        self.assertEqual([error.value for error in self.app.exception], [])
        markdown = " ".join(item.value for item in self.app.main.markdown)
        self.assertIn("#### 1 · Classifica", markdown)
        self.assertIn("#### 3 · Tutte le metriche", markdown)
        captions = " ".join(item.value for item in self.app.main.caption)
        self.assertIn("correzione di Holm per i 2 confronti", captions)
        leaderboard = self.app.session_state["multi_classifier_comparison"][
            "comparison"
        ]["leaderboard"]
        for row in leaderboard:
            if not row["is_pgm"]:
                self.assertGreaterEqual(row["p_adjusted"], row["p_value"])
        # Iris has three classes: the per-class section is shown.
        self.assertIn("#### 4 · Recall per classe", markdown)
        self.assertIn("confusion_model_choice", {box.key for box in self.app.main.selectbox})
        self.app.selectbox(key="confusion_model_choice").set_value(
            "logistic_regression"
        ).run()
        self.app.selectbox(key="confusion_seed_choice").set_value(1).run()
        self.assertEqual([error.value for error in self.app.exception], [])
        comparison = self.app.session_state["multi_classifier_comparison"]
        self.assertEqual(
            [entry["key"] for entry in comparison["comparison"]["competitors"]],
            ["knn", "logistic_regression"],
        )
        self.assertIsNotNone(self.app.session_state["last_pgm_run"])
        self.assertIn("open_lab_from_comparison", {b.key for b in self.app.main.button})
        self.app.button(key="open_lab_from_comparison").click().run()
        self.assertEqual(self.app.session_state["active_page"], "laboratorio")
        self.assertIn(":green-badge[coerente con i parametri]", _badges(self.app.main))

    def test_binary_dataset_has_no_per_class_section(self) -> None:
        self.app.sidebar.selectbox(key="dataset_choice").set_value("two_moons").run()
        self.open("confronto")
        self.app.multiselect(key="comparison_classifier_keys").set_value(
            ["knn"]
        ).run()
        self.app.button(key="run_multi_classifier_comparison").click().run()
        self.assertEqual([error.value for error in self.app.exception], [])
        markdown = " ".join(item.value for item in self.app.main.markdown)
        self.assertIn("#### 3 · Tutte le metriche", markdown)
        self.assertNotIn("#### 4 · Recall per classe", markdown)

    def test_pages_are_translated_in_english(self) -> None:
        self.app.sidebar.button(key="language_en").click().run()
        self.assertEqual(list(self.app.sidebar.radio(key="active_page").options), [
            "PGM classification",
            "Classifier comparison",
            "Quantum laboratory",
            "Guide and theory",
        ])


if __name__ == "__main__":
    unittest.main()
