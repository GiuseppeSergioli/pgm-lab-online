"""End-to-end smoke test of the Streamlit app with AppTest."""

from __future__ import annotations

from pathlib import Path
import unittest

from streamlit.testing.v1 import AppTest


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class AppSmokeTests(unittest.TestCase):
    def test_app_runs_and_shows_the_paper_conditions(self) -> None:
        app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=300)
        app.run()
        self.assertEqual([error.value for error in app.exception], [])
        condition_tables = [
            frame.value
            for frame in app.dataframe
            if "Condizione (Rc-PGM vs k-PGM denso)" in frame.value.columns
        ]
        self.assertEqual(len(condition_tables), 1)
        self.assertEqual(len(condition_tables[0]), 3)
        self.assertTrue(
            any(
                "indici di complessità asintotici" in caption.value
                for caption in app.caption
            )
        )

        run_buttons = [
            button for button in app.button if "multi-seed" in (button.label or "")
        ]
        self.assertTrue(run_buttons)
        run_buttons[0].click().run()
        self.assertEqual([error.value for error in app.exception], [])
        self.assertTrue(
            any("Backend adattivo attivo" in info.value for info in app.info)
        )


if __name__ == "__main__":
    unittest.main()
