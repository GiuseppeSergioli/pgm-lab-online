"""The app follows the style of the approved layout A mockup."""

from __future__ import annotations

from pathlib import Path
import re
import tomllib
import unittest

from streamlit.testing.v1 import AppTest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_SOURCE = (PROJECT_ROOT / "app.py").read_text(encoding="utf-8")
STYLE = re.search(r"<style>(.*?)</style>", APP_SOURCE, flags=re.DOTALL).group(1)


class MockupStyleTests(unittest.TestCase):
    def test_theme_uses_the_mockup_font_and_palette(self) -> None:
        theme = tomllib.loads(
            (PROJECT_ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8")
        )["theme"]
        self.assertTrue(theme["font"].startswith("Hanken Grotesk:https://fonts.googleapis.com/"))
        self.assertEqual(theme["primaryColor"], "#6F42C1")
        self.assertEqual(theme["backgroundColor"], "#F5F8FB")
        self.assertEqual(theme["textColor"], "#1B2738")
        self.assertEqual(theme["sidebar"]["backgroundColor"], "#E9EFF5")

    def test_css_targets_the_current_streamlit_markup(self) -> None:
        self.assertNotIn("data-baseweb=\"tab", STYLE)
        self.assertNotIn("div.stButton > button", STYLE)
        self.assertIn('[data-testid="stTab"]', STYLE)
        self.assertIn(".st-key-active_page", STYLE)
        self.assertIn(".st-key-language_buttons", STYLE)
        self.assertIn('[aria-checked="true"]', STYLE)

    def test_sidebar_starts_with_logo_badge_and_language_switch(self) -> None:
        app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=300)
        app.run()
        self.assertEqual([error.value for error in app.exception], [])
        self.assertIn(
            '<div class="sidebar-logo">PGM Lab</div>',
            [item.value for item in app.sidebar.markdown],
        )
        self.assertEqual(app.sidebar.button(key="language_it").label, "IT")
        self.assertEqual(app.sidebar.button(key="language_en").label, "EN")
        self.assertEqual(len(app.main.title), 0)
        self.assertTrue(
            any(caption.value.startswith("Versione ") for caption in app.sidebar.caption)
        )


if __name__ == "__main__":
    unittest.main()
