"""README and local test tooling match the current app."""

from __future__ import annotations

import configparser
from pathlib import Path
import unittest


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class DocsAndToolingTests(unittest.TestCase):
    def test_readme_describes_the_page_layout_and_qunica(self) -> None:
        readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
        for text in (
            "## Interfaccia",
            "Barra laterale",
            "Classificazione PGM",
            "Confronto classificatori",
            "Laboratorio quantistico",
            "Guida e teoria",
            "Impostazioni avanzate",
            "qunica",
            "torch==2.5.1",
            "k-PGM con feature esplicite",
            "python -m pytest",
        ):
            self.assertIn(text, readme)
        self.assertNotIn("| k-PGM | `O(N^3)` |", readme)

    def test_readme_describes_the_multi_classifier_comparison(self) -> None:
        readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
        interface = readme.split("## Interfaccia", 1)[1].split("\n## ", 1)[0]
        self.assertIn("uno o più dei 17", interface)
        self.assertNotIn("full comparison", interface)
        self.assertIn("multi_comparison.py", readme)
        self.assertIn("correzione di Holm", readme)
        self.assertIn("Full comparison rimosso", readme)

    def test_pytest_runs_without_the_aqt_plugin(self) -> None:
        config = configparser.ConfigParser()
        config.read(PROJECT_ROOT / "pytest.ini", encoding="utf-8")
        self.assertIn("-p no:pytest_qiskit_aqt", config["pytest"]["addopts"])
        self.assertEqual(config["pytest"]["testpaths"].strip(), "tests")
        requirements = (PROJECT_ROOT / "requirements-dev.txt").read_text(
            encoding="utf-8"
        )
        self.assertIn("pytest", requirements)


if __name__ == "__main__":
    unittest.main()
