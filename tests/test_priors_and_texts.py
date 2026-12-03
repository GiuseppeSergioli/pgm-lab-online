"""Uniform default priors and app texts that name every exact backend."""

from __future__ import annotations

import inspect
import re
import unittest
from pathlib import Path

import experiment
import pgm_core
from i18n import translate_text

ROOT = Path(__file__).resolve().parents[1]
APP_SOURCE = (ROOT / "app.py").read_text(encoding="utf-8")
I18N_SOURCE = (ROOT / "i18n.py").read_text(encoding="utf-8")


def _app_constant(name: str) -> str:
    match = re.search(rf"^{name} = (.+)$", APP_SOURCE, flags=re.MULTILINE)
    assert match is not None, name
    return match.group(1)


class UniformPriorDefaultTests(unittest.TestCase):
    def test_app_selectbox_defaults_to_uniform_priors(self) -> None:
        # st.selectbox shows the first option of PRIOR_LABELS by default.
        block = APP_SOURCE.split("PRIOR_LABELS = {", 1)[1].split("}", 1)[0]
        first_value = re.findall(r'"([^"]+)"\s*:\s*"(\w+)"', block)[0][1]
        self.assertEqual(first_value, "uniform")

    def test_library_defaults_are_uniform(self) -> None:
        functions = [
            pgm_core.run_c_pgm,
            pgm_core.run_k_pgm,
            pgm_core.run_r_pgm,
            pgm_core.run_all_methods,
            pgm_core.run_all_methods_scalable,
            experiment.run_experiment,
        ]
        for function in functions:
            default = inspect.signature(function).parameters["prior_mode"].default
            self.assertEqual(default, "uniform", function.__name__)

    def test_uniform_and_empirical_map_to_qunica_class_weight(self) -> None:
        self.assertEqual(pgm_core._qunica_class_weight("uniform"), "balanced")
        self.assertIsNone(pgm_core._qunica_class_weight("empirical"))

    def test_cache_schema_changes_with_the_default(self) -> None:
        self.assertIn("uniform-priors", _app_constant("EXPERIMENT_CACHE_SCHEMA"))


class BackendTextTests(unittest.TestCase):
    def test_intro_and_equivalence_expander_name_explicit_features(self) -> None:
        intro = APP_SOURCE.split('st.write(\n    "Confronto riproducibile', 1)[1].split(")\n", 1)[0]
        expander = APP_SOURCE.split("Che cosa significa 'equivalenti'?", 1)[1].split('"""', 2)[1]
        for text in (intro, expander):
            self.assertIn("k-PGM con feature esplicite", text)
            self.assertIn("k-PGM denso", text)

    def test_no_backend_text_mentions_only_k_and_r(self) -> None:
        for source in (APP_SOURCE, I18N_SOURCE):
            flat = " ".join(source.replace('"', " ").split())
            self.assertNotIn("tra k-PGM e r-PGM", flat)
            self.assertNotIn("between k-PGM and r-PGM", flat)

    def test_english_texts_name_explicit_features(self) -> None:
        intro = (
            "Confronto riproducibile tra **c-PGM**, **k-PGM** e **r-PGM (Rc-PGM)**. "
            "La classificazione conserva tutte le feature salvo riduzione PCA richiesta "
            "esplicitamente dall'utente e usa il backend esatto meno oneroso tra r-PGM, "
            "k-PGM con feature esplicite e k-PGM denso. Le prestazioni sono aggregate "
            "su più split stratificati mediante media e deviazione standard. Sul solo "
            "training set, l'app sceglie l'encoding e il fattore di rescaling; quando "
            "le dimensioni lo consentono costruisce anche il circuito quantistico della "
            "PGM mediante una dilatazione di Naimark."
        )
        self.assertIn("k-PGM with explicit features", translate_text(intro, "en"))

    def test_paper_is_not_called_revised(self) -> None:
        for source in (APP_SOURCE, I18N_SOURCE):
            self.assertNotIn("revisionato", source)
            self.assertNotIn("revised paper", source)


if __name__ == "__main__":
    unittest.main()
