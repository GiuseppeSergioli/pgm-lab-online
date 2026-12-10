"""Compare the PGM with several standard classifiers on one dataset.

The PGM is evaluated once over the outer seeds; every selected classifier is
then fitted on exactly the same raw train/test splits. The result keeps, for
every model, the multi-seed metric summary, the paired seed-level comparison of
balanced accuracy against the PGM, and per-class diagnostics (recall and
confusion counts) that the multiclass view needs.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
from scipy.stats import t as student_t

from classifier_benchmark import (
    class_level_diagnostics,
    classification_metrics,
    get_classifier_spec,
)
from robust_evaluation import (
    paired_seed_summary,
    select_payload_backend,
    summarize_metrics,
)

PGM_KEY = "pgm"

SplitForSeed = Callable[[dict, int], tuple[Any, np.ndarray, Any, np.ndarray]]
FitClassifier = Callable[[Any, np.ndarray, Any, np.ndarray, str, int], dict]
ProgressCallback = Callable[[int, int, str], None]


def pgm_payload_predictions(payload: Mapping[str, Any]) -> np.ndarray:
    """Predictions of the exact backend that represents the PGM in a payload."""

    result = payload["results"][select_payload_backend(payload)]
    return np.asarray(result.predictions)


def pgm_payload_metrics(payload: Mapping[str, Any]) -> dict[str, float]:
    """Test metrics of the PGM, with the same definitions as the classifiers."""

    result = payload["results"][select_payload_backend(payload)]
    return classification_metrics(
        payload["y_test"],
        result.predictions,
        classes=np.unique(payload["y_train"]),
        scores=result.scores,
    )


def paired_t_p_value(
    pgm_values: Sequence[float],
    competitor_values: Sequence[float],
) -> float:
    """Two-sided p-value of the paired Student-t test on seed differences.

    It uses the same statistic as the confidence interval of
    ``paired_seed_summary``: the p-value is below 1 − confidence level exactly
    when that interval excludes zero.
    """

    pgm = np.asarray(pgm_values, dtype=np.float64)
    competitor = np.asarray(competitor_values, dtype=np.float64)
    keep = np.isfinite(pgm) & np.isfinite(competitor)
    differences = pgm[keep] - competitor[keep]
    if differences.size < 2:
        raise ValueError("Il test appaiato richiede almeno due seed.")
    mean = float(np.mean(differences))
    deviation = float(np.std(differences, ddof=1))
    tolerance = 1e-12
    if deviation <= tolerance:
        # Identical differences on every seed (up to rounding): no spread.
        return 1.0 if abs(mean) <= tolerance else 0.0
    statistic = mean / (deviation / np.sqrt(differences.size))
    return float(2.0 * student_t.sf(abs(statistic), df=differences.size - 1))


def holm_adjusted_p_values(p_values: Sequence[float]) -> list[float]:
    """Holm step-down adjustment, returned in the input order.

    Controls the family-wise error rate over all the comparisons with the PGM
    made in one run, without assumptions on their dependence.
    """

    values = np.asarray(p_values, dtype=np.float64)
    count = values.size
    order = np.argsort(values, kind="stable")
    adjusted = np.empty(count, dtype=np.float64)
    running = 0.0
    for position, index in enumerate(order):
        running = max(running, min(1.0, (count - position) * values[index]))
        adjusted[index] = running
    return adjusted.tolist()


def apply_holm_correction(
    pgm_entry: Mapping[str, Any],
    competitors: Sequence[dict[str, Any]],
    *,
    alpha: float,
) -> None:
    """Add a ``holm`` verdict to every competitor, in place."""

    p_values = [
        paired_t_p_value(
            pgm_entry["balanced_accuracy_by_seed"],
            entry["balanced_accuracy_by_seed"],
        )
        for entry in competitors
    ]
    for entry, p_value, adjusted in zip(
        competitors, p_values, holm_adjusted_p_values(p_values)
    ):
        difference = float(entry["paired_seed_summary"]["difference_mean"])
        if adjusted < alpha and difference > 0.0:
            winner = "pgm"
        elif adjusted < alpha and difference < 0.0:
            winner = "competitor"
        else:
            winner = "tie"
        entry["holm"] = {
            "p_value": float(p_value),
            "p_adjusted": float(adjusted),
            "alpha": float(alpha),
            "winner": winner,
        }


def mean_class_recall(diagnostics: Sequence[Mapping[str, Any]]) -> list[float]:
    """Average each class recall over seeds, ignoring seeds without samples."""

    if not diagnostics:
        raise ValueError("Non ci sono diagnostiche per classe da aggregare.")
    values = np.asarray([item["recall"] for item in diagnostics], dtype=np.float64)
    means: list[float] = []
    for column in values.T:
        finite = column[np.isfinite(column)]
        means.append(float(np.mean(finite)) if finite.size else float("nan"))
    return means


def _validated_keys(classifier_keys: Sequence[str]) -> tuple[str, ...]:
    keys = tuple(str(key) for key in classifier_keys)
    if not keys:
        raise ValueError("Seleziona almeno un classificatore da confrontare.")
    if len(set(keys)) != len(keys):
        raise ValueError("Ogni classificatore può comparire una sola volta.")
    for key in keys:
        get_classifier_spec(key)
    return keys


def _common_classes(payloads: Sequence[Mapping[str, Any]]) -> np.ndarray:
    classes = np.unique(payloads[0]["y_train"])
    for payload in payloads[1:]:
        if not np.array_equal(np.unique(payload["y_train"]), classes):
            raise ValueError(
                "Le classi del training cambiano tra i seed: il confronto per "
                "classe non è definito."
            )
    return classes


def run_multi_classifier_comparison(
    pgm_evaluation: Mapping[str, Any],
    classifier_keys: Sequence[str],
    *,
    split_for_seed: SplitForSeed,
    fit_classifier: FitClassifier,
    progress: ProgressCallback | None = None,
    confidence_level: float = 0.95,
) -> dict[str, Any]:
    """Fit every selected classifier on the PGM splits and aggregate the results.

    ``split_for_seed(payload, seed)`` returns the raw split used by the PGM for
    that seed and ``fit_classifier(X_train, y_train, X_test, y_test, key, seed)``
    returns the dictionary of ``fit_standard_classifier``; the application
    passes its cached wrappers, the tests pass direct calls. A classifier that
    fails is reported in ``failures`` and does not stop the others.
    """

    keys = _validated_keys(classifier_keys)
    payloads = list(pgm_evaluation["payloads"])
    seeds = [int(seed) for seed in pgm_evaluation["seeds"]]
    if len(payloads) != len(seeds) or len(payloads) < 2:
        raise ValueError("Il confronto multi-seed richiede almeno due seed appaiati.")
    classes = _common_classes(payloads)

    pgm_metric_records = [pgm_payload_metrics(payload) for payload in payloads]
    pgm_diagnostics = [
        class_level_diagnostics(
            payload["y_test"],
            pgm_payload_predictions(payload),
            classes=classes,
        )
        for payload in payloads
    ]
    pgm_entry = {
        "key": PGM_KEY,
        "name": "PGM",
        "metric_summary": summarize_metrics(pgm_metric_records),
        "balanced_accuracy_by_seed": [
            float(record["balanced_accuracy"]) for record in pgm_metric_records
        ],
        "class_recall": mean_class_recall(pgm_diagnostics),
        "class_recall_by_seed": [item["recall"] for item in pgm_diagnostics],
        "confusion_by_seed": [item["confusion"] for item in pgm_diagnostics],
        "computational_backend": select_payload_backend(payloads[0]),
        "encoding": payloads[0].get("encoding"),
        "rescaling_factor": payloads[0].get("rescaling_factor"),
    }

    splits = [split_for_seed(payload, seed) for payload, seed in zip(payloads, seeds)]
    total_fits = len(keys) * len(seeds)
    completed_fits = 0
    competitors: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    for key in keys:
        spec = get_classifier_spec(key)
        results: list[dict] = []
        try:
            for seed, (X_train, y_train, X_test, y_test) in zip(seeds, splits):
                if progress is not None:
                    progress(completed_fits, total_fits, spec.display_name)
                results.append(
                    fit_classifier(X_train, y_train, X_test, y_test, key, seed)
                )
                completed_fits += 1
        except Exception as error:  # one failing model must not hide the others
            completed_fits += len(seeds) - len(results)
            failures.append(
                {"key": key, "name": spec.display_name, "error": str(error)}
            )
            continue
        metric_records = [result["metrics"] for result in results]
        diagnostics = [
            class_level_diagnostics(
                np.asarray(split[3]),
                np.asarray(result["predictions"]),
                classes=classes,
            )
            for split, result in zip(splits, results)
        ]
        competitors.append(
            {
                "key": key,
                "name": spec.display_name,
                "family": spec.family,
                "metric_summary": summarize_metrics(metric_records),
                "paired_seed_summary": paired_seed_summary(
                    pgm_metric_records,
                    metric_records,
                    confidence_level=confidence_level,
                ),
                "balanced_accuracy_by_seed": [
                    float(record["balanced_accuracy"]) for record in metric_records
                ],
                "class_recall": mean_class_recall(diagnostics),
                "class_recall_by_seed": [item["recall"] for item in diagnostics],
                "confusion_by_seed": [item["confusion"] for item in diagnostics],
                "fit_seconds_mean": float(
                    np.mean([result["fit_seconds"] for result in results])
                ),
                "best_parameters_by_seed": [
                    result["best_parameters"] for result in results
                ],
                "tuning_messages": sorted(
                    {result["tuning_message"] for result in results} - {""}
                ),
            }
        )
    if progress is not None:
        progress(total_fits, total_fits, "")
    if competitors:
        apply_holm_correction(
            pgm_entry, competitors, alpha=1.0 - float(confidence_level)
        )

    return {
        "seeds": tuple(seeds),
        "seed_count": len(seeds),
        "classes": classes.tolist(),
        "confidence_level": float(confidence_level),
        "pgm": pgm_entry,
        "competitors": competitors,
        "failures": failures,
        "leaderboard": leaderboard_rows(pgm_entry, competitors),
    }


def leaderboard_rows(
    pgm_entry: Mapping[str, Any],
    competitors: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """One row per model, best mean balanced accuracy first.

    ``winner`` is the Holm-corrected verdict; ``winner_unadjusted`` keeps the
    verdict of the single confidence interval. ``difference`` is PGM − classifier, the convention of the existing
    single-classifier comparison: a positive value favours the PGM.
    """

    pgm_balanced = pgm_entry["metric_summary"]["balanced_accuracy"]
    rows: list[dict[str, Any]] = [
        {
            "key": PGM_KEY,
            "name": pgm_entry["name"],
            "is_pgm": True,
            "balanced_accuracy_mean": float(pgm_balanced["mean"]),
            "balanced_accuracy_std": float(pgm_balanced["std"]),
            "difference_mean": None,
            "confidence_lower": None,
            "confidence_upper": None,
            "p_value": None,
            "p_adjusted": None,
            "winner": None,
            "winner_unadjusted": None,
        }
    ]
    for entry in competitors:
        balanced = entry["metric_summary"]["balanced_accuracy"]
        paired = entry["paired_seed_summary"]
        holm = entry.get("holm")
        rows.append(
            {
                "key": entry["key"],
                "name": entry["name"],
                "is_pgm": False,
                "balanced_accuracy_mean": float(balanced["mean"]),
                "balanced_accuracy_std": float(balanced["std"]),
                "difference_mean": float(paired["difference_mean"]),
                "confidence_lower": float(paired["confidence_lower"]),
                "confidence_upper": float(paired["confidence_upper"]),
                "p_value": holm["p_value"] if holm else None,
                "p_adjusted": holm["p_adjusted"] if holm else None,
                # The verdict is the Holm-corrected one when available.
                "winner": holm["winner"] if holm else paired["winner"],
                "winner_unadjusted": paired["winner"],
            }
        )
    rows.sort(
        key=lambda row: (
            -row["balanced_accuracy_mean"]
            if np.isfinite(row["balanced_accuracy_mean"])
            else float("inf"),
            not row["is_pgm"],
            row["name"],
        )
    )
    for rank, row in enumerate(rows, start=1):
        row["rank"] = rank
    return rows
