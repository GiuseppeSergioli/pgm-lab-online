"""Complexity expressions, advantage conditions and backend selection.

All expressions follow the revised version of *Computational Complexity Analysis
of Quantum-Inspired Pretty Good Measurement Classifiers*.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import comb


@dataclass(frozen=True)
class ComplexityRow:
    method: str
    working_dimension: int
    training_time_big_o: str
    training_time_proxy: int
    training_memory_big_o: str
    training_memory_elements: int
    prediction_time_big_o: str
    prediction_time_proxy: int
    prediction_memory_big_o: str
    prediction_memory_elements: int


@dataclass(frozen=True)
class FeasibilityEstimate:
    feasible: bool
    reasons: tuple[str, ...]
    estimated_peak_bytes: int
    largest_dense_dimension: int


def representation_dimensions(dimension: int, copies: int) -> tuple[int, int]:
    if dimension < 1 or copies < 1:
        raise ValueError("dimension e copies devono essere >= 1")
    return dimension**copies, comb(dimension + copies - 1, copies)


def _qubits_for_dimension(dimension: int) -> int:
    if dimension < 1:
        raise ValueError("La dimensione deve essere positiva.")
    return (dimension - 1).bit_length()


def automatic_encoded_feature_count(
    raw_feature_count: int,
    copies: int,
    class_count: int,
    *,
    max_tensor_dimension: int = 512,
    max_total_qubits: int = 7,
    minimum_feature_count: int = 2,
    added_encoding_features: int = 0,
) -> int:
    """Largest *base* feature count that keeps all PGMs executable.

    The guard simultaneously bounds the explicit c-PGM tensor dimension and the
    qubits required by the reduced symmetric representation plus the outcome
    register. added_encoding_features reserves coordinates introduced after
    preprocessing (one for the stereographic map). A caller can then fit a
    train-only dimensionality reduction when this count is smaller than the raw
    dataset dimension.
    """

    if min(raw_feature_count, copies, class_count) < 1:
        raise ValueError("Feature, copie e classi devono essere positive.")
    if max_tensor_dimension < 1 or max_total_qubits < 1:
        raise ValueError("I limiti automatici devono essere positivi.")
    if added_encoding_features < 0:
        raise ValueError("Le feature aggiunte dall'encoding non possono essere negative.")
    lower = min(raw_feature_count, max(1, minimum_feature_count))
    outcome_qubits = _qubits_for_dimension(class_count)
    for candidate in range(raw_feature_count, lower - 1, -1):
        encoded_dimension = candidate + added_encoding_features
        tensor_dimension, symmetric_dimension = representation_dimensions(
            encoded_dimension, copies
        )
        total_qubits = (
            _qubits_for_dimension(symmetric_dimension) + outcome_qubits
        )
        if (
            tensor_dimension <= max_tensor_dimension
            and total_qubits <= max_total_qubits
        ):
            return candidate
    raise ValueError(
        "Nessuna dimensione di codifica soddisfa contemporaneamente i limiti "
        "classici e quantistici selezionati."
    )


def paper_complexities(
    n_train: int,
    dimension: int,
    copies: int,
    class_count: int,
    gram_rank: int | None = None,
) -> list[ComplexityRow]:
    """Return the complexity terms of the revised paper with numeric values.

    Tables 1, 2, 5 and 6 of the revised paper: c-PGM, dense k-PGM, Rc-PGM and
    the k-PGM with explicit features. ``dimension`` is the encoded dimension d.
    Before a run the rank r_{G^c} is unknown and its upper bound
    min(N, d_sym) is used. The integer proxies are dominant-term counts, not
    measured FLOPs; training memory follows the batched convention of the paper.
    """

    tensor_dimension, symmetric_dimension = representation_dimensions(dimension, copies)
    rank = (
        min(int(n_train), symmetric_dimension)
        if gram_rank is None
        else int(gram_rank)
    )
    thin_dimension = min(int(n_train), symmetric_dimension)
    return [
        ComplexityRow(
            method="c-PGM",
            working_dimension=tensor_dimension,
            training_time_big_o="O(max(N d^(2c), l d^(3c)))",
            training_time_proxy=max(
                n_train * tensor_dimension**2,
                class_count * tensor_dimension**3,
            ),
            training_memory_big_o="O(N d^(2c))",
            training_memory_elements=n_train * tensor_dimension**2,
            prediction_time_big_o="O(l d^(2c))",
            prediction_time_proxy=class_count * tensor_dimension**2,
            prediction_memory_big_o="O(l d^(2c))",
            prediction_memory_elements=class_count * tensor_dimension**2,
        ),
        ComplexityRow(
            method="k-PGM",
            working_dimension=n_train,
            training_time_big_o="O(d N^2 + N^3)",
            training_time_proxy=dimension * n_train**2 + n_train**3,
            training_memory_big_o="O(N^2 + N d)",
            training_memory_elements=n_train**2 + n_train * dimension,
            prediction_time_big_o="O(N (d + r_Gc))",
            prediction_time_proxy=n_train * (dimension + rank),
            prediction_memory_big_o="O(N (d + r_Gc))",
            prediction_memory_elements=n_train * (dimension + rank),
        ),
        ComplexityRow(
            method="k-PGM (feature esplicite)",
            working_dimension=thin_dimension,
            training_time_big_o="O(N d d_sym + N d_sym^2)",
            training_time_proxy=(
                n_train * dimension * symmetric_dimension
                + n_train * symmetric_dimension**2
            ),
            training_memory_big_o="O(N d_sym + N d)",
            training_memory_elements=(
                n_train * symmetric_dimension + n_train * dimension
            ),
            prediction_time_big_o="O(N (d + r_Gc))",
            prediction_time_proxy=n_train * (dimension + rank),
            prediction_memory_big_o="O(N (d + r_Gc))",
            prediction_memory_elements=n_train * (dimension + rank),
        ),
        ComplexityRow(
            method="r-PGM",
            working_dimension=symmetric_dimension,
            training_time_big_o="O(max(N d_sym^2, l d_sym^3))",
            training_time_proxy=max(
                n_train * symmetric_dimension**2,
                class_count * symmetric_dimension**3,
            ),
            training_memory_big_o="O(N d_sym^2)",
            training_memory_elements=n_train * symmetric_dimension**2,
            prediction_time_big_o="O(l d_sym^2)",
            prediction_time_proxy=class_count * symmetric_dimension**2,
            prediction_memory_big_o="O(l d_sym^2)",
            prediction_memory_elements=class_count * symmetric_dimension**2,
        ),
    ]


@dataclass(frozen=True)
class AdvantageConditions:
    """The three Rc-PGM vs dense k-PGM conditions of the revised paper."""

    training_time: bool
    training_memory: bool
    prediction: bool


def rc_pgm_advantage_conditions(
    n_train: int,
    dimension: int,
    symmetric_dimension: int,
    class_count: int,
    gram_rank: int,
) -> AdvantageConditions:
    """Evaluate the strict inequalities of the revised paper, in exact arithmetic.

    * training time: N > l^(1/3) d_sym, i.e. N^3 > l d_sym^3;
    * training memory (batched): N > d_sym^2;
    * prediction time and memory: N > l d_sym^2 / (d + r_{G^c}).
    """

    values = (n_train, dimension, symmetric_dimension, class_count, gram_rank)
    if any(int(value) < 0 for value in values) or min(
        n_train, dimension, symmetric_dimension, class_count
    ) < 1:
        raise ValueError("N, d, d_sym e l devono essere positivi e il rank >= 0.")
    n = int(n_train)
    d_sym = int(symmetric_dimension)
    return AdvantageConditions(
        training_time=n**3 > int(class_count) * d_sym**3,
        training_memory=n > d_sym**2,
        prediction=n * (int(dimension) + int(gram_rank))
        > int(class_count) * d_sym**2,
    )


BACKEND_REDUCED = "r-PGM"
BACKEND_KERNEL_FEATURES = "k-PGM (feature esplicite)"
BACKEND_KERNEL_DENSE = "k-PGM"
BACKEND_PREFERENCE = (BACKEND_REDUCED, BACKEND_KERNEL_FEATURES, BACKEND_KERNEL_DENSE)


@dataclass(frozen=True)
class BackendChoice:
    backend: str
    solver: str | None
    working_dimension: int
    cost_proxy: int
    memory_bytes: int
    feasible: bool
    candidates: tuple[dict, ...]
    conditions: AdvantageConditions


def select_backend(
    n_train: int,
    n_test: int,
    dimension: int,
    copies: int,
    class_count: int,
    *,
    gram_rank: int | None = None,
    dense_dimension_limit: int = 2_000,
    memory_budget_bytes: int | None = None,
) -> BackendChoice:
    """Choose the cheapest exact realization with the proxies of the revised paper.

    The candidates are Rc-PGM, the k-PGM with explicit features (only when
    d_sym < N, as ``KPGM(solver="auto")``) and the dense k-PGM. The cost is the
    training-time proxy plus ``n_test`` times the prediction-time proxy, i.e. the
    work of one train/test evaluation. Rc-PGM and the k-PGM with explicit features
    are admissible only when d_sym does not exceed ``dense_dimension_limit``; the
    dense k-PGM is bounded by N, checked by the caller. If a budget is given, the
    training-memory estimate of a candidate must also fit in it. Ties are broken in the
    order Rc-PGM, k-PGM with explicit features, dense k-PGM. If no candidate is
    admissible the cheapest one is returned with ``feasible=False``.
    """

    if min(n_train, dimension, copies, class_count) < 1 or n_test < 0:
        raise ValueError("Valori non validi per la scelta del backend.")
    if dense_dimension_limit < 1:
        raise ValueError("Il limite di dimensione deve essere positivo.")
    _, symmetric_dimension = representation_dimensions(dimension, copies)
    rows = {
        row.method: row
        for row in paper_complexities(
            n_train, dimension, copies, class_count, gram_rank
        )
    }
    rank = (
        min(int(n_train), symmetric_dimension)
        if gram_rank is None
        else int(gram_rank)
    )
    reduced_prediction = (
        rows["r-PGM"].prediction_time_proxy + dimension * symmetric_dimension
    )
    specs = [
        (
            BACKEND_REDUCED,
            None,
            symmetric_dimension,
            rows["r-PGM"].training_time_proxy
            + n_train * dimension * symmetric_dimension,
            reduced_prediction,
            rows["r-PGM"].training_memory_elements,
        ),
    ]
    if symmetric_dimension < n_train:
        row = rows["k-PGM (feature esplicite)"]
        specs.append(
            (
                BACKEND_KERNEL_FEATURES,
                "features",
                row.working_dimension,
                row.training_time_proxy,
                row.prediction_time_proxy,
                row.training_memory_elements,
            )
        )
    row = rows["k-PGM"]
    specs.append(
        (
            BACKEND_KERNEL_DENSE,
            "dense",
            n_train,
            row.training_time_proxy,
            row.prediction_time_proxy,
            row.training_memory_elements,
        )
    )

    candidates = []
    for name, solver, working, train_cost, predict_cost, memory in specs:
        memory_bytes = 8 * int(memory)
        # The explicit-dimension limit bounds d_sym, the size of the explicit
        # features (Rc-PGM and k-PGM with explicit features). The dense k-PGM is
        # bounded by N, which the app checks separately before any run.
        within_limit = (
            name == BACKEND_KERNEL_DENSE
            or symmetric_dimension <= dense_dimension_limit
        )
        admissible = within_limit and (
            memory_budget_bytes is None or memory_bytes <= memory_budget_bytes
        )
        candidates.append(
            {
                "backend": name,
                "solver": solver,
                "working_dimension": int(working),
                "cost_proxy": int(train_cost + n_test * predict_cost),
                "memory_bytes": memory_bytes,
                "admissible": bool(admissible),
            }
        )

    def order(candidate: dict) -> tuple[int, int]:
        return candidate["cost_proxy"], BACKEND_PREFERENCE.index(candidate["backend"])

    admissible = [candidate for candidate in candidates if candidate["admissible"]]
    best = min(admissible or candidates, key=order)
    return BackendChoice(
        backend=best["backend"],
        solver=best["solver"],
        working_dimension=best["working_dimension"],
        cost_proxy=best["cost_proxy"],
        memory_bytes=best["memory_bytes"],
        feasible=bool(admissible),
        candidates=tuple(candidates),
        conditions=rc_pgm_advantage_conditions(
            n_train, dimension, symmetric_dimension, class_count, rank
        ),
    )


def implementation_feasibility(
    n_train: int,
    n_test: int,
    dimension: int,
    copies: int,
    memory_budget_bytes: int,
    dense_dimension_limit: int = 2_000,
) -> FeasibilityEstimate:
    """Conservative guard for the concrete optimized NumPy implementation."""

    tensor_dimension, symmetric_dimension = representation_dimensions(dimension, copies)
    # The largest c-PGM allocation is dominated by eigendecomposition workspaces.
    tensor_bytes = 8 * (
        3 * n_train * tensor_dimension
        + n_test * tensor_dimension
        + 8 * tensor_dimension**2
    )
    reduced_bytes = 8 * (
        3 * n_train * symmetric_dimension
        + n_test * symmetric_dimension
        + 8 * symmetric_dimension**2
    )
    kernel_bytes = 8 * (8 * n_train**2 + n_train * dimension)
    peak = max(tensor_bytes, reduced_bytes, kernel_bytes)
    largest = max(tensor_dimension, symmetric_dimension, n_train)
    reasons: list[str] = []
    if peak > memory_budget_bytes:
        reasons.append(
            "la RAM di picco stimata per l'implementazione supera il budget selezionato"
        )
    if largest > dense_dimension_limit:
        reasons.append(
            f"una diagonalizzazione densa avrebbe dimensione {largest:,}, oltre il limite "
            f"prudenziale {dense_dimension_limit:,}"
        )
    return FeasibilityEstimate(
        feasible=not reasons,
        reasons=tuple(reasons),
        estimated_peak_bytes=peak,
        largest_dense_dimension=largest,
    )


def human_bytes(byte_count: int) -> str:
    value = float(byte_count)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB", "PiB", "EiB"):
        if abs(value) < 1024.0:
            return f"{value:.2f} {unit}"
        value /= 1024.0
    return f"{value:.2f} ZiB"


def scientific_integer(value: int) -> str:
    if value == 0:
        return "0"
    return f"{value:.3e}"
