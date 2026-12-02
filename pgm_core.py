"""c-PGM, k-PGM and reduced c-PGM computed with the qunica estimators.

The classifiers are the ones of the ``qunica`` package (``qunica/classifiers``):
``CPGM``, ``KPGM`` and ``RcPGM``. This module adapts them to the interface used
by the app (``MethodResult``) and keeps the explicit feature maps used by the
quantum circuit construction.

The three public entry points use different representations:

* c-PGM: explicit tensor feature vector x ** (tensor c), dimension d**c;
* r-PGM: explicit minimal symmetric feature map, dimension C(d+c-1, c);
* k-PGM: weighted Gram matrix, dimension N_train.

All three use the same class priors and the same absolute eigenvalue threshold
``tol`` of qunica, so that their predictions can be meaningfully compared.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations_with_replacement
from math import comb, lgamma
from threading import RLock
from time import perf_counter
from typing import Literal

import numpy as np
import torch
from numpy.typing import NDArray

from complexity import BACKEND_REDUCED, select_backend


FloatArray = NDArray[np.float64]
PriorMode = Literal["uniform", "empirical"]


@dataclass(frozen=True)
class MethodResult:
    """Output and diagnostics for one classifier."""

    method: str
    predictions: NDArray
    scores: FloatArray
    rank: int
    representation_dimension: int
    train_seconds: float
    predict_seconds: float
    spectral_threshold: float
    minimum_eigenvalue: float
    model_state_bytes: int
    maximum_feature_norm_error: float
    execution_mode: str = "esplicita indipendente"


def _as_float_matrix(X: NDArray, name: str) -> FloatArray:
    matrix = np.asarray(X, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError(f"{name} deve essere una matrice bidimensionale.")
    if not np.isfinite(matrix).all():
        raise ValueError(f"{name} contiene valori NaN o infiniti.")
    return matrix


def _validate_inputs(
    X_train: NDArray,
    y_train: NDArray,
    X_test: NDArray,
    copies: int,
) -> tuple[FloatArray, NDArray, FloatArray]:
    X_train_f = _as_float_matrix(X_train, "X_train")
    X_test_f = _as_float_matrix(X_test, "X_test")
    y_train_a = np.asarray(y_train)
    if X_train_f.shape[0] != y_train_a.shape[0]:
        raise ValueError("X_train e y_train hanno numerosità diverse.")
    if X_train_f.shape[1] != X_test_f.shape[1]:
        raise ValueError("Train e test devono avere lo stesso numero di feature.")
    if not isinstance(copies, (int, np.integer)) or int(copies) < 1:
        raise ValueError("Il numero di copie c deve essere un intero >= 1.")
    train_norms = np.linalg.norm(X_train_f, axis=1)
    test_norms = np.linalg.norm(X_test_f, axis=1)
    if not np.allclose(train_norms, 1.0, atol=1e-10, rtol=1e-10):
        raise ValueError("I vettori di training devono avere norma L2 unitaria.")
    if not np.allclose(test_norms, 1.0, atol=1e-10, rtol=1e-10):
        raise ValueError("I vettori di test devono avere norma L2 unitaria.")
    return X_train_f, y_train_a, X_test_f


def _label_indices(y: NDArray, classes: NDArray) -> NDArray[np.int64]:
    lookup = {label: index for index, label in enumerate(classes.tolist())}
    try:
        return np.asarray([lookup[label] for label in y.tolist()], dtype=np.int64)
    except KeyError as exc:
        raise ValueError(f"Classe non riconosciuta: {exc.args[0]!r}") from exc


def sample_weights(
    y: NDArray,
    classes: NDArray,
    prior_mode: PriorMode,
) -> tuple[FloatArray, NDArray[np.int64]]:
    """Return alpha_i = p(y_i) / n_(y_i), as required by the PGM sigma."""

    y_idx = _label_indices(np.asarray(y), np.asarray(classes))
    counts = np.bincount(y_idx, minlength=len(classes)).astype(np.float64)
    if np.any(counts == 0):
        raise ValueError("Ogni classe deve avere almeno un campione nel training set.")
    if prior_mode == "uniform":
        priors = np.full(len(classes), 1.0 / len(classes), dtype=np.float64)
    elif prior_mode == "empirical":
        priors = counts / counts.sum()
    else:
        raise ValueError(f"Modalita dei prior non supportata: {prior_mode!r}")
    return priors[y_idx] / counts[y_idx], y_idx


def tensor_feature_map(X: NDArray, copies: int) -> FloatArray:
    """Explicit row-wise c-fold Kronecker powers."""

    X_f = _as_float_matrix(X, "X")
    if copies < 1:
        raise ValueError("copies deve essere >= 1.")
    mapped = X_f.copy()
    for _ in range(1, copies):
        mapped = np.einsum("ni,nj->nij", mapped, X_f, optimize=True).reshape(
            X_f.shape[0], -1
        )
    return np.ascontiguousarray(mapped)


@lru_cache(maxsize=64)
def occupation_basis(dimension: int, copies: int) -> tuple[NDArray[np.int64], FloatArray]:
    """Occupation sequences and sqrt-multinomial coefficients for Sym^c(R^d)."""

    if dimension < 1 or copies < 1:
        raise ValueError("dimension e copies devono essere >= 1.")
    rows: list[NDArray[np.int64]] = []
    for combination in combinations_with_replacement(range(dimension), copies):
        rows.append(np.bincount(combination, minlength=dimension).astype(np.int64))
    occupations = np.stack(rows, axis=0)
    log_coefficients = np.asarray(
        [
            0.5
            * (
                lgamma(copies + 1)
                - sum(lgamma(int(exponent) + 1) for exponent in occupation)
            )
            for occupation in occupations
        ],
        dtype=np.float64,
    )
    coefficients = np.exp(log_coefficients)
    occupations.setflags(write=False)
    coefficients.setflags(write=False)
    return occupations, coefficients


def symmetric_feature_map(X: NDArray, copies: int) -> FloatArray:
    """Eq. (24) of the paper, evaluated without constructing x^(tensor c)."""

    X_f = _as_float_matrix(X, "X")
    occupations, coefficients = occupation_basis(X_f.shape[1], copies)
    mapped = np.ones((X_f.shape[0], occupations.shape[0]), dtype=np.float64)
    for feature_index in range(X_f.shape[1]):
        exponents = occupations[:, feature_index]
        if np.any(exponents):
            mapped *= np.power(X_f[:, feature_index, None], exponents[None, :])
    mapped *= coefficients[None, :]
    return np.ascontiguousarray(mapped)


def stable_predictions(
    scores: FloatArray,
    classes: NDArray,
    relative_tie_tolerance: float = 1e-10,
    absolute_tie_tolerance: float = 1e-12,
) -> NDArray:
    """Argmax with a common deterministic rule for numerically tied scores."""

    maxima = np.max(scores, axis=1, keepdims=True)
    scales = np.maximum(
        np.max(np.abs(scores), axis=1, keepdims=True), np.finfo(np.float64).tiny
    )
    tolerance = absolute_tie_tolerance + relative_tie_tolerance * scales
    tied_with_maximum = scores >= maxima - tolerance
    first = np.argmax(tied_with_maximum, axis=1)
    return np.asarray(classes)[first]


QUNICA_ENCODINGS = ("amplit", "stereo")
# Absolute threshold on the spectrum of sigma (Tr sigma = 1), as in the revised
# paper: a margin above the rounding error of a double-precision eigensolver.
DEFAULT_TOLERANCE = 1e-10
KPGM_SOLVERS = ("dense", "features", "auto")

# The qunica estimators keep the number of classes and the encoded dimension in
# module-level globals between ``fit`` and ``predict_proba``. Streamlit serves
# every session from threads of the same process, so a fit and its prediction
# must run without another estimator being fitted in between.
_QUNICA_LOCK = RLock()


def _qunica_class_weight(prior_mode: PriorMode) -> str | None:
    """Map the app prior names onto the ``class_weight`` of qunica."""

    if prior_mode == "empirical":
        return None
    if prior_mode == "uniform":
        return "balanced"
    raise ValueError(f"Modalita dei prior non supportata: {prior_mode!r}")


def _validated_tolerance(tolerance: float) -> float:
    value = float(tolerance)
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError("La tolleranza spettrale deve essere positiva e finita.")
    return value


def encode_features(
    X: NDArray,
    encoding: str,
    rescaling_factor: float | None = None,
) -> FloatArray:
    """Encode classical rows into unit vectors with the qunica encoding.

    ``encoding`` is ``"amplit"`` (append a unit component, then L2-normalize) or
    ``"stereo"`` (inverse stereographic projection). ``rescaling_factor`` is the
    ``rescale`` parameter of qunica, applied before the encoding.
    """

    from qunica.classifiers.KPGMC_Low_Rank import KPGM

    if encoding not in QUNICA_ENCODINGS:
        raise ValueError(f"Encoding non riconosciuto: {encoding!r}")
    X_f = _as_float_matrix(X, "X")
    rescale = 1.0 if rescaling_factor is None else float(rescaling_factor)
    if not np.isfinite(rescale) or rescale <= 0.0:
        raise ValueError("Il fattore di rescaling deve essere positivo e finito.")
    encoder = KPGM(encoding=encoding, rescale=rescale, dtype=torch.float64)
    encoded = encoder.X_prime_func(X_f, X_f.shape[0])
    return np.ascontiguousarray(encoded.cpu().numpy(), dtype=np.float64)


def _tensor_bytes(*tensors) -> int:
    total = 0
    for tensor in tensors:
        if tensor is None:
            continue
        if isinstance(tensor, torch.Tensor):
            total += int(tensor.element_size() * tensor.nelement())
        else:
            total += int(np.asarray(tensor).nbytes)
    return total


def _run_qunica(
    method: str,
    X_train: FloatArray,
    y_train: NDArray,
    X_test: FloatArray,
    classes: NDArray,
    copies: int,
    prior_mode: PriorMode,
    tolerance: float,
    solver: str = "auto",
) -> MethodResult:
    """Fit and evaluate one qunica estimator on already encoded unit vectors.

    The rows are encoded upstream with :func:`encode_features`, i.e. with the
    qunica encoding itself, so the estimators receive ``encoding=None`` and
    ``rescale=1`` and do not encode a second time.
    """

    from qunica.classifiers.KPGMC_Low_Rank import KPGM
    from qunica.classifiers.PGMHQC_gpu_cpu_dtype import (
        PGMHQC_gpu_cpu_dtype as CPGM,
    )
    from qunica.classifiers.PGMHQC_gpu_cpu_dtype_Reduced_Low_Rank import (
        PGMHQC_gpu_cpu_dtype as RcPGM,
    )

    tol = _validated_tolerance(tolerance)
    class_weight = _qunica_class_weight(prior_mode)
    train_classes = np.unique(y_train)
    if len(train_classes) != len(classes) or not np.all(train_classes == classes):
        raise ValueError("Ogni classe deve avere almeno un campione nel training set.")
    common = {
        "n_copies": int(copies),
        "encoding": None,
        "rescale": 1.0,
        "tol": tol,
        "class_weight": class_weight,
        "dtype": torch.float64,
        "device": "cpu",
    }
    dimension = int(X_train.shape[1])
    if method == "c-PGM":
        estimator = CPGM(**common)
        representation_dimension = dimension ** int(copies)
    elif method == "r-PGM":
        estimator = RcPGM(**common)
        representation_dimension = comb(dimension + int(copies) - 1, int(copies))
    elif method == "k-PGM":
        if solver not in KPGM_SOLVERS:
            raise ValueError(f"Solver k-PGM non riconosciuto: {solver!r}")
        estimator = KPGM(**common, solver=solver)
        representation_dimension = int(X_train.shape[0])
    else:
        raise ValueError(f"Metodo PGM non riconosciuto: {method!r}")

    with _QUNICA_LOCK:
        train_start = perf_counter()
        estimator.fit(X_train, np.asarray(y_train))
        train_seconds = perf_counter() - train_start

        prediction_start = perf_counter()
        scores = np.real(np.asarray(estimator.predict_proba(X_test))).astype(
            np.float64
        )
        predictions = np.asarray(estimator.classes_)[np.argmax(scores, axis=1)]
        predict_seconds = perf_counter() - prediction_start

    execution_mode = "esplicita indipendente"
    if method == "k-PGM":
        if estimator.solver_ == "features":
            execution_mode = "kernel con feature esplicite indipendente"
            representation_dimension = min(
                int(X_train.shape[0]),
                comb(dimension + int(copies) - 1, int(copies)),
            )
        else:
            execution_mode = "kernel diretto indipendente"
        eigenvalues = estimator.lam.detach().cpu().numpy()
        rank = int(estimator.E.shape[1])
        state_bytes = _tensor_bytes(
            estimator.X_prime_train,
            estimator.E,
            estimator.lam_inv_sqrt,
            estimator.sample_weight_,
            estimator.y_train,
        )
    else:
        eigenvalues = estimator.sigma_eigvals_.numpy()
        rank = int(estimator.rank_sigma_)
        state_bytes = _tensor_bytes(estimator.pgms_)

    return MethodResult(
        method=method,
        predictions=predictions,
        scores=scores,
        rank=rank,
        representation_dimension=int(representation_dimension),
        train_seconds=float(train_seconds),
        predict_seconds=float(predict_seconds),
        spectral_threshold=tol,
        minimum_eigenvalue=float(np.min(eigenvalues)),
        model_state_bytes=state_bytes,
        maximum_feature_norm_error=0.0,
        execution_mode=execution_mode,
    )


def _run_named(
    method: str,
    X_train: NDArray,
    y_train: NDArray,
    X_test: NDArray,
    *,
    copies: int,
    classes: NDArray | None,
    prior_mode: PriorMode,
    tolerance: float,
    solver: str = "auto",
) -> MethodResult:
    X_train_f, y_train_a, X_test_f = _validate_inputs(
        X_train, y_train, X_test, copies
    )
    classes_a = np.unique(y_train_a) if classes is None else np.asarray(classes)
    return _run_qunica(
        method,
        X_train_f,
        y_train_a,
        X_test_f,
        classes_a,
        int(copies),
        prior_mode,
        tolerance,
        solver,
    )


def run_c_pgm(
    X_train: NDArray,
    y_train: NDArray,
    X_test: NDArray,
    *,
    copies: int,
    classes: NDArray | None = None,
    prior_mode: PriorMode = "empirical",
    tolerance: float = DEFAULT_TOLERANCE,
) -> MethodResult:
    """c-PGM: ``qunica.CPGM`` on the explicit tensor power."""

    return _run_named(
        "c-PGM",
        X_train,
        y_train,
        X_test,
        copies=copies,
        classes=classes,
        prior_mode=prior_mode,
        tolerance=tolerance,
    )


def run_r_pgm(
    X_train: NDArray,
    y_train: NDArray,
    X_test: NDArray,
    *,
    copies: int,
    classes: NDArray | None = None,
    prior_mode: PriorMode = "empirical",
    tolerance: float = DEFAULT_TOLERANCE,
) -> MethodResult:
    """r-PGM (Rc-PGM): ``qunica.RcPGM`` in the symmetric subspace."""

    return _run_named(
        "r-PGM",
        X_train,
        y_train,
        X_test,
        copies=copies,
        classes=classes,
        prior_mode=prior_mode,
        tolerance=tolerance,
    )


def run_k_pgm(
    X_train: NDArray,
    y_train: NDArray,
    X_test: NDArray,
    *,
    copies: int,
    classes: NDArray | None = None,
    prior_mode: PriorMode = "empirical",
    tolerance: float = DEFAULT_TOLERANCE,
    solver: str = "auto",
) -> MethodResult:
    """k-PGM: ``qunica.KPGM`` with the kernel ``<x, z>**c``.

    ``solver`` is passed to qunica: ``"dense"`` diagonalizes the N x N weighted
    Gram matrix, ``"features"`` uses the thin SVD of the explicit degree-c
    features (the k-PGM with explicit features of the revised paper) and
    ``"auto"`` chooses ``"features"`` when d_sym < N. All give the same classifier.
    """

    return _run_named(
        "k-PGM",
        X_train,
        y_train,
        X_test,
        copies=copies,
        classes=classes,
        prior_mode=prior_mode,
        tolerance=tolerance,
        solver=solver,
    )


def run_all_methods(
    X_train: NDArray,
    y_train: NDArray,
    X_test: NDArray,
    *,
    copies: int,
    prior_mode: PriorMode = "empirical",
    tolerance: float = DEFAULT_TOLERANCE,
) -> dict[str, MethodResult]:
    """Run the three qunica estimators independently with common settings."""

    classes = np.unique(np.asarray(y_train))
    results = [
        runner(
            X_train,
            y_train,
            X_test,
            copies=copies,
            classes=classes,
            prior_mode=prior_mode,
            tolerance=tolerance,
        )
        for runner in (run_c_pgm, run_k_pgm, run_r_pgm)
    ]
    return {result.method: result for result in results}


def _equivalent_result_from_reference(
    reference_result: MethodResult,
    *,
    method: str,
    representation_dimension: int,
) -> MethodResult:
    """Expose an equivalent PGM representation without recomputing it.

    The scores are copied from the exact representation selected as the numerical
    backend. Consequently runtime and model-state memory are deliberately reported
    as NaN/0 instead of being attributed to work performed by another method.
    """

    return MethodResult(
        method=method,
        predictions=reference_result.predictions.copy(),
        scores=reference_result.scores.copy(),
        rank=reference_result.rank,
        representation_dimension=int(representation_dimension),
        train_seconds=float("nan"),
        predict_seconds=float("nan"),
        spectral_threshold=reference_result.spectral_threshold,
        minimum_eigenvalue=reference_result.minimum_eigenvalue,
        model_state_bytes=0,
        maximum_feature_norm_error=float("nan"),
        execution_mode=(
            f"equivalente esatta via {reference_result.method} "
            "(matrice non materializzata)"
        ),
    )


def run_all_methods_scalable(
    X_train: NDArray,
    y_train: NDArray,
    X_test: NDArray,
    *,
    copies: int,
    prior_mode: PriorMode = "empirical",
    tolerance: float = DEFAULT_TOLERANCE,
    explicit_dimension_limit: int = 512,
    memory_budget_bytes: int | None = None,
) -> dict[str, MethodResult]:
    """Run only the cheapest exact realization, chosen with the paper's proxies.

    The feature map is never reduced here. :func:`complexity.select_backend`
    compares Rc-PGM, the k-PGM with explicit features and the dense k-PGM with
    the cost proxies of the revised paper. The other named formulations expose
    copies of the same exact scores, because the three classifiers coincide.
    This avoids paying for identical eigendecompositions while preserving the
    public c/k/r comparison.
    """

    X_train_f, y_train_a, X_test_f = _validate_inputs(
        X_train, y_train, X_test, copies
    )
    if not isinstance(explicit_dimension_limit, (int, np.integer)):
        raise ValueError("explicit_dimension_limit deve essere un intero.")
    if int(explicit_dimension_limit) < 1:
        raise ValueError("explicit_dimension_limit deve essere positivo.")

    classes = np.unique(y_train_a)
    dimension = int(X_train_f.shape[1])
    tensor_dimension = dimension**int(copies)
    symmetric_dimension = comb(dimension + int(copies) - 1, int(copies))

    choice = select_backend(
        int(X_train_f.shape[0]),
        int(X_test_f.shape[0]),
        dimension,
        int(copies),
        len(classes),
        dense_dimension_limit=int(explicit_dimension_limit),
        memory_budget_bytes=memory_budget_bytes,
    )
    if choice.backend == BACKEND_REDUCED:
        reference_result = run_r_pgm(
            X_train_f,
            y_train_a,
            X_test_f,
            copies=copies,
            classes=classes,
            prior_mode=prior_mode,
            tolerance=tolerance,
        )
        r_result = reference_result
        k_result = _equivalent_result_from_reference(
            reference_result,
            method="k-PGM",
            representation_dimension=int(X_train_f.shape[0]),
        )
    else:
        reference_result = run_k_pgm(
            X_train_f,
            y_train_a,
            X_test_f,
            copies=copies,
            classes=classes,
            prior_mode=prior_mode,
            tolerance=tolerance,
            solver=str(choice.solver),
        )
        k_result = reference_result
        r_result = _equivalent_result_from_reference(
            reference_result,
            method="r-PGM",
            representation_dimension=symmetric_dimension,
        )

    c_result = _equivalent_result_from_reference(
        reference_result,
        method="c-PGM",
        representation_dimension=tensor_dimension,
    )

    return {
        "c-PGM": c_result,
        "k-PGM": k_result,
        "r-PGM": r_result,
    }
