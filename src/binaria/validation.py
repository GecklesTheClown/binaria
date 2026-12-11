"""Coerce binary inputs, validate hyperparameters, and format public outputs."""

import math
from dataclasses import dataclass
from numbers import Integral, Real
from typing import Literal

import numpy as np
import torch

from binaria._optim import GradientPath, OptimizerName, StoppingRule


@dataclass(frozen=True)
class ValidatedFitHyperparameters:
    """Normalized Python-native hyperparameters shared by estimator and selector fits."""

    max_iter: int
    tol: float
    patience: int
    stopping_rule: StoppingRule
    learning_rate: float
    optimizer: OptimizerName
    gradient: GradientPath
    fit_intercept: bool
    dtype: torch.dtype
    random_state: int | None


def validate_positive_int(value: object, name: str) -> int:
    """Validate a positive integer scalar and return a plain Python ``int``."""
    if not isinstance(value, Integral) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be a positive int, got {value!r}")
    return int(value)


def validate_nonnegative_real(value: object, name: str) -> float:
    """Validate a finite non-negative real scalar and return a plain Python ``float``."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite non-negative number, got {value!r}")
    result = float(value)
    if not math.isfinite(result) or result < 0.0:
        raise ValueError(f"{name} must be a finite non-negative number, got {value!r}")
    return result


def validate_positive_real(value: object, name: str) -> float:
    """Validate a finite positive real scalar and return a plain Python ``float``."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite positive number, got {value!r}")
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be a finite positive number, got {value!r}")
    return result


def validate_fit_hyperparameters(
    *,
    max_iter: object,
    tol: object,
    patience: object,
    stopping_rule: object,
    learning_rate: object,
    optimizer: object,
    gradient: object,
    fit_intercept: object,
    dtype: object,
    random_state: object,
) -> ValidatedFitHyperparameters:
    """Validate and normalize fit hyperparameters shared by estimators and selectors."""
    norm_max_iter = validate_positive_int(max_iter, "max_iter")
    norm_tol = validate_nonnegative_real(tol, "tol")
    norm_patience = validate_positive_int(patience, "patience")
    if optimizer not in ("adam", "sgd", "squarem"):
        raise ValueError(f"Unknown optimizer {optimizer!r}; expected 'adam', 'sgd', or 'squarem'")
    if stopping_rule not in ("objective", "energy_gradient"):
        raise ValueError(
            f"stopping_rule must be 'objective' or 'energy_gradient', got {stopping_rule!r}"
        )
    if optimizer == "squarem" and stopping_rule == "energy_gradient":
        raise ValueError("SQUAREM optimizer requires objective stopping")
    norm_lr = validate_positive_real(learning_rate, "learning_rate")
    if gradient not in ("analytic", "autograd"):
        raise ValueError(f"gradient must be 'analytic' or 'autograd', got {gradient!r}")
    if not isinstance(fit_intercept, bool):
        raise ValueError(f"fit_intercept must be a bool, got {fit_intercept!r}")
    if dtype not in (torch.float32, torch.float64):
        raise ValueError(f"dtype must be torch.float32 or torch.float64, got {dtype!r}")
    norm_seed: int | None
    if random_state is None:
        norm_seed = None
    elif (
        not isinstance(random_state, Integral) or isinstance(random_state, bool) or random_state < 0
    ):
        raise ValueError(f"random_state must be a non-negative int or None, got {random_state!r}")
    else:
        norm_seed = int(random_state)
    return ValidatedFitHyperparameters(
        max_iter=norm_max_iter,
        tol=norm_tol,
        patience=norm_patience,
        stopping_rule=stopping_rule,
        learning_rate=norm_lr,
        optimizer=optimizer,
        gradient=gradient,
        fit_intercept=fit_intercept,
        dtype=dtype,
        random_state=norm_seed,
    )


def _tensor_from_numpy(arr: np.ndarray) -> torch.Tensor:
    if not arr.flags.writeable or any(stride < 0 for stride in arr.strides):
        arr = arr.copy()
    return torch.from_numpy(arr)


def _is_pandas_dataframe(x: object) -> bool:
    # Lazy import: pandas stays optional. If it's not installed, nothing the
    # caller passed could be a DataFrame anyway, so returning False is
    # correct, not a fallback.
    try:
        import pandas as pd
    except ImportError:
        return False
    return isinstance(x, pd.DataFrame)


def _is_scipy_sparse(x: object) -> bool:
    try:
        import scipy.sparse as sp
    except ImportError:
        return False
    return bool(sp.issparse(x))


def validate_binary_matrix(
    x: object,
    *,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Validate a binary sample matrix and move it to the requested dtype/device."""
    # Coercion order: torch tensors pass through as-is; pandas and
    # scipy.sparse get their own branch (checked before the numpy fallback,
    # since np.asarray on a sparse matrix silently produces a 0-d object
    # array instead of raising); everything else goes through np.asarray,
    # which also accepts plain nested lists.
    if isinstance(x, torch.Tensor):
        tensor = x
    elif _is_pandas_dataframe(x):
        tensor = _tensor_from_numpy(x.to_numpy())  # type: ignore[attr-defined]
    elif _is_scipy_sparse(x):
        # Accepted and densified: the model is dense in beta@energy
        # regardless, so exploiting sparsity is a research project, not a
        # v1 feature.
        tensor = _tensor_from_numpy(x.toarray())  # type: ignore[attr-defined]
    else:
        tensor = _tensor_from_numpy(np.asarray(x))

    if tensor.ndim != 2:
        raise ValueError(
            f"Expected a 2D (samples, features) matrix, got shape {tuple(tensor.shape)}"
        )

    # Matches sklearn's own check_array wording exactly (confirmed via
    # check_estimator's expected pattern for this message), not an
    # independently-invented phrasing -- picks whichever dimension is 0 for
    # the message, matching how sklearn itself would report it.
    if tensor.shape[0] == 0:
        raise ValueError(
            f"Found array with {tensor.shape[0]} sample(s) (shape={tuple(tensor.shape)}) "
            "while a minimum of 1 is required."
        )
    if tensor.shape[1] == 0:
        raise ValueError(
            f"Found array with {tensor.shape[1]} feature(s) (shape={tuple(tensor.shape)}) "
            "while a minimum of 1 is required."
        )

    if tensor.is_complex():
        raise ValueError("Complex data not supported; X must be a binary (0/1) matrix.")

    # The normal path is a linear predicate, not a sort of the full matrix.
    # Check before narrowing dtype so near-binary values cannot round to 0/1.
    if not bool(((tensor == 0) | (tensor == 1)).all()):
        if bool(torch.isnan(tensor).any()):
            raise ValueError("Input contains NaN.")
        if bool(torch.isinf(tensor).any()):
            raise ValueError("Input contains infinity.")
        if bool((tensor < 0).any()):
            raise ValueError(
                "Negative values in data are not allowed. X must be a binary (0/1) matrix."
            )
        unique_values = torch.unique(tensor)
        raise ValueError(
            f"Expected a binary (0/1) matrix, got values outside {{0, 1}}: {unique_values.tolist()}"
        )

    tensor = tensor.to(dtype=dtype)

    if device is not None:
        tensor = tensor.to(device=device)

    return tensor


def to_output(
    tensor: torch.Tensor, *, output: Literal["numpy", "torch"] = "numpy"
) -> np.ndarray | torch.Tensor:
    """Return a detached tensor or NumPy array for the public API."""
    # output="numpy" forces .cpu() -- mandatory, numpy can't represent GPU
    # memory. output="torch" leaves the tensor on whatever device it's
    # already on: a CUDA tensor only exists here at all if the caller
    # explicitly set device="cuda" further up, so it was asked for, not
    # returned unasked.
    if output == "numpy":
        return tensor.detach().cpu().numpy()
    if output == "torch":
        return tensor.detach()
    raise ValueError(f"Unknown output format: {output!r}")
