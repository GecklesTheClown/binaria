"""Save and load fitted SiGMoiD estimators."""

import importlib.metadata
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from binaria._core import Core
from binaria._io import atomic_write
from binaria.callbacks import History
from binaria.estimator import SiGMoiD
from binaria.validation import to_output


def _plain_value(value: object) -> object:
    return value.item() if isinstance(value, np.generic) else value


def save(estimator: SiGMoiD, path: str | Path) -> None:
    """
    Save a fitted SiGMoiD estimator to disk.

    Round-trips bit-identically via `load`: the exact `beta`/`energy`
    tensors are saved, not re-derived, so there's no reconstruction
    precision to lose.

    Parameters
    ----------
    estimator : SiGMoiD
        A fitted estimator (i.e. `fit` has been called).
    path : str or Path
        Destination file.
    """
    estimator._check_is_fitted()

    params = {key: _plain_value(value) for key, value in estimator.get_params().items()}
    # Callbacks are fit-time hooks (and may be unpicklable local classes or
    # file-backed loggers); fitted history_ is already serialized below.
    params["callbacks"] = None

    state = {
        "metadata": {
            "package_version": importlib.metadata.version("binaria"),
            "dtype": str(estimator._core.beta.dtype),
            "n_components": int(estimator.n_components),
            "random_state": (
                int(estimator.random_state) if estimator.random_state is not None else None
            ),
        },
        "params": params,
        "model_state_dict": estimator._core.state_dict(),
        "n_iter_": estimator.n_iter_,
        "fit_time_": estimator.fit_time_,
        "converged_": estimator.converged_,
        "log_likelihood_": estimator.log_likelihood_,
        "history_": asdict(estimator.history_),
    }

    with atomic_write(Path(path)) as tmp_path:
        torch.save(state, tmp_path)


def load(path: str | Path, *, map_location: str | torch.device | None = "cpu") -> SiGMoiD:
    """
    Load a SiGMoiD estimator previously saved with `save`.

    Parameters
    ----------
    path : str or Path
    map_location : str, torch.device, or None, default="cpu"
        Device for restored tensors. The CPU default makes models saved on
        CUDA portable to machines without a GPU. Pass ``None`` to preserve
        the saved tensor devices.

    Returns
    -------
    estimator : SiGMoiD
        A fitted estimator, equivalent to the one that was saved.
    """
    state = torch.load(path, weights_only=True, map_location=map_location)

    params = dict(state["params"])
    # Before patience existed, one qualifying relative change stopped a fit.
    # Preserve that behaviour when an old save is re-fit or used by score().
    params.setdefault("patience", 1)
    params.setdefault("stopping_rule", "objective")
    params.setdefault("fit_intercept", False)
    params.setdefault("optimizer", "adam")
    estimator = SiGMoiD(**params)

    beta = state["model_state_dict"]["beta"]
    energy = state["model_state_dict"]["energy"]
    intercept = state["model_state_dict"].get("intercept")
    core = Core(
        n_samples=beta.shape[0],
        n_features=energy.shape[1],
        n_components=beta.shape[1],
        dtype=beta.dtype,
        beta=beta.clone(),
        energy=energy.clone(),
        fit_intercept=intercept is not None,
        intercept=intercept.clone() if intercept is not None else None,
    )

    estimator._core = core
    estimator.n_features_in_ = energy.shape[1]
    estimator.components_ = to_output(core.energy, output="numpy")
    estimator.embedding_ = to_output(core.beta, output="numpy")
    estimator.intercept_ = (
        to_output(core.intercept, output="numpy") if core.intercept is not None else None
    )
    estimator.n_iter_ = state["n_iter_"]
    estimator.fit_time_ = state["fit_time_"]
    estimator.converged_ = state["converged_"]
    estimator.log_likelihood_ = state["log_likelihood_"]
    estimator.history_ = History(**state.get("history_", {}))
    return estimator
