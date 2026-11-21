"""Picklable fit jobs and bounded worker-local data access."""

import math
from dataclasses import dataclass

import torch

from binaria._core import Core, empirical_intercept
from binaria._optim import GradientPath, OptimizerName, StoppingRule
from binaria._optim import fit as _fit_core
from binaria._selection_scoring import _Criterion, aic, bic, make_block_mask, param_count
from binaria.executors import current_device


@dataclass(frozen=True)
class _FitJob:
    """
    Everything one fit needs, in a form that survives pickling.

    ``data`` is deliberately loose. In-process it is the tensor itself,
    which costs nothing to pass. Across processes it is a *path*: the
    matrix is written once and each worker loads and caches it, instead of
    being pickled and shipped with all several hundred jobs.

    The estimator is not carried. Its relevant settings are copied in as
    plain fields, so a worker never has to reconstruct a
    ``SiGMoiDSelector`` and the job stays cheap to serialise.
    """

    data: object
    criterion: _Criterion
    n_components: int
    alpha: float
    repeat: int
    init_seed: int
    partition_seed: int | None
    device: torch.device | None
    dtype: torch.dtype
    max_iter: int
    tol: float
    patience: int
    stopping_rule: StoppingRule
    learning_rate: float
    optimizer: OptimizerName
    gradient: GradientPath
    fit_intercept: bool = False


# Keep only the current (path, device, dtype) in each worker. A persistent
# pool may serve many sweeps whose temporary paths are all different.
_DATA_CACHE: dict[tuple[str, str, str], torch.Tensor] = {}


def _resolve_data(
    handle: object, *, dtype: torch.dtype, device: torch.device | None
) -> torch.Tensor:
    if isinstance(handle, torch.Tensor):
        return handle if device is None else handle.to(device)
    key = (str(handle), str(device), str(dtype))
    if key not in _DATA_CACHE:
        _DATA_CACHE.clear()
        # weights_only=True: this file was written by this package moments
        # ago, but the flag costs nothing and keeps the habit right.
        loaded = torch.load(str(handle), weights_only=True)
        _DATA_CACHE[key] = loaded.to(dtype=dtype, device=device)
    return _DATA_CACHE[key]


@dataclass(frozen=True)
class _FitResult:
    """Typed worker output; checkpoints and public tables remain plain records."""

    n_components: int
    alpha: float
    criterion: str
    repeat: int
    init_seed: int
    partition_seed: int | None
    score: float
    greater_is_better: bool
    log_likelihood: float
    n_params: int | None
    converged: bool
    n_iter: int
    fit_time: float


def _execute_fit_job(job: _FitJob) -> _FitResult:
    """
    Run one fit and return its ``cv_results_`` row.

    Module-level and self-contained because it has to survive being
    pickled and sent to a worker process: a bound method would drag the
    whole estimator across, and a closure could not be pickled at all.
    Everything the fit needs travels in the job.

    The device is *asked for* rather than dictated. In a worker,
    ``current_device()`` returns the card that worker pinned; in-process
    it returns ``None`` and the selector's own ``device`` applies. That
    keeps one code path for both, so the serial and parallel executors
    cannot drift apart -- which is what makes their equivalence testable
    rather than merely hoped for.
    """
    pinned = current_device()
    device = torch.device(pinned) if pinned is not None else job.device
    data = _resolve_data(job.data, dtype=job.dtype, device=device)
    fit_device = data.device
    criterion = job.criterion
    n_components, alpha = job.n_components, job.alpha

    n_samples, n_features = data.shape
    train_mask: torch.Tensor | None = None
    test_mask: torch.Tensor | None = None
    if criterion.requires_masking:
        if job.partition_seed is None:
            raise ValueError("Held-out scoring requires a partition seed")
        train_mask, test_mask = make_block_mask(
            n_samples,
            n_features,
            seed=job.partition_seed,
            dtype=job.dtype,
            device=fit_device,
        )

    generator = torch.Generator(device=fit_device).manual_seed(job.init_seed)
    intercept = empirical_intercept(data, mask=train_mask) if job.fit_intercept else None
    core = Core(
        n_samples=n_samples,
        n_features=n_features,
        n_components=n_components,
        dtype=job.dtype,
        device=fit_device,
        generator=generator,
        fit_intercept=job.fit_intercept,
        intercept=intercept,
    )

    try:
        result = _fit_core(
            core,
            data,
            mask=train_mask,
            max_iter=job.max_iter,
            tol=job.tol,
            patience=job.patience,
            stopping_rule=job.stopping_rule,
            lr=job.learning_rate,
            optimizer=job.optimizer,
            gradient=job.gradient,
            alpha=alpha,
        )

        with torch.no_grad():
            if criterion.requires_masking:
                # Fit LL is on the training mask; the score is mean
                # log-likelihood per held-out entry.
                log_likelihood = core.log_likelihood(data, mask=train_mask).item()
                score = core.log_likelihood(data, mask=test_mask).item() / (
                    (n_samples // 2) * (n_features // 2)
                )
                n_params: int | None = None
            else:
                log_likelihood = core.log_likelihood(data).item()
                n_params = param_count(
                    n_samples, n_components, n_features, fit_intercept=job.fit_intercept
                )
                score = (
                    aic(log_likelihood, n_params)
                    if criterion.name == "aic"
                    else bic(log_likelihood, n_params, n_samples)
                )
        if not math.isfinite(score) or not math.isfinite(log_likelihood):
            raise FloatingPointError("Nonfinite selection score or training likelihood")
    except FloatingPointError as exc:
        raise FloatingPointError(
            f"Fit failed for k={job.n_components}, alpha={job.alpha}, repeat={job.repeat}, "
            f"init_seed={job.init_seed}, partition_seed={job.partition_seed}: {exc}"
        ) from exc

    return _FitResult(
        n_components=n_components,
        alpha=alpha,
        criterion=criterion.name,
        repeat=job.repeat,
        init_seed=job.init_seed,
        partition_seed=job.partition_seed,
        score=score,
        greater_is_better=criterion.greater_is_better,
        log_likelihood=log_likelihood,
        n_params=n_params,
        converged=result.converged,
        n_iter=result.n_iter,
        fit_time=result.fit_time,
    )
