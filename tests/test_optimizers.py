import warnings
from itertools import pairwise

import pytest
import torch

from binaria._core import Core
from binaria._optim import _ConvergenceMonitor, fit
from binaria.estimator import SiGMoiD
from binaria.selection import SiGMoiDSelector


def _binary(n_samples: int = 12, n_features: int = 8) -> torch.Tensor:
    torch.manual_seed(0)
    return torch.randint(0, 2, (n_samples, n_features), dtype=torch.float64)


def test_sgd_is_exactly_one_plain_gradient_ascent_step() -> None:
    data = _binary()
    torch.manual_seed(1)
    core = Core(n_samples=12, n_features=8, n_components=3)
    old_beta = core.beta.detach().clone()
    old_energy = core.energy.detach().clone()
    grad_beta, grad_energy = core.analytic_gradients(data)
    lr = 1e-4

    fit(core, data, optimizer="sgd", lr=lr, max_iter=1, tol=0.0)

    assert torch.equal(core.beta, old_beta + lr * grad_beta)
    assert torch.equal(core.energy, old_energy + lr * grad_energy)


def test_patience_requires_consecutive_small_objective_changes() -> None:
    core = Core(4, 3, 2)
    data = torch.zeros((4, 3), dtype=torch.float64)

    result = fit(core, data, optimizer="adam", alpha=0.1, lr=0.0, max_iter=10, tol=1e-6, patience=3)

    # Iteration 1 establishes the baseline, then three unchanged objectives
    # satisfy the tolerance on iterations 2, 3, and 4.
    assert result.converged is True
    assert result.n_iter == 4


def test_patience_one_reproduces_the_previous_one_hit_rule() -> None:
    core = Core(4, 3, 2)
    data = torch.zeros((4, 3), dtype=torch.float64)

    result = fit(core, data, optimizer="adam", alpha=0.1, lr=0.0, max_iter=10, tol=1e-6, patience=1)

    assert result.converged is True
    assert result.n_iter == 2


def test_nonqualifying_change_resets_the_patience_streak() -> None:
    monitor = _ConvergenceMonitor(tol=0.01, patience=2)

    assert monitor.update(100.0) is False
    assert monitor.update(99.5) is False
    assert monitor.update(90.0) is False
    assert monitor.update(89.5) is False
    assert monitor.update(89.0) is True


@pytest.mark.parametrize("gradient", ["analytic", "autograd"])
@pytest.mark.parametrize("alpha", [0.0, 0.2])
def test_energy_gradient_rule_uses_the_objective_gradient(gradient: str, alpha: float) -> None:
    data = _binary(4, 3)
    torch.manual_seed(1)
    core = Core(4, 3, 2)
    _, grad_energy = core.analytic_gradients(data)
    objective_grad_energy = grad_energy - 2.0 * alpha * core.energy.detach()
    statistic = objective_grad_energy.norm().item() / core.energy.norm().item()

    result = fit(
        core,
        data,
        optimizer="adam",
        alpha=alpha,
        gradient=gradient,  # type: ignore[arg-type]
        lr=0.0,
        max_iter=1,
        tol=statistic * 1.01,
        patience=1,
        stopping_rule="energy_gradient",
    )

    assert result.converged is True
    assert result.n_iter == 1


def test_energy_gradient_rule_respects_patience() -> None:
    result = fit(
        Core(4, 3, 2),
        _binary(4, 3),
        optimizer="adam",
        alpha=0.0,
        lr=0.0,
        max_iter=5,
        tol=1e9,
        patience=3,
        stopping_rule="energy_gradient",
    )

    assert result.converged is True
    assert result.n_iter == 3


@pytest.mark.parametrize("alpha", [0.0, 0.2])
def test_sgd_analytic_and_autograd_paths_are_bit_identical(alpha: float) -> None:
    data = _binary()
    fitted = []
    for gradient in ("analytic", "autograd"):
        torch.manual_seed(1)
        core = Core(n_samples=12, n_features=8, n_components=3)
        fit(
            core,
            data,
            optimizer="sgd",
            gradient=gradient,  # type: ignore[arg-type]
            alpha=alpha,
            lr=1e-4,
            max_iter=20,
            tol=0.0,
        )
        fitted.append((core.beta.detach().clone(), core.energy.detach().clone()))

    assert torch.equal(fitted[0][0], fitted[1][0])
    assert torch.equal(fitted[0][1], fitted[1][1])


def test_default_optimizer_remains_bit_identical_to_explicit_squarem() -> None:
    assert SiGMoiD(n_components=2).optimizer == "squarem"
    assert SiGMoiD(n_components=2).fit_intercept is True
    assert SiGMoiDSelector([2]).optimizer == "squarem"
    assert SiGMoiDSelector([2]).fit_intercept is True
    assert SiGMoiDSelector([2]).patience == 100
    assert SiGMoiD(n_components=2).stopping_rule == "objective"
    assert SiGMoiDSelector([2]).stopping_rule == "objective"
    data = _binary()
    fitted = []
    for kwargs in ({}, {"optimizer": "squarem"}):
        torch.manual_seed(1)
        core = Core(n_samples=12, n_features=8, n_components=3, fit_intercept=True)
        fit(core, data, max_iter=20, tol=0.0, **kwargs)  # type: ignore[arg-type]
        assert core.intercept is not None
        fitted.append(
            (
                core.beta.detach().clone(),
                core.energy.detach().clone(),
                core.intercept.detach().clone(),
            )
        )

    assert torch.equal(fitted[0][0], fitted[1][0])
    assert torch.equal(fitted[0][1], fitted[1][1])
    assert torch.equal(fitted[0][2], fitted[1][2])


def test_unknown_optimizer_is_rejected_during_fit_not_construction() -> None:
    model = SiGMoiD(n_components=2, optimizer="rmsprop")  # type: ignore[arg-type]
    assert model.optimizer == "rmsprop"
    with pytest.raises(ValueError, match="optimizer"):
        model.fit(_binary())


def test_sgd_optimizer_applies_to_transform_and_score(monkeypatch: pytest.MonkeyPatch) -> None:
    import binaria._optim as optim

    names: list[str] = []
    original = optim.make_optimizer

    def recording(parameters, *, name, lr):  # type: ignore[no-untyped-def]
        names.append(name)
        return original(parameters, name=name, lr=lr)

    monkeypatch.setattr(optim, "make_optimizer", recording)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        model = SiGMoiD(
            n_components=2,
            optimizer="sgd",
            learning_rate=1e-4,
            max_iter=2,
            random_state=0,
        ).fit(_binary())
        model.transform(_binary(4, 8))
        model.score(_binary(4, 8))

    assert names == ["sgd", "sgd", "sgd"]


def test_selector_runs_its_fits_with_sgd() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        selector = SiGMoiDSelector(
            [2],
            alpha_range=(0.3,),
            n_repeats=2,
            max_iter=2,
            optimizer="sgd",
            learning_rate=1e-4,
            random_state=0,
        ).fit(_binary())

    assert selector.optimizer == "sgd"
    assert selector.cv_results_["score"].shape == (2,)


def test_selector_propagates_the_energy_gradient_stopping_rule() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        selector = SiGMoiDSelector(
            [2],
            alpha_range=(0.0,),
            n_repeats=2,
            max_iter=2,
            tol=1e9,
            patience=1,
            optimizer="adam",
            stopping_rule="energy_gradient",
            random_state=0,
        ).fit(_binary())

    assert bool(selector.cv_results_["converged"].all())


@pytest.mark.parametrize("gradient", ["analytic", "autograd"])
def test_divergence_raises_instead_of_returning_an_unconverged_nan_model(gradient) -> None:
    with pytest.raises(FloatingPointError, match=r"Nonfinite objective.*iteration"):
        SiGMoiD(
            2,
            max_iter=100,
            optimizer="sgd",
            learning_rate=10,
            dtype=torch.float32,
            gradient=gradient,
            random_state=0,
        ).fit(_binary(40, 24))


def test_divergent_inference_raises() -> None:
    model = SiGMoiD(2, max_iter=3, random_state=0).fit(_binary())
    model.set_params(optimizer="sgd", learning_rate=1e100, max_iter=20)
    with pytest.raises(FloatingPointError, match="Nonfinite objective"):
        model.transform(_binary())


def test_divergent_selection_identifies_the_failed_job() -> None:
    with pytest.raises(FloatingPointError, match=r"k=1, alpha=0\.1, repeat=0"):
        SiGMoiDSelector(
            [1, 2],
            alpha_range=(0.1,),
            n_repeats=2,
            max_iter=100,
            optimizer="sgd",
            learning_rate=10,
            dtype=torch.float32,
            random_state=0,
        ).fit(_binary(40, 24))


@pytest.mark.parametrize(
    ("optimizer", "stopping_rule"),
    [("squarem", "objective"), ("adam", "objective"), ("adam", "energy_gradient")],
)
def test_unobserved_fit_matches_every_iteration_history(optimizer, stopping_rule) -> None:
    from binaria import History

    data = _binary()
    models = []
    for callbacks in ([], [History()]):
        core = Core(12, 8, 3, generator=torch.Generator().manual_seed(7))
        result = fit(
            core,
            data,
            optimizer=optimizer,
            alpha=0.0,
            max_iter=20,
            stopping_rule=stopping_rule,
            patience=2,
            tol=1e9,
            callbacks=callbacks,
        )
        models.append((core, result))
    assert torch.equal(models[0][0](), models[1][0]())
    assert models[0][1].n_iter == models[1][1].n_iter
    assert models[0][1].converged == models[1][1].converged


def test_unobserved_unregularized_fit_still_rejects_divergence() -> None:
    with pytest.raises(FloatingPointError, match="Nonfinite"):
        fit(
            Core(40, 24, 2, dtype=torch.float32),
            _binary(40, 24).float(),
            alpha=0.0,
            max_iter=100,
            optimizer="sgd",
            lr=1e10,
        )


@pytest.mark.parametrize("gradient", ["analytic", "autograd"])
def test_beta_only_fit_freezes_energy_and_takes_the_expected_ascent_step(gradient) -> None:
    data = _binary()
    core = Core(12, 8, 3, generator=torch.Generator().manual_seed(1))
    energy = core.energy.detach().clone()
    beta = core.beta.detach().clone()
    grad_beta, _ = core.analytic_gradients(data)
    expected = beta + 1e-4 * (grad_beta - 0.4 * beta)
    fit(
        core,
        data,
        trainable="beta",
        gradient=gradient,
        optimizer="sgd",
        lr=1e-4,
        alpha=0.2,
        max_iter=1,
    )
    assert torch.equal(core.energy, energy)
    assert torch.allclose(core.beta, expected, atol=1e-15, rtol=1e-15)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_shared_inference_matches_original_objective_stopping(dtype) -> None:
    from binaria._optim import make_optimizer

    data = _binary().to(dtype)
    model = SiGMoiD(
        3,
        optimizer="adam",
        fit_intercept=False,
        max_iter=20,
        tol=0.01,
        patience=2,
        dtype=dtype,
        random_state=0,
    ).fit(data)
    core = Core(
        12, 8, 3, beta=torch.zeros(12, 3, dtype=dtype), energy=model._core.energy.detach().clone()
    )
    core.energy.requires_grad_(False)
    optimizer = make_optimizer([core.beta], name=model.optimizer, lr=model.learning_rate)
    monitor = _ConvergenceMonitor(model.tol, model.patience)
    for _ in range(model.max_iter):
        optimizer.zero_grad()
        (core.log_likelihood(data) - model.alpha * core.l2_penalty()).backward()
        optimizer.step()
        with torch.no_grad():
            objective = (core.log_likelihood(data) - model.alpha * core.l2_penalty()).item()
        if monitor.update(objective):
            break
    actual = model.transform(data, output="torch")
    assert torch.equal(actual, core.beta)


def test_squarem_rejects_energy_gradient_stopping_rule() -> None:
    data = _binary()
    with pytest.raises(ValueError, match="objective stopping"):
        fit(Core(12, 8, 2), data, optimizer="squarem", stopping_rule="energy_gradient")
    with pytest.raises(ValueError, match="objective stopping"):
        SiGMoiD(2, optimizer="squarem", stopping_rule="energy_gradient").fit(data)


@pytest.mark.parametrize("fit_intercept", [False, True])
@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("trainable", ["joint", "beta"])
def test_squarem_is_monotonically_ascending(
    fit_intercept: bool, masked: bool, trainable: str
) -> None:
    from binaria import History
    from binaria._core import empirical_intercept
    from binaria.selection import make_block_mask

    generator = torch.Generator().manual_seed(3)
    beta_true = torch.randn(36, 3, dtype=torch.float64, generator=generator)
    energy_true = torch.randn(3, 24, dtype=torch.float64, generator=generator)
    data = torch.bernoulli(torch.sigmoid(-(beta_true @ energy_true)), generator=generator)
    mask = make_block_mask(36, 24, seed=2)[0] if masked else None
    intercept = empirical_intercept(data, mask=mask) if fit_intercept else None
    core = Core(
        36,
        24,
        3,
        generator=torch.Generator().manual_seed(5),
        fit_intercept=fit_intercept,
        intercept=intercept,
    )
    if trainable == "beta":
        with torch.no_grad():
            core.beta.zero_()
    frozen_energy = core.energy.detach().clone()
    frozen_intercept = core.intercept.detach().clone() if core.intercept is not None else None

    history = History(diagnostics=True)
    with torch.no_grad():
        initial_obj = (
            core.log_likelihood(data, mask=mask)
            - 0.3 * core.l2_penalty()
            - core.intercept_penalty()
        ).item()

    fit(
        core,
        data,
        optimizer="squarem",
        alpha=0.3,
        mask=mask,
        trainable=trainable,  # type: ignore[arg-type]
        max_iter=30,
        tol=0.0,
        callbacks=[history],
    )

    objectives = [initial_obj, *history.objective]
    assert all(b >= a - 1e-10 for a, b in pairwise(objectives))
    assert objectives[-1] > initial_obj
    if trainable == "beta":
        assert torch.equal(core.energy, frozen_energy)
        if frozen_intercept is not None:
            assert core.intercept is not None
            assert torch.equal(core.intercept, frozen_intercept)


@pytest.mark.parametrize("fit_intercept", [False, True])
def test_squarem_converges_in_float32(fit_intercept: bool) -> None:
    generator = torch.Generator().manual_seed(11)
    beta_true = torch.randn(60, 3, dtype=torch.float32, generator=generator)
    energy_true = torch.randn(3, 30, dtype=torch.float32, generator=generator)
    data = torch.bernoulli(torch.sigmoid(-(beta_true @ energy_true)), generator=generator)

    model = SiGMoiD(
        3,
        optimizer="squarem",
        fit_intercept=fit_intercept,
        alpha=0.3,
        dtype=torch.float32,
        patience=10,
        max_iter=500,
        random_state=0,
    ).fit(data)

    assert model.converged_ is True
    assert model.n_iter_ < model.max_iter
    assert model._core.beta.dtype == torch.float32
    assert model._core.energy.dtype == torch.float32
    if fit_intercept:
        assert model._core.intercept is not None
        assert model._core.intercept.dtype == torch.float32


@pytest.mark.parametrize("fit_intercept", [False, True])
def test_squarem_agrees_with_adam_on_objective_and_subspace(fit_intercept: bool) -> None:
    from binaria.canonical import subspace_distance

    generator = torch.Generator().manual_seed(19)
    beta_true = torch.randn(60, 3, dtype=torch.float64, generator=generator)
    energy_true = torch.randn(3, 30, dtype=torch.float64, generator=generator)
    bias_true = torch.randn(30, dtype=torch.float64, generator=generator) * 0.5
    logits_true = -(beta_true @ energy_true) + (bias_true if fit_intercept else 0.0)
    data = torch.bernoulli(torch.sigmoid(logits_true), generator=generator)

    sq = SiGMoiD(
        3,
        optimizer="squarem",
        fit_intercept=fit_intercept,
        alpha=0.5,
        tol=1e-9,
        patience=10,
        max_iter=1000,
        random_state=0,
    ).fit(data)
    ad = SiGMoiD(
        3,
        optimizer="adam",
        learning_rate=0.05,
        fit_intercept=fit_intercept,
        alpha=0.5,
        tol=1e-9,
        patience=20,
        max_iter=4000,
        random_state=0,
    ).fit(data)

    with torch.no_grad():
        sq_obj = (
            sq._core.log_likelihood(data)
            - 0.5 * sq._core.l2_penalty()
            - sq._core.intercept_penalty()
        ).item()
        ad_obj = (
            ad._core.log_likelihood(data)
            - 0.5 * ad._core.l2_penalty()
            - ad._core.intercept_penalty()
        ).item()

    assert sq.converged_ is True
    assert ad.converged_ is True
    assert sq_obj == pytest.approx(ad_obj, rel=1e-5, abs=1e-4)
    assert subspace_distance(sq.embedding_, ad.embedding_) < 1e-3
    assert subspace_distance(sq.components_.T, ad.components_.T) < 1e-3
    if fit_intercept:
        assert sq.intercept_ is not None and ad.intercept_ is not None
        assert torch.allclose(
            torch.as_tensor(sq.intercept_), torch.as_tensor(ad.intercept_), atol=1e-3, rtol=1e-3
        )


@pytest.mark.parametrize("optimizer", ["adam", "sgd"])
@pytest.mark.parametrize("masked", [False, True])
def test_intercept_analytic_and_autograd_paths_agree(optimizer: str, masked: bool) -> None:
    from binaria._core import empirical_intercept
    from binaria.selection import make_block_mask

    data = _binary(20, 12)
    mask = make_block_mask(20, 12, seed=0)[0] if masked else None
    init_intercept = empirical_intercept(data, mask=mask)
    fitted = []
    for gradient in ("analytic", "autograd"):
        torch.manual_seed(1)
        core = Core(20, 12, 3, fit_intercept=True, intercept=init_intercept.clone())
        fit(
            core,
            data,
            mask=mask,
            optimizer=optimizer,  # type: ignore[arg-type]
            gradient=gradient,  # type: ignore[arg-type]
            alpha=0.2,
            lr=1e-2 if optimizer == "adam" else 1e-4,
            max_iter=20,
            tol=0.0,
        )
        assert core.intercept is not None
        fitted.append(
            (
                core.beta.detach().clone(),
                core.energy.detach().clone(),
                core.intercept.detach().clone(),
            )
        )
    for idx in range(3):
        assert torch.allclose(fitted[0][idx], fitted[1][idx], atol=1e-12, rtol=1e-12)


def test_squarem_float32_unpenalized_stays_monotone_and_finite() -> None:
    import numpy as np

    from binaria import History

    rng = np.random.default_rng(0)
    separable = (np.outer(rng.normal(size=40), rng.normal(size=20)) > 0).astype(np.float32)
    model_sep = SiGMoiD(
        n_components=4,
        alpha=0.0,
        dtype=torch.float32,
        max_iter=100,
        random_state=0,
        callbacks=[History(diagnostics=True)],
    ).fit(separable)
    assert np.isfinite(model_sep.embedding_).all()
    assert np.isfinite(model_sep.components_).all()
    assert model_sep.log_likelihood_ > -5.0
    assert all(b >= a - 1e-6 for a, b in pairwise(model_sep.history_.objective))

    block = np.block(
        [[np.ones((6, 4)), np.zeros((6, 4))], [np.zeros((6, 4)), np.ones((6, 4))]]
    ).astype(np.float32)
    model_block = SiGMoiD(
        n_components=3,
        alpha=0.0,
        dtype=torch.float32,
        max_iter=300,
        random_state=0,
        callbacks=[History(diagnostics=True)],
    ).fit(block)
    assert np.isfinite(model_block.embedding_).all()
    assert model_block.log_likelihood_ > -5.0
    assert all(b >= a - 1e-6 for a, b in pairwise(model_block.history_.objective))


def test_squarem_speculative_jump_linalg_error_falls_back_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import binaria._optim as optim

    real_mm_step = optim._mm_step
    calls = 0

    def flaky_jump(*args, **kwargs):  # type: ignore[no-untyped-def]
        nonlocal calls
        calls += 1
        if calls == 3:
            raise torch.linalg.LinAlgError("simulated singular extrapolation")  # type: ignore[attr-defined]
        return real_mm_step(*args, **kwargs)

    monkeypatch.setattr(optim, "_mm_step", flaky_jump)
    data = _binary(20, 12)
    core = Core(20, 12, 3, generator=torch.Generator().manual_seed(0), fit_intercept=True)
    result = fit(core, data, optimizer="squarem", alpha=0.3, max_iter=3, tol=0.0)
    assert result.n_iter == 3
    assert calls >= 3
    assert torch.isfinite(core.beta).all()
    assert torch.isfinite(core.energy).all()


def test_analytic_intercept_computes_forward_pass_once_per_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = _binary(20, 12)
    core = Core(20, 12, 3, generator=torch.Generator().manual_seed(0), fit_intercept=True)
    forward_calls = 0
    original_forward = Core.forward

    def counting_forward(self: Core) -> torch.Tensor:
        nonlocal forward_calls
        forward_calls += 1
        return original_forward(self)

    monkeypatch.setattr(Core, "forward", counting_forward)
    fit(
        core,
        data,
        optimizer="adam",
        gradient="analytic",
        alpha=0.0,
        lr=1e-2,
        max_iter=5,
        tol=0.0,
    )
    # 5 iterations (1 forward each for analytic gradient) + 1 final log_likelihood check.
    assert forward_calls == 6


def test_squarem_frozen_energy_cholesky_matches_dense_solve(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import binaria._optim as optim

    data = _binary(20, 12)
    model = SiGMoiD(3, optimizer="squarem", alpha=0.3, max_iter=30, random_state=0).fit(data)

    # Single _mm_step agrees to machine precision (~1 ULP).
    e64 = model._core.energy.detach().to(torch.float64)
    chol = torch.linalg.cholesky(e64 @ e64.T + 2.4 * torch.eye(3, dtype=torch.float64))
    b0 = torch.zeros(6, 3, dtype=torch.float64)
    b_chol, _, _ = optim._mm_step(
        b0,
        model._core.energy.detach(),
        model._core.intercept.detach() if model._core.intercept is not None else None,
        data[:6],
        mask=None,
        alpha=0.3,
        trainable="beta",
        e64_frozen=e64,
        gram_e_cholesky=chol,
    )
    b_lu, _, _ = optim._mm_step(
        b0,
        model._core.energy.detach(),
        model._core.intercept.detach() if model._core.intercept is not None else None,
        data[:6],
        mask=None,
        alpha=0.3,
        trainable="beta",
    )
    assert torch.allclose(b_chol, b_lu, atol=1e-14, rtol=1e-14)

    # End-to-end SQUAREM transform agrees closely across the full trajectory.
    cholesky_result = model.transform(data[:6], output="torch")
    real_mm_step = optim._mm_step

    def without_cholesky(*args, **kwargs):  # type: ignore[no-untyped-def]
        kwargs["gram_e_cholesky"] = None
        return real_mm_step(*args, **kwargs)

    monkeypatch.setattr(optim, "_mm_step", without_cholesky)
    dense_result = model.transform(data[:6], output="torch")
    assert torch.allclose(cholesky_result, dense_result, atol=1e-7, rtol=1e-7)
