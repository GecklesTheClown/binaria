import math
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Literal, cast

import torch
from torch.nn import functional as F

from binaria._core import Core
from binaria.callbacks import Callback, History, IterationState

GradientPath = Literal["analytic", "autograd"]
OptimizerName = Literal["adam", "sgd", "squarem"]
StoppingRule = Literal["objective", "energy_gradient"]

_SQUAREM_GAMMA_MAX = 50.0
# PyTorch exposes torch.linalg.LinAlgError at runtime without listing it in stubs.
_LINALG_ERROR: type[Exception] = torch.linalg.LinAlgError  # type: ignore[attr-defined]


class _NullOptimizer:
    """Minimal optimizer stand-in for stateless optimizers such as SQUAREM."""

    def state_dict(self) -> dict[str, object]:
        return {}

    def load_state_dict(self, state_dict: dict[str, object]) -> None:
        del state_dict


@dataclass
class FitResult:
    n_iter: int
    converged: bool
    fit_time: float


@dataclass
class _ConvergenceMonitor:
    """Apply patience to scalar convergence statistics."""

    tol: float
    patience: int
    enabled: bool = True
    previous_objective: float | None = None
    streak: int = 0

    def update(self, objective: float) -> bool:
        previous = self.previous_objective
        self.previous_objective = objective
        if not self.enabled or previous is None:
            return False

        relative_change = abs(objective - previous) / (abs(previous) + 1e-12)
        return self.update_statistic(relative_change)

    def update_statistic(self, statistic: float) -> bool:
        """Count one check whose scalar statistic is compared with ``tol``."""
        if not self.enabled:
            return False
        if statistic < self.tol:
            self.streak += 1
        else:
            self.streak = 0
        return self.streak >= self.patience


def make_optimizer(
    parameters: Iterable[torch.Tensor], *, name: OptimizerName, lr: float
) -> torch.optim.Optimizer:
    """Construct an ascent optimizer for Binaria's maximization objective."""
    if name == "adam":
        return torch.optim.Adam(parameters, lr=lr, maximize=True)
    if name == "sgd":
        # Deliberately plain full-batch gradient ascent. L2 regularization
        # belongs to `alpha`; PyTorch weight_decay would duplicate it with
        # different scaling, and momentum would no longer reproduce the
        # published update rule.
        return torch.optim.SGD(parameters, lr=lr, momentum=0, maximize=True)
    raise ValueError(f"Unknown optimizer {name!r}; expected 'adam' or 'sgd'")


@torch.no_grad()
def _mm_step(
    beta: torch.Tensor,
    energy: torch.Tensor,
    intercept: torch.Tensor | None,
    data: torch.Tensor,
    *,
    mask: torch.Tensor | None,
    alpha: float,
    trainable: Literal["joint", "beta"],
    e64_frozen: torch.Tensor | None = None,
    gram_e_cholesky: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    # shortcut: materializes S x I working matrix; chunk rows if S*I exceeds VRAM
    prod = beta @ energy
    eta = -prod if intercept is None else intercept - prod
    residual = data - torch.sigmoid(eta)
    if mask is not None:
        residual = mask * residual
    z = eta + 4.0 * residual

    if intercept is not None and trainable == "joint":
        mu64 = intercept.to(torch.float64)
        res_sum = residual.sum(dim=0, dtype=torch.float64)
        # Algebraically identical to ((z + prod).sum(0) + (mu + 2*(1 - 2*sigmoid(mu)))) / (S + 1),
        # avoiding an extra S x I tensor and float32 prod-prod cancellation.
        mu_new: torch.Tensor | None = (
            mu64 + (4.0 * res_sum + 2.0 * (1.0 - 2.0 * torch.sigmoid(mu64))) / (data.shape[0] + 1.0)
        ).to(data.dtype)
    else:
        mu_new = intercept

    w64 = (-z if mu_new is None else mu_new - z).to(torch.float64)
    e64 = e64_frozen if e64_frozen is not None else energy.to(torch.float64)
    rhs_b = (w64 @ e64.T).T

    k = energy.shape[0]
    reg = 8.0 * alpha if alpha > 0.0 else 1e-8
    eye: torch.Tensor | None = None

    if gram_e_cholesky is not None:
        beta_new = torch.cholesky_solve(rhs_b, gram_e_cholesky).T.to(data.dtype)
    else:
        eye = torch.eye(k, dtype=torch.float64, device=data.device)
        gram_e = e64 @ e64.T + reg * eye
        beta_new = torch.linalg.solve(gram_e, rhs_b).T.to(data.dtype)

    if trainable == "joint":
        if eye is None:
            eye = torch.eye(k, dtype=torch.float64, device=data.device)
        b64 = beta_new.to(torch.float64)
        gram_b = b64.T @ b64 + reg * eye
        rhs_e = b64.T @ w64
        energy_new = torch.linalg.solve(gram_b, rhs_e).to(data.dtype)
    else:
        energy_new = energy

    return beta_new, energy_new, mu_new


@torch.no_grad()
def _penalized_objective_f64(
    beta: torch.Tensor,
    energy: torch.Tensor,
    intercept: torch.Tensor | None,
    data: torch.Tensor,
    *,
    mask: torch.Tensor | None,
    alpha: float,
) -> tuple[float, float, float]:
    logits = -(beta @ energy)
    if intercept is not None:
        logits = logits + intercept
    if mask is None and data.dtype == torch.float64:
        ll = -F.binary_cross_entropy_with_logits(logits, data, reduction="sum")
    else:
        per_entry = F.binary_cross_entropy_with_logits(logits, data, reduction="none")
        if mask is not None:
            per_entry = mask * per_entry
        ll = -per_entry.sum(dtype=torch.float64)
    l2 = beta.pow(2).sum(dtype=torch.float64) + energy.pow(2).sum(dtype=torch.float64)
    if intercept is not None:
        mu64 = intercept.to(torch.float64)
        int_pen = 0.5 * (F.softplus(mu64) + F.softplus(-mu64)).sum()
    else:
        int_pen = torch.zeros((), dtype=torch.float64, device=data.device)
    ll_val, l2_val, int_pen_val = torch.stack((ll, l2, int_pen)).tolist()
    return ll_val, l2_val, ll_val - alpha * l2_val - int_pen_val


@torch.no_grad()
def _fit_squarem(
    core: Core,
    data: torch.Tensor,
    *,
    max_iter: int,
    tol: float,
    patience: int,
    callbacks: Sequence[Callback],
    mask: torch.Tensor | None,
    alpha: float,
    trainable: Literal["joint", "beta"],
) -> FitResult:
    null_optimizer = cast(torch.optim.Optimizer, _NullOptimizer())
    convergence = _ConvergenceMonitor(tol=tol, patience=patience, enabled=alpha > 0.0)
    converged = False
    n_iter = 0
    started_at = time.perf_counter()

    e64_frozen: torch.Tensor | None = None
    gram_e_cholesky: torch.Tensor | None = None
    if trainable == "beta":
        e64_frozen = core.energy.detach().to(torch.float64)
        k = e64_frozen.shape[0]
        reg = 8.0 * alpha if alpha > 0.0 else 1e-8
        eye = torch.eye(k, dtype=torch.float64, device=data.device)
        try:
            gram_e_cholesky = torch.linalg.cholesky(e64_frozen @ e64_frozen.T + reg * eye)
        except _LINALG_ERROR:
            gram_e_cholesky = None

    prev_ll, prev_l2, prev_obj = _penalized_objective_f64(
        core.beta.detach(),
        core.energy.detach(),
        core.intercept.detach() if core.intercept is not None else None,
        data,
        mask=mask,
        alpha=alpha,
    )
    if not math.isfinite(prev_obj):
        raise FloatingPointError(
            f"Nonfinite initial objective or parameters; optimizer='squarem', alpha={alpha}. "
            "Try float64."
        )

    for n_iter in range(1, max_iter + 1):
        beta0 = core.beta.detach()
        energy0 = core.energy.detach()
        mu0 = core.intercept.detach() if core.intercept is not None else None

        try:
            beta1, energy1, mu1 = _mm_step(
                beta0,
                energy0,
                mu0,
                data,
                mask=mask,
                alpha=alpha,
                trainable=trainable,
                e64_frozen=e64_frozen,
                gram_e_cholesky=gram_e_cholesky,
            )
            beta2, energy2, mu2 = _mm_step(
                beta1,
                energy1,
                mu1,
                data,
                mask=mask,
                alpha=alpha,
                trainable=trainable,
                e64_frozen=e64_frozen,
                gram_e_cholesky=gram_e_cholesky,
            )
        except _LINALG_ERROR as exc:
            raise FloatingPointError(
                f"Singular normal equations at iteration {n_iter}; "
                f"optimizer='squarem', alpha={alpha}. Try float64 or positive alpha."
            ) from exc

        r_beta = beta1 - beta0
        v_beta = (beta2 - beta1) - r_beta
        r_sq = r_beta.pow(2).sum(dtype=torch.float64)
        v_sq = v_beta.pow(2).sum(dtype=torch.float64)
        r_energy: torch.Tensor | None = None
        v_energy: torch.Tensor | None = None
        r_mu: torch.Tensor | None = None
        v_mu: torch.Tensor | None = None
        if trainable == "joint":
            r_energy = energy1 - energy0
            v_energy = (energy2 - energy1) - r_energy
            r_sq = r_sq + r_energy.pow(2).sum(dtype=torch.float64)
            v_sq = v_sq + v_energy.pow(2).sum(dtype=torch.float64)
            if mu0 is not None and mu1 is not None and mu2 is not None:
                r_mu = mu1 - mu0
                v_mu = (mu2 - mu1) - r_mu
                r_sq = r_sq + r_mu.pow(2).sum(dtype=torch.float64)
                v_sq = v_sq + v_mu.pow(2).sum(dtype=torch.float64)

        r_sq_val, v_sq_val = torch.stack((r_sq, v_sq)).tolist()
        r_norm = math.sqrt(r_sq_val) if r_sq_val > 0.0 else 0.0
        v_norm = math.sqrt(v_sq_val) if v_sq_val > 0.0 else 0.0

        ll2, l2_2, obj2 = _penalized_objective_f64(
            beta2, energy2, mu2, data, mask=mask, alpha=alpha
        )
        if math.isfinite(obj2) and obj2 >= prev_obj:
            accepted_beta, accepted_energy, accepted_mu = beta2, energy2, mu2
            current_ll, penalty, current_objective = ll2, l2_2, obj2
        else:
            ll1, l2_1, obj1 = _penalized_objective_f64(
                beta1, energy1, mu1, data, mask=mask, alpha=alpha
            )
            if math.isfinite(obj1) and obj1 >= prev_obj:
                accepted_beta, accepted_energy, accepted_mu = beta1, energy1, mu1
                current_ll, penalty, current_objective = ll1, l2_1, obj1
            else:
                accepted_beta, accepted_energy, accepted_mu = beta0, energy0, mu0
                current_ll, penalty, current_objective = prev_ll, prev_l2, prev_obj

        if v_norm > 0.0 and r_norm > 0.0 and math.isfinite(r_norm) and math.isfinite(v_norm):
            gamma = -min(max(r_norm / v_norm, 1.0), _SQUAREM_GAMMA_MAX)
            beta_p = beta0 - (2.0 * gamma) * r_beta + (gamma * gamma) * v_beta
            if trainable == "joint" and r_energy is not None and v_energy is not None:
                energy_p = energy0 - (2.0 * gamma) * r_energy + (gamma * gamma) * v_energy
                mu_p = (
                    mu0 - (2.0 * gamma) * r_mu + (gamma * gamma) * v_mu
                    if mu0 is not None and r_mu is not None and v_mu is not None
                    else None
                )
            else:
                energy_p, mu_p = energy0, mu0
            try:
                beta_cand, energy_cand, mu_cand = _mm_step(
                    beta_p,
                    energy_p,
                    mu_p,
                    data,
                    mask=mask,
                    alpha=alpha,
                    trainable=trainable,
                    e64_frozen=e64_frozen,
                    gram_e_cholesky=gram_e_cholesky,
                )
            except _LINALG_ERROR:
                pass
            else:
                ll_c, l2_c, obj_c = _penalized_objective_f64(
                    beta_cand, energy_cand, mu_cand, data, mask=mask, alpha=alpha
                )
                if math.isfinite(obj_c) and obj_c >= current_objective:
                    accepted_beta, accepted_energy, accepted_mu = beta_cand, energy_cand, mu_cand
                    current_ll, penalty, current_objective = ll_c, l2_c, obj_c

        core.beta.copy_(accepted_beta)
        if trainable == "joint":
            core.energy.copy_(accepted_energy)
            if core.intercept is not None and accepted_mu is not None:
                core.intercept.copy_(accepted_mu)
        prev_ll, prev_l2, prev_obj = current_ll, penalty, current_objective

        if not math.isfinite(current_objective):
            raise FloatingPointError(
                f"Nonfinite objective or parameters at iteration {n_iter}; "
                f"optimizer='squarem', alpha={alpha}. Try float64."
            )

        just_converged = convergence.update(current_objective) if convergence.enabled else False
        is_final = just_converged or n_iter == max_iter

        if callbacks:
            needs_grad = trainable == "joint" and any(
                isinstance(cb, History)
                and cb.record_gradient_norm
                and (is_final or n_iter % cb.every == 0)
                for cb in callbacks
            )
            if needs_grad:
                grad_beta, grad_energy = core.analytic_gradients(data, mask=mask)
                if alpha:
                    grad_beta = grad_beta - 2.0 * alpha * core.beta.detach()
                    grad_energy = grad_energy - 2.0 * alpha * core.energy.detach()
                core.beta.grad = grad_beta
                core.energy.grad = grad_energy
            cb_ll = (
                current_ll
                if data.dtype == torch.float64
                else core.log_likelihood(data, mask=mask).item()
            )
            state = IterationState(
                iteration=n_iter,
                log_likelihood=cb_ll,
                objective=current_objective,
                l2_penalty=penalty,
                elapsed_time=time.perf_counter() - started_at,
                is_final=is_final,
            )
            for callback in callbacks:
                callback.on_iteration(state=state, core=core, optimizer=null_optimizer)

        if just_converged:
            converged = True
            break

    return FitResult(n_iter=n_iter, converged=converged, fit_time=time.perf_counter() - started_at)


def fit(
    core: Core,
    data: torch.Tensor,
    *,
    max_iter: int = 6000,
    tol: float = 1e-6,
    patience: int = 100,
    stopping_rule: StoppingRule = "objective",
    lr: float = 0.1,
    optimizer: OptimizerName = "squarem",
    gradient: GradientPath = "analytic",
    callbacks: Sequence[Callback] = (),
    mask: torch.Tensor | None = None,
    alpha: float = 0.0,
    trainable: Literal["joint", "beta"] = "joint",
) -> FitResult:
    """Fit joint factors or infer beta with energy explicitly frozen."""
    if optimizer not in ("adam", "sgd", "squarem"):
        raise ValueError(f"Unknown optimizer {optimizer!r}; expected 'adam', 'sgd', or 'squarem'")
    if stopping_rule not in ("objective", "energy_gradient"):
        raise ValueError(f"Unknown stopping rule: {stopping_rule!r}")
    if trainable not in ("joint", "beta"):
        raise ValueError(f"Unknown trainable factors: {trainable!r}")
    if trainable == "beta" and stopping_rule != "objective":
        raise ValueError("Beta-only inference requires objective stopping")
    if optimizer == "squarem" and stopping_rule == "energy_gradient":
        raise ValueError("SQUAREM optimizer requires objective stopping")
    if gradient not in ("analytic", "autograd"):
        raise ValueError(f"Unknown gradient path: {gradient!r}")
    core.beta.requires_grad_(True)
    core.energy.requires_grad_(trainable == "joint")
    if core.intercept is not None:
        core.intercept.requires_grad_(trainable == "joint")

    if optimizer == "squarem":
        return _fit_squarem(
            core,
            data,
            max_iter=max_iter,
            tol=tol,
            patience=patience,
            callbacks=callbacks,
            mask=mask,
            alpha=alpha,
            trainable=trainable,
        )

    # maximize=True: ascend log_likelihood() directly, no manual negation --
    # see _core.py's module docstring for the sign convention this relies on.
    if trainable == "joint":
        parameters: tuple[torch.Tensor, ...] = (
            (core.beta, core.energy, core.intercept)
            if core.intercept is not None
            else (core.beta, core.energy)
        )
    else:
        parameters = (core.beta,)
    torch_optimizer = make_optimizer(parameters, name=optimizer, lr=lr)

    convergence = _ConvergenceMonitor(
        tol=tol,
        patience=patience,
        enabled=alpha > 0.0 if stopping_rule == "objective" else True,
    )
    converged = False
    n_iter = 0
    started_at = time.perf_counter()

    # Both stopping rules describe the masked, penalized objective actually
    # optimized. Callbacks still receive the unpenalized likelihood for scoring.
    for n_iter in range(1, max_iter + 1):
        objective_grad_energy: torch.Tensor | None = None
        if gradient == "analytic":
            with torch.no_grad():
                diff = core._residual(data, mask=mask)
                grad_beta = diff @ core.energy.T
                grad_energy = core.beta.T @ diff if trainable == "joint" else None
                if alpha:
                    grad_beta = grad_beta - 2.0 * alpha * core.beta
                    if grad_energy is not None:
                        grad_energy = grad_energy - 2.0 * alpha * core.energy
                if stopping_rule == "energy_gradient":
                    if grad_energy is None:
                        raise RuntimeError("Energy-gradient stopping requires a joint fit")
                    objective_grad_energy = grad_energy
                core.beta.grad = grad_beta
                if trainable == "joint":
                    core.energy.grad = grad_energy
                    if core.intercept is not None:
                        pi_0 = torch.sigmoid(core.intercept)
                        core.intercept.grad = -diff.sum(dim=0) - 0.5 * (2.0 * pi_0 - 1.0)
        else:
            torch_optimizer.zero_grad()
            penalty_tensor = core.l2_penalty()
            objective = core.log_likelihood(data, mask=mask) - alpha * penalty_tensor
            if core.intercept is not None:
                objective = objective - core.intercept_penalty()
            objective.backward()  # type: ignore[no-untyped-call]  # torch stubs don't type backward
            if stopping_rule == "energy_gradient":
                if core.energy.grad is None:
                    raise RuntimeError("Autograd did not produce an energy gradient")
                objective_grad_energy = core.energy.grad.detach()

        torch_optimizer.step()

        # Objective convergence and callbacks need post-update measurements.
        # Unpenalized sweeps without callbacks only need a final likelihood.
        measure_objective = (
            bool(callbacks)
            or (stopping_rule == "objective" and convergence.enabled)
            or n_iter == max_iter
        )
        current_ll = penalty = current_objective = 0.0
        with torch.no_grad():
            if measure_objective:
                # One device-to-host transfer for scalar measurements.
                likelihood_tensor = core.log_likelihood(data, mask=mask)
                penalty_tensor = core.l2_penalty()
                if core.intercept is not None:
                    intercept_penalty_tensor = core.intercept_penalty()
                    if trainable == "beta":
                        current_ll, penalty, current_objective = torch.stack(
                            (
                                likelihood_tensor,
                                penalty_tensor,
                                likelihood_tensor
                                - alpha * penalty_tensor
                                - intercept_penalty_tensor,
                            )
                        ).tolist()
                    else:
                        current_ll, penalty, int_pen = torch.stack(
                            (likelihood_tensor, penalty_tensor, intercept_penalty_tensor)
                        ).tolist()
                        current_objective = current_ll - alpha * penalty - int_pen
                elif trainable == "beta":
                    # Preserve inference's existing dtype-level subtraction,
                    # which can differ from host float arithmetic in float32.
                    current_ll, penalty, current_objective = torch.stack(
                        (
                            likelihood_tensor,
                            penalty_tensor,
                            likelihood_tensor - alpha * penalty_tensor,
                        )
                    ).tolist()
                else:
                    current_ll, penalty = torch.stack((likelihood_tensor, penalty_tensor)).tolist()
                    current_objective = current_ll - alpha * penalty
                finite = math.isfinite(current_objective)
            else:
                finite_tensor = torch.isfinite(core.beta).all() & torch.isfinite(core.energy).all()
                if core.intercept is not None:
                    finite_tensor = finite_tensor & torch.isfinite(core.intercept).all()
                finite = bool(finite_tensor)
        if not finite:
            raise FloatingPointError(
                f"Nonfinite objective or parameters at iteration {n_iter}; "
                f"optimizer={optimizer!r}, learning_rate={lr}, alpha={alpha}. "
                "Try a smaller learning rate or float64."
            )

        just_converged = False
        if stopping_rule == "objective" and convergence.enabled:
            just_converged = convergence.update(current_objective)
        elif stopping_rule == "energy_gradient":
            if objective_grad_energy is None:
                raise RuntimeError("Energy-gradient stopping requires a gradient")
            with torch.no_grad():
                energy_norm, gradient_norm = torch.stack(
                    (core.energy.norm(), objective_grad_energy.norm())
                ).tolist()
            if not math.isfinite(energy_norm) or not math.isfinite(gradient_norm):
                raise FloatingPointError(f"Nonfinite energy gradient at iteration {n_iter}")
            statistic = gradient_norm / energy_norm if energy_norm > 0.0 else float("inf")
            just_converged = convergence.update_statistic(statistic)
        is_final = just_converged or n_iter == max_iter
        if is_final and not measure_objective:
            with torch.no_grad():
                if not math.isfinite(core.log_likelihood(data, mask=mask).item()):
                    raise FloatingPointError(f"Nonfinite final likelihood at iteration {n_iter}")
        if callbacks:
            state = IterationState(
                iteration=n_iter,
                log_likelihood=current_ll,
                objective=current_objective,
                l2_penalty=penalty,
                elapsed_time=time.perf_counter() - started_at,
                is_final=is_final,
            )
            for callback in callbacks:
                callback.on_iteration(
                    state=state,
                    core=core,
                    optimizer=torch_optimizer,
                )

        if just_converged:
            converged = True
            break

    return FitResult(n_iter=n_iter, converged=converged, fit_time=time.perf_counter() - started_at)
