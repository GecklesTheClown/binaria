"""Selection criteria and paired comparisons, independent of sweep execution."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
from scipy.stats import binomtest, false_discovery_control, ttest_1samp


def make_block_mask(
    n_samples: int,
    n_features: int,
    *,
    seed: int | None = None,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Build a 2x2 block train/test partition of a binary matrix.

    Rows are split into 2 groups and columns into 2 groups, forming a 2x2
    grid of blocks; one block is held out as the test set and the other
    three are visible for fitting.

    A held-out block excludes entries in both directions at once. Its rows had their
    ``beta_s`` fit only from the other column group, and its columns had
    their ``energy_i`` fit only from the other row group.

    Entry-level (rather than whole-row) holdout is what makes this work at
    all: every sample keeps visible entries, so ``beta_s`` is still fit
    normally for every row as part of the joint optimization, and no
    out-of-sample ``transform``-style inference is needed.

    Parameters
    ----------
    n_samples, n_features : int
        Shape of the matrix to partition. Both must be >= 2 -- a 2x2 block
        partition is undefined otherwise.
    seed : int or None, default=None
        Seed for the row/column group assignment. The same seed always
        produces the same partition.
    dtype : torch.dtype, default=torch.float64
        Should match the dtype of the data being masked.
    device : str, torch.device, or None, default=None

    Returns
    -------
    train_mask, test_mask : Tensor of shape (n_samples, n_features)
        Complementary 0/1 masks; ``train_mask + test_mask`` is all ones.
        With even splits the test block is roughly a quarter of the matrix.
    """
    if n_samples < 2 or n_features < 2:
        raise ValueError(
            f"A 2x2 block partition needs at least 2 samples and 2 features, "
            f"got {n_samples} and {n_features}"
        )

    rng = np.random.default_rng(seed)
    # Always holding out the *first* block is not a loss of generality:
    # the row/column group assignment is already a fresh random
    # permutation, so block (0, 0) is a uniformly random block. Choosing
    # among the four afterwards would just be re-randomising the same
    # thing.
    held_rows = torch.as_tensor(rng.permutation(n_samples)[: n_samples // 2].copy())
    held_cols = torch.as_tensor(rng.permutation(n_features)[: n_features // 2].copy())

    test_mask = torch.zeros(n_samples, n_features, dtype=dtype, device=device)
    test_mask[held_rows[:, None], held_cols[None, :]] = 1.0
    train_mask = 1.0 - test_mask
    return train_mask, test_mask


def param_count(n_samples: int, n_components: int, n_features: int) -> int:
    """
    Number of free parameters: ``s*k + k*i``.

    This is the count used in the paper: every entry of ``beta`` (s x k)
    plus every entry of ``energy`` (k x i). It does not adjust for the
    ``GL(K)`` gauge freedom under which multiple factor pairs produce the
    same predictions.
    """
    return n_samples * n_components + n_components * n_features


def aic(log_likelihood: float, n_params: int) -> float:
    """Akaike information criterion, ``2p - 2*LL``. Lower is better."""
    return 2.0 * n_params - 2.0 * log_likelihood


def bic(log_likelihood: float, n_params: int, n_observations: int) -> float:
    """
    Bayesian information criterion, ``p*ln(n) - 2*LL``. Lower is better.

    ``n_observations`` is the number of *samples* (matrix rows), a
    deliberate choice rather than a default: for a matrix factorization
    there is a live argument for using the total number of binary entries
    (``s*i``) instead, which would penalise complexity far more heavily.
    Callers pass this explicitly so the choice stays visible.
    """
    return n_params * math.log(n_observations) - 2.0 * log_likelihood


_CriterionName = Literal["held_out_ll", "aic", "bic"]


@dataclass(frozen=True)
class _Criterion:
    """
    A model-selection criterion, carrying its own direction and fit needs.

    ``greater_is_better`` is an attribute of the criterion rather than a
    lookup keyed by name elsewhere: a separate registry can be forgotten
    when a criterion is added, and a criterion scored in the wrong
    direction fails silently by selecting the *worst* model.

    ``requires_masking`` exists because AIC/BIC and held-out log-likelihood
    are not the same kind of object. AIC/BIC are pure post-hoc functions of
    one full-data fit. Held-out log-likelihood needs a *masked* fit plus a
    second evaluation on the complement -- it changes how the fit runs, not
    just how the result is scored.
    """

    name: str
    greater_is_better: bool
    requires_masking: bool


_AIC = _Criterion(name="aic", greater_is_better=False, requires_masking=False)
_BIC = _Criterion(name="bic", greater_is_better=False, requires_masking=False)
_HELD_OUT_LL = _Criterion(name="held_out_ll", greater_is_better=True, requires_masking=True)

_CRITERIA = {c.name: c for c in (_AIC, _BIC, _HELD_OUT_LL)}


def _best_index(scores: Sequence[float], *, greater_is_better: bool) -> int:
    # The one place direction is applied. Callers go through here rather
    # than re-deriving argmin/argmax, so a criterion is not ranked
    # backwards at one call site while being right at another.
    values = np.asarray(scores, dtype=float)
    if not np.isfinite(values).all():
        raise FloatingPointError("Cannot rank nonfinite selection scores")
    return int(np.argmax(values) if greater_is_better else np.argmin(values))


def _separate(
    scores: dict[tuple[int, float], list[float]],
    criterion: _Criterion,
    *,
    test: str,
    fdr: float,
) -> tuple[
    bool,
    list[tuple[int, float]],
    tuple[int, float],
    list[dict[str, object]],
]:
    """
    Is the leading cell distinguishable from the others?

    Returns ``(resolved, survivors, leader, comparisons)``.

    Partitions are shared across cells (common random numbers), so each
    repeat is a head-to-head match on identical data and the comparison
    reduces to a one-sample test on the paired advantage of the leader.

    - ``"t"`` (default): a one-sided paired t-test, which assumes the
      paired differences are roughly normal.
    - ``"sign"``: counts how many repeats the leader won.

    p-values are Benjamini-Hochberg corrected across the comparison set,
    controlling the false discovery rate rather than the family-wise
    error rate.

    The leader is chosen from the same scores used in these tests, so
    the returned p-values do not account for that selection step.
    """
    cells = list(scores)
    if any(not np.isfinite(values).all() for values in scores.values()):
        raise FloatingPointError("Cannot rank nonfinite selection scores")
    medians = [float(np.median(scores[cell])) for cell in cells]
    leader_index = _best_index(medians, greater_is_better=criterion.greater_is_better)
    leader = cells[leader_index]
    leader_scores = scores[leader]
    n_repeats = len(leader_scores)

    pvalues: list[float] = []
    challengers: list[tuple[int, float]] = []
    comparisons: list[dict[str, object]] = []
    for index, cell in enumerate(cells):
        if index == leader_index:
            continue
        # "Advantage" is always oriented so that positive favours the
        # leader, whichever direction the criterion runs.
        advantage = np.asarray(
            [
                (a - b) if criterion.greater_is_better else (b - a)
                for a, b in zip(leader_scores, scores[cell], strict=True)
            ]
        )
        if test == "sign":
            wins = int((advantage > 0.0).sum())
            pvalue = float(binomtest(wins, n_repeats, 0.5, alternative="greater").pvalue)
            statistic: float | int | None = wins
        elif test == "t":
            if float(advantage.std(ddof=1)) == 0.0:
                # Identical every repeat: a positive mean is certain
                # rather than undefined, a non-positive one is no
                # evidence at all. Without this the t-test returns nan,
                # which propagates into the BH step and raises.
                pvalue = 0.0 if float(advantage.mean()) > 0.0 else 1.0
                statistic = None
            else:
                result = ttest_1samp(advantage, 0.0, alternative="greater")
                statistic = float(result.statistic)
                pvalue = float(result.pvalue)
                if not np.isfinite(pvalue):
                    pvalue = 1.0
        else:
            raise ValueError(f"test must be 't' or 'sign', got {test!r}")
        pvalues.append(pvalue)
        challengers.append(cell)
        comparisons.append(
            {
                "challenger": {"n_components": int(cell[0]), "alpha": float(cell[1])},
                "mean_advantage": float(advantage.mean()),
                "median_advantage": float(np.median(advantage)),
                "wins": int((advantage > 0.0).sum()),
                "ties": int((advantage == 0.0).sum()),
                "statistic": statistic,
                "raw_pvalue": pvalue,
            }
        )

    if not pvalues:
        return True, [leader], leader, comparisons

    adjusted = false_discovery_control(np.asarray(pvalues), method="bh")
    survivors = [leader]
    for cell, value, comparison in zip(challengers, adjusted, comparisons, strict=True):
        comparison["adjusted_pvalue"] = float(value)
        comparison["leader_not_significantly_better"] = bool(value > fdr)
        if value > fdr:
            survivors.append(cell)
    return len(survivors) == 1, survivors, leader, comparisons
