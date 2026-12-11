# Interpreting model selection

`SiGMoiDSelector` evaluates candidate values of `k` and, optionally, L2
regularization strengths. The selector is implemented, but its ability to
recover an appropriate latent dimension has not yet been evaluated
experimentally.

## Inspect the result

```python
selector = SiGMoiDSelector([2, 3, 4, 6, 8]).fit(x)

selector.best_n_components_
selector.best_alpha_
selector.best_score_
selector.summary_
selector.cv_results_["converged"]
```

`SiGMoiDSelector` ranks each `(k, alpha)` cell by its mean score across
repeats:

- **`criterion="held_out_ll"` (default):** selects the cell with the
  **maximum** mean log-likelihood per held-out entry.
- **`criterion="aic"` / `criterion="bic"`:** selects the cell with the
  **minimum** mean criterion score, matching the minimized AIC formulation in
  Zhao, Plata & Dixit (2021).

Exact ties in mean score are broken deterministically by smallest `k`, then
largest `alpha`.

| Field | Meaning |
| --- | --- |
| `best_n_components_` | Component count of the winning `(k, alpha)` cell. |
| `best_alpha_` | Regularization strength of the winning `(k, alpha)` cell. |
| `best_score_` | Mean criterion score of the winning cell. |
| `summary_` | Per-cell summary statistics (`mean_score`, `std_score`, `median_score`, `best_score`, convergence counts, and fit times). |
| `cv_results_["converged"]` | Whether the configured `stopping_rule` stayed below `tol` for `patience` consecutive checks before `max_iter`. |

These are descriptions of the implemented procedure, not evidence that the
selected value is correct for a particular dataset. Inspect `cv_results_` and
`summary_`, and be cautious when fits have not converged.

Numerical divergence is a separate failure: nonfinite objectives or scores
raise `FloatingPointError` instead of participating in selection. The error
identifies the failed candidate, repeat, and seeds. Reduce the learning rate
or use float64 before retrying.

## Regularization

For held-out likelihood, the default alpha grid is
`(0.0, 0.03, 0.1, 0.3, 1.0, 3.0)`. Pass an explicit `alpha_range` to change it,
or `alpha_range=(0.0,)` to evaluate only the unpenalized objective.

For separable data, an unpenalized Bernoulli likelihood may approach its
supremum as the factor magnitudes grow rather than attain a finite maximizer.
A positive L2 penalty makes the objective coercive, so it attains a finite
maximizer. This mathematical property does not establish which alpha is
appropriate for real data; the current default grid is provisional.

## Repeats

The selector runs `n_repeats` fits per cell (default `20`, minimum `1` for all
criteria). Each held-out repeat draws a fresh block and initialization. A block
is shared across candidates within a repeat so scores are evaluated on the same
entries. More repeats can stabilize the mean score at additional compute cost.

## Current limitations

- No recovery, accuracy, or stability results are currently reported. Local
  [implementation microbenchmarks](performance.md) measure execution overhead.
- Optimizer convergence does not by itself validate the selected component
  count.
- A selection at either edge of the candidate grid leaves behavior outside the
  grid unknown.

## Keep a decision paper trail

Enable audit mode when the selected value must be reconstructable:

```python
selector = SiGMoiDSelector(
    [2, 3, 4, 6, 8],
    audit=True,
).fit(x)
selector.save_audit("selection-audit.json")
```

The JSON contains the resolved grid and settings, a digest of the input
matrix, every fit's seeds and scores, convergence, aggregate rankings,
per-fit and aggregate training times, and the selected `(k, alpha)` pair.
It contains no copy of the input matrix itself.
